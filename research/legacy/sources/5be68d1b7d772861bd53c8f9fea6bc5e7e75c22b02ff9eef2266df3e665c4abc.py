"""One-shot server queue: wait for the existing job, diagnose, then finetune."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

AUDIT = Path(__file__).resolve().parent
PATHS = json.loads((AUDIT / "paths.json").read_text())
ROOT = Path(PATHS["root"])
RUN = Path(PATHS["run"])
SOURCE = Path(PATHS["source_run"])
DATA = Path(PATHS["data"])
sys.path.insert(0, str(ROOT / "src"))
os.environ["PATH"] = str(Path.home() / ".local/bin") + ":" + os.environ.get("PATH", "")
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, PATHS["gpu_ids"]))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ["YOLO_CONFIG_DIR"] = str(AUDIT / "ultralytics_settings")
(AUDIT / "ultralytics_settings").mkdir(exist_ok=True)

from ego_detection.egoobjects_data import file_sha256
from ego_detection.experiment import _manifest, _run_logged, evaluate, evaluate_prediction_file
from ego_detection.predictions import validate_predictions
from ego_detection.runs import timestamp
from ego_detection.submission import export_submission, validate_submission
from ego_detection.yolo26 import infer_yolo, train_yolo, verify_yolo_checkpoints

SOURCE_CHECKPOINT = SOURCE / "ultralytics/weights/best.pt"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def state(status, **extra):
    value = {"status": status, "updated_at": timestamp(), "pid": os.getpid(),
             "run_dir": str(RUN), "source_checkpoint": str(SOURCE_CHECKPOINT),
             "gpu_ids": PATHS["gpu_ids"], **extra}
    write_json(AUDIT / "queue_status.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def check_prepared():
    params = json.loads((RUN / "parameters.json").read_text())
    initialized = json.loads((RUN / "initialization_checkpoint.json").read_text())
    assert params["gpu_count"] == len(PATHS["gpu_ids"]) == 8
    assert params["global_batch_size"] == 32
    assert params["detection_strides"] == [4, 8, 16, 32]
    assert params["architecture"] is None
    assert params["model"] == str(SOURCE_CHECKPOINT)
    assert initialized["sha256"] == file_sha256(SOURCE_CHECKPOINT)
    assert params["train"]["epochs"] == 30
    assert params["data_root"] == str(DATA)
    assert params["predict"]["conf"] == 0.001
    manifest = json.loads((RUN / "manifest.json").read_text())
    assert manifest["status"] in {"prepared", "queued"}
    return params


def gpu_blockers():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True)
    pids = sorted({int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()})
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True)
    used = {int(row.split(",")[0]): int(row.split(",")[1]) for row in result.stdout.splitlines()}
    if not all(index in used for index in PATHS["gpu_ids"]):
        raise RuntimeError("requested GPUs disappeared")
    return pids, {index: used[index] for index in PATHS["gpu_ids"] if used[index] > 1024}


def blocking_job_alive():
    path = Path("/proc") / str(PATHS["blocking_pid"]) / "cmdline"
    try:
        return str(PATHS["blocking_run"]) in path.read_bytes().replace(b"\0", b" ").decode()
    except FileNotFoundError:
        return False


def wait_for_resources():
    previous = None
    idle_checks = 0
    while True:
        pids, memory = gpu_blockers()
        blocking = blocking_job_alive()
        snapshot = (blocking, tuple(pids), tuple(memory.keys()))
        if blocking or pids or memory:
            idle_checks = 0
            if snapshot != previous:
                state("queued", reason="waiting for existing job and all 8 GPUs to become idle",
                      blocking_job_alive=blocking, blocking_pids=pids, occupied_memory_mib=memory)
                previous = snapshot
            time.sleep(30)
            continue
        idle_checks += 1
        if idle_checks >= 2:
            return
        state("checking_idle", reason="confirming GPU availability for a second check")
        time.sleep(15)


def score_prediction(folder):
    prediction = folder / "predictions/val.bbox.json"
    validation = validate_predictions(DATA / "val.json", prediction)
    write_json(folder / "evaluation/val_prediction_validation.json", validation)
    if not validation["ok"]:
        raise ValueError(validation["errors"][:5])
    return evaluate_prediction_file(DATA / "val.json", prediction, folder, None, validation)


def baseline_comparison():
    folder = AUDIT / "baseline_conf0001"
    filtered = AUDIT / "baseline_conf025_postfilter"
    for target in (folder, filtered):
        for child in ("logs", "predictions", "evaluation"):
            (target / child).mkdir(parents=True, exist_ok=False)
    predict = {"imgsz": 960, "batch": 4, "conf": 0.001, "max_det": 100}
    write_json(folder / "predict.json", predict)
    command = [sys.executable, "-m", "ego_detection.yolo26", "predict",
               "--run-dir", str(SOURCE), "--split", "val",
               "--checkpoint", str(SOURCE_CHECKPOINT), "--data-root", str(DATA),
               "--predict-json", str(folder / "predict.json"), "--output-dir", str(folder)]
    _run_logged(command, folder / "logs/infer_val.log", cwd=ROOT)
    low = score_prediction(folder)
    predictions = json.loads((folder / "predictions/val.bbox.json").read_text())
    high_predictions = [row for row in predictions if row["score"] > 0.25]
    write_json(filtered / "predictions/val.bbox.json", high_predictions)
    write_json(filtered / "predict.json", {**predict, "conf": 0.25,
               "method": "score-filter the same conf=0.001 predictions; no second inference"})
    high = score_prediction(filtered)
    summary = {"checkpoint": str(SOURCE_CHECKPOINT),
               "checkpoint_sha256": file_sha256(SOURCE_CHECKPOINT),
               "validation": str(DATA / "val.json"),
               "conf0001": low, "conf025_postfilter": high,
               "detections": {"conf0001": len(predictions), "conf025": len(high_predictions)},
               "caveat": "Course validation images occurred in source checkpoint training. "
                         "These are diagnostic metrics, not independent generalization."}
    write_json(AUDIT / "baseline_comparison.json", summary)
    return summary


def finetune(params):
    train_yolo(RUN, len(PATHS["gpu_ids"]))
    verify_yolo_checkpoints(RUN, params)
    state("evaluating_finetuned_validation")
    infer_yolo(RUN, "val")
    metrics = evaluate(RUN)
    state("exporting_finetuned_test_submission")
    prediction = infer_yolo(RUN, "test")
    submission = RUN / "submission.csv"
    export_submission(DATA / "test.json", prediction, submission)
    validation = validate_submission(DATA / "test.json", submission)
    write_json(RUN / "evaluation/submission_validation.json", validation)
    if not validation["ok"]:
        raise ValueError(validation["errors"][:5])
    _manifest(RUN, status="completed", submission=str(submission),
              validation_caveat="Course val/test appeared in full-data stage-one training")
    return {"metrics": metrics, "submission": str(submission), "validation": validation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    params = check_prepared()
    if args.check:
        print(json.dumps({"check": "passed", "run": str(RUN), "gpu_count": params["gpu_count"]}))
        return
    with (AUDIT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            wait_for_resources()
            params = check_prepared()
            state("baseline_validation")
            baseline = baseline_comparison()
            state("training")
            final = finetune(params)
            if file_sha256(SOURCE_CHECKPOINT) != json.loads(
                    (RUN / "initialization_checkpoint.json").read_text())["sha256"]:
                raise RuntimeError("source checkpoint changed during the experiment")
            write_json(AUDIT / "final_comparison.json", {
                "baseline": baseline, "posttrain": final, "finished_at": timestamp()})
            state("completed", **final)
        except Exception as exc:
            state("failed", error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
