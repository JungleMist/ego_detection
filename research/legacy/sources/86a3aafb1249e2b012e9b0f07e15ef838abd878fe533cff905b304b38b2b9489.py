import csv
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT/"queue_manifest.json").read_text())
DEPLOY = ROOT.parent.parent
PYTHON = str(DEPLOY/".venv/bin/python")

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temporary, path)

def gpu_snapshot():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True, timeout=20).strip().splitlines()
    devices = []
    for row in rows:
        index, memory, utilization = [int(value.strip()) for value in row.split(",")]
        devices.append({"index": index, "memory_used_mib": memory, "utilization_percent": utilization})
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
    return devices, apps

def predecessor_snapshot():
    listing = subprocess.check_output(["ps", "-u", "sujunhang", "-o", "args="], text=True, timeout=20)
    result = []
    for item in MANIFEST["predecessors"]:
        path = Path(item["job_directory"])
        process_running = any(str(path/"train.py") in line or str(path/"run_worker.sh") in line for line in listing.splitlines())
        exit_file = Path(item["output_dir"])/"process_exit.json"
        exit_data = json.loads(exit_file.read_text()) if exit_file.exists() else None
        result.append({"seed": item["seed"], "process_running": process_running, "process_exit": exit_data})
    return result

def readiness(wait_for_predecessors=True):
    dependencies = predecessor_snapshot() if wait_for_predecessors else []
    if any(item["process_running"] for item in dependencies):
        return False, "waiting_for_predecessor_trainings", {"predecessors": dependencies}
    devices, apps = gpu_snapshot()
    detail = {"predecessors": dependencies, "gpu_snapshot": devices}
    if len(devices) != 8 or sorted(item["index"] for item in devices) != list(range(8)):
        return False, "waiting_for_eight_gpus", detail
    if apps or any(item["memory_used_mib"] >= 512 for item in devices):
        return False, "waiting_for_all_gpus_idle", detail
    return True, "ready", detail

def wait_until_ready(state):
    previous_reason = None
    while True:
        ready, reason, detail = readiness()
        state.update(status=reason, checked_at=now(), readiness=detail)
        write_json(ROOT/"queue_state.json", state)
        if reason != previous_reason:
            print(now(), reason, json.dumps(detail), flush=True)
            previous_reason = reason
        if ready:
            return
        time.sleep(30)

def validate_before_start(item):
    job = Path(item["job_directory"])
    settings = json.loads((job/"settings.json").read_text())
    run = Path(item["output_dir"])
    assert not (run/"train.log").exists(), "Preserving an existing run; queue will not overwrite it."
    assert not (run/"metrics.csv").exists()
    assert shutil.disk_usage(run).free > 25 * 1024**3, "Insufficient free storage to retain checkpoints."
    weights = Path(settings["pretrained"]["local_path"])
    expected = json.loads((job/"weights_manifest.json").read_text())
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == expected["sha256"]
    for record in json.loads((job/"data_manifest.json").read_text())["splits"].values():
        for path_key, hash_key in [("source_annotation", "source_sha256"), ("derived_annotation", "derived_sha256")]:
            assert hashlib.sha256(Path(record[path_key]).read_bytes()).hexdigest() == record[hash_key]
    subprocess.run([PYTHON, "-c", "import json,sys; from rfdetr.config import TrainConfig; d=json.load(open(sys.argv[1])); c=TrainConfig(**d['train']); assert c.devices*c.batch_size*c.grad_accum_steps==64; assert c.seed==42 and c.epochs==80 and c.early_stopping_patience==5 and c.resume is None", str(job/"settings.json")], check=True)

def summarize(item, returncode):
    run = Path(item["output_dir"])
    rows = list(csv.DictReader((run/"metrics.csv").open())) if (run/"metrics.csv").exists() else []
    val = [row for row in rows if row.get("val/ema_mAP_50_95") or row.get("val/mAP_50_95")]
    text = (run/"train.log").read_text(errors="replace") if (run/"train.log").exists() else ""
    best = max(val, key=lambda row: float(row.get("val/ema_mAP_50_95") or row.get("val/mAP_50_95"))) if val else None
    result = {"status": "completed" if returncode == 0 else "failed", "exit_code": returncode, "finished_at": now(),
        "completed_validation_epochs": len(val), "actual_early_stopping": "Signaling Trainer to stop" in text,
        "latest_metric_row": {key:value for key,value in rows[-1].items() if value} if rows else None,
        "best_validation": {key:value for key,value in best.items() if value} if best else None,
        "optimizer_verified": (run/"optimizer_runtime_verification.json").exists()}
    for name in ["checkpoint_best_ema.pth", "checkpoint_best_total.pth"]:
        path = run/name
        if path.exists():
            result[name+"_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    actual_path = run/"training_config.json"
    if actual_path.exists():
        baseline = json.loads((ROOT/"baseline_effective_config.json").read_text())
        actual = json.loads(actual_path.read_text())
        diff = {key:{"old":baseline["train_config"].get(key), "new":value} for key,value in actual["train_config"].items() if baseline["train_config"].get(key) != value}
        expected = json.loads((Path(item["job_directory"])/"config_changes.json").read_text())
        result["effective_config_diff_matches"] = diff == expected
        result["model_config_matches_baseline"] = actual["model_config"] == baseline["model_config"]
    write_json(run/"experiment_summary.json", result)
    return result

def main():
    lock_path = DEPLOY/"gpu8_training_queue.lock"
    state = {"status":"waiting_for_queue_lock", "started_at":now(), "queue_pid":os.getpid(),
        "queue_directory":str(ROOT), "jobs":[{**item,"status":"queued"} for item in MANIFEST["jobs"]]}
    write_json(ROOT/"queue_state.json", state)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(now(), "queue_lock_acquired", flush=True)
        for item in state["jobs"]:
            wait_until_ready(state)
            validate_before_start(item)
            item.update(status="running", started_at=now())
            state.update(status="running", active_job=item["tag"], checked_at=now())
            write_json(ROOT/"queue_state.json", state)
            print(now(), "launching", item["tag"], flush=True)
            process = subprocess.Popen(["bash", str(Path(item["job_directory"])/"run_worker.sh"), "42", "--accept-platform-model-license"])
            item["worker_pid"] = process.pid
            write_json(ROOT/"queue_state.json", state)
            last_step = None
            while process.poll() is None:
                state["checked_at"] = now()
                metrics = Path(item["output_dir"])/"metrics.csv"
                if metrics.exists():
                    try:
                        rows = list(csv.DictReader(metrics.open()))
                        if rows:
                            item["latest_epoch_zero_based"] = rows[-1].get("epoch")
                            item["latest_step"] = rows[-1].get("step")
                            if item["latest_step"] != last_step:
                                last_step = item["latest_step"]
                    except (OSError, csv.Error):
                        pass
                write_json(ROOT/"queue_state.json", state)
                time.sleep(30)
            result = summarize(item, process.returncode)
            item.update(status=result["status"], result=result)
            state["active_job"] = None
            write_json(ROOT/"queue_state.json", state)
            print(now(), item["tag"], result["status"], "exit_code", process.returncode, flush=True)
        state.update(status="finished", finished_at=now(), checked_at=now())
        write_json(ROOT/"queue_state.json", state)
        summaries = [{"tag":item["tag"], "lr":item["lr"], "beta1":item["beta1"], **item["result"]} for item in state["jobs"]]
        valid = [item for item in summaries if item["status"]=="completed" and item["best_validation"]]
        ranked = sorted(valid, key=lambda item:float(item["best_validation"].get("val/ema_mAP_50_95") or item["best_validation"].get("val/mAP_50_95")), reverse=True)
        write_json(ROOT/"summary.json", {"status":"finished", "finished_at":now(), "jobs":summaries, "validation_ranking":[item["tag"] for item in ranked]})
        print(now(), "all_four_experiments_finished", flush=True)

if __name__ == "__main__":
    main()
