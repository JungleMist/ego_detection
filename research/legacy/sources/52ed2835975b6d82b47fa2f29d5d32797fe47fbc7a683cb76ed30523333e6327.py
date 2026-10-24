"""Fresh, isolated inference followed by a frozen-partition WBF search."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def worker(name, source):
    target = HERE / "fresh" / name
    target.mkdir(parents=True, exist_ok=False)
    for directory in ("predictions", "evaluation", "logs", "ultralytics_settings", "matplotlib_cache"):
        (target / directory).mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(target / "ultralytics_settings")
    os.environ["MPLCONFIGDIR"] = str(target / "matplotlib_cache")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(HERE / "snapshot/src"))
    import torch
    from ego_detection.yolo26 import _predict_worker
    from ego_detection.predictions import validate_predictions

    params = json.loads((source / "parameters.json").read_text())
    fingerprints = json.loads((source / "dataset_fingerprint.json").read_text())
    checkpoint = (source / "checkpoints/best.pt").resolve(strict=True)
    tracked = [source / filename for filename in ("manifest.json", "parameters.json", "dataset_fingerprint.json",
                                                 "image_map.json", "category_mapping.json")]
    tracked += [checkpoint, Path(params["data_root"]) / "val.json", Path(params["data_root"]) / "test.json"]
    before = {str(path): sha(path) for path in tracked}
    for filename in ("parameters.json", "dataset_fingerprint.json", "config.yaml"):
        shutil.copy2(source / filename, target / filename)
    record = {"status": "running", "source_run": str(source), "name": name,
              "source_files": before, "started_at": time.time(), "splits": {},
              "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}
    write(target / "manifest.json", record)
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    try:
        for split in ("val", "test"):
            metadata = Path(params["data_root"]) / f"{split}.json"
            assert sha(metadata) == fingerprints[f"{split}.json"]
            started = time.monotonic()
            _predict_worker(source, params, split, checkpoint, output_dir=target)
            prediction = target / f"predictions/{split}.bbox.json"
            validation = validate_predictions(metadata, prediction)
            assert validation["ok"], validation
            write(target / f"evaluation/{split}_prediction_validation.json", validation)
            summary = json.loads((target / f"evaluation/{split}_inference_summary.json").read_text())
            assert summary["checkpoint_sha256"] == before[str(checkpoint)]
            assert summary["metadata_sha256"] == before[str(metadata)]
            assert summary["prediction_sha256"] == sha(prediction)
            old_prediction = source / f"predictions/{split}.bbox.json"
            record["splits"][split] = {"seconds": time.monotonic() - started, "summary": summary,
                                      "original_prediction_sha256": sha(old_prediction),
                                      "byte_identical_to_original": sha(old_prediction) == sha(prediction)}
            write(target / "manifest.json", record)
        assert before == {path: sha(path) for path in before}
        record.update(status="completed", finished_at=time.time())
    except BaseException as error:
        record.update(status="failed", error=repr(error), finished_at=time.time())
        raise
    finally:
        write(target / "manifest.json", record)


def launch_worker(item):
    gpu, (name, source) = item
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    log = HERE / f"fresh_{name}.log"
    with log.open("w") as stream:
        subprocess.run([str(ROOT / ".venv/bin/python"), "-u", str(Path(__file__).resolve()),
                        "worker", name, str((ROOT / source).resolve())], env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    return name


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(sys.argv[2], Path(sys.argv[3]))
        return
    config = json.loads((HERE / "config.json").read_text())
    status = {"status": "inferring", "completed": [], "started_at": time.time()}
    write(HERE / "pipeline_status.json", status)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(launch_worker, item) for item in enumerate(config["sources"].items())]
            for future in as_completed(futures):
                name = future.result()
                status["completed"].append(name)
                write(HERE / "pipeline_status.json", status)
                print("INFERENCE_COMPLETED", name, flush=True)
        config["sources"] = {name: str((HERE / "fresh" / name).relative_to(ROOT)) for name in config["sources"]}
        write(HERE / "config_fresh.json", config)
        status["status"] = "searching"
        write(HERE / "pipeline_status.json", status)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"}
        with (HERE / "search.log").open("w") as stream:
            subprocess.run([str(ROOT / "outputs/analysis/four_seed_wbf_20261022_env/bin/python"),
                            "-u", str(HERE / "run_search.py"), "--config", str(HERE / "config_fresh.json"),
                            "--output-dir", str(HERE / "results"), "--workers", "6"],
                           env=env, stdout=stream, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
        status.update(status="completed", finished_at=time.time())
    except BaseException as error:
        status.update(status="failed", error=repr(error), finished_at=time.time())
        raise
    finally:
        write(HERE / "pipeline_status.json", status)


if __name__ == "__main__":
    main()
