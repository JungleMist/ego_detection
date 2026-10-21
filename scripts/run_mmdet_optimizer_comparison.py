"""Run the fixed-budget AdamW/MuSGD detector comparison sequentially."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


CONFIGS = [
    "deformable_detr/deformable_detr_r50_adamw_80e_960p_accum64_aug.py",
    "faster_rcnn/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_aug.py",
    "deformable_detr/deformable_detr_r50_musgd_80e_960p_accum64_aug.py",
    "faster_rcnn/faster_rcnn_r50_fpn_giou_musgd_80e_960p_accum64_aug.py",
]


def comparison_configs(backbone_depth):
    if backbone_depth not in (50, 101):
        raise ValueError("backbone_depth must be 50 or 101")
    return [path.replace("_r50_", f"_r{backbone_depth}_") for path in CONFIGS]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_completed_run(run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest.get("status") != "completed":
        raise RuntimeError(f"Run did not complete: {run_dir}")
    epochs = [int(v) for v in re.findall(r"Epoch\(val\) \[(\d+)\].*coco/bbox_mAP:",
                                        (run_dir / "logs/train.log").read_text())]
    if epochs != list(range(1, 81)):
        raise RuntimeError(f"Run did not finish 80 validation epochs: {run_dir}")
    if Path(manifest["infer_val_checkpoint"]).resolve() != Path(manifest["infer_test_checkpoint"]).resolve():
        raise RuntimeError(f"Validation and submission weights differ: {run_dir}")
    return json.loads((run_dir / "logs/metrics.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--backbone-depth", type=int, choices=(50, 101), default=50)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if args.gpus < 1 or len(devices) != args.gpus or len(set(devices)) != args.gpus:
        parser.error("devices must contain one unique physical GPU index per requested GPU")
    project = Path(__file__).resolve().parents[1]
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    (output / "preflight").mkdir()
    status = dict(status="preparing", created_at=datetime.now().astimezone().isoformat(),
                  gpus=args.gpus, devices=args.devices, backbone_depth=args.backbone_depth, jobs=[])
    record = output / "status.json"
    write_json(record, status)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.devices, CUBLAS_WORKSPACE_CONFIG=":4096:8",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", PYTHONUNBUFFERED="1")
    env["PATH"] = str(Path.home() / ".local/bin") + os.pathsep + env.get("PATH", "")
    # prepare() also calls uv and queries CUDA in this supervisor process.
    os.environ.update(env)
    lock_path = project / "outputs/.mmdet_optimizer_comparison.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            from mmengine.config import Config
            from ego_detection.experiment import prepare
            fingerprints = None
            for relative in comparison_configs(args.backbone_depth):
                source = project / "configs/experiments" / relative
                cfg = Config.fromfile(str(source))
                if cfg.train_cfg.max_epochs != 80 or cfg.load_from is not None or cfg.resume:
                    raise ValueError(f"Not a fresh fixed 80-epoch run: {source}")
                if any(h["type"] == "EarlyStoppingHook" for h in cfg.custom_hooks):
                    raise ValueError(f"Early stopping remains enabled: {source}")
                frozen = output / "configs" / source.name
                cfg.dump(str(frozen))
                preflight = output / "preflight" / source.stem
                prepare(frozen, preflight, args.gpus)
                fingerprint = json.loads((preflight / "dataset_fingerprint.json").read_text())
                if fingerprints is not None and fingerprints != fingerprint:
                    raise ValueError("Comparison datasets differ")
                fingerprints = fingerprint
                status["jobs"].append(dict(name=source.stem, source=str(source), config=str(frozen),
                                           run_dir=str(output / "runs" / source.stem), status="pending"))
            status["dataset_fingerprint"] = fingerprints
            tracked = list((project / "src/ego_detection").glob("*.py")) + [Path(__file__).resolve()]
            tracked += [project / "resource/mm/tools" / name for name in ("train.py", "test.py")]
            tracked += [project / "resource/eval.py"] + list((output / "configs").glob("*.py"))
            hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
            write_json(output / "source_hashes.json", hashes)
            for index, job in enumerate(status["jobs"]):
                status.update(status="waiting_for_idle_gpus", current_job=index + 1)
                write_json(record, status)
                while True:
                    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                                             "--format=csv,noheader,nounits"],
                                            text=True, capture_output=True, check=True)
                    if not result.stdout.strip():
                        break
                    time.sleep(30)
                if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest
                       for p, digest in hashes.items()):
                    raise RuntimeError("Training code or frozen configs changed after preflight")
                from ego_detection.data import dataset_fingerprint
                current = dataset_fingerprint(project / "resource/data")
                if any(current.get(k) != v for k, v in fingerprints.items() if not k.startswith("derived_data/")):
                    raise RuntimeError("Dataset metadata changed after preflight")
                command = [sys.executable, "-u", "-m", "ego_detection", "run-baseline",
                           "--config", job["config"], "--gpus", str(args.gpus), "--run-dir", job["run_dir"]]
                job.update(status="running", started_at=datetime.now().astimezone().isoformat(), command=command)
                with (output / f"{index + 1:02d}_runner.log").open("w") as log:
                    child = subprocess.Popen(command, cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
                    job["runner_pid"] = child.pid
                    status["status"] = "running"
                    write_json(record, status)
                    code = child.wait()
                if code:
                    job.update(status="failed", returncode=code)
                    raise RuntimeError(f"Experiment failed: {job['name']} (exit {code})")
                job.update(metrics=validate_completed_run(Path(job["run_dir"])), status="completed",
                           finished_at=datetime.now().astimezone().isoformat())
                write_json(record, status)
            status.update(status="completed", finished_at=datetime.now().astimezone().isoformat())
            write_json(record, status)
        except Exception as error:
            status.update(status="failed", error=str(error), updated_at=datetime.now().astimezone().isoformat())
            write_json(record, status)
            raise


if __name__ == "__main__":
    main()
