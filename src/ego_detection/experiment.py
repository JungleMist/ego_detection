"""Thin MMDetection orchestration and reproducible run artifacts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .data import dataset_fingerprint, load_coco, validate_dataset, write_clean_train
from .predictions import validate_predictions
from .runs import invocation, new_run_dir, pipeline_name, timestamp
from .submission import export_submission


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COURSE_ROOT = PROJECT_ROOT / "resource"
DATA_ROOT = COURSE_ROOT / "data"
DEFAULT_CONFIG = PROJECT_ROOT / "configs/baseline/faster_rcnn_r50_fpn_giou_20e.py"
VALID_CUBLAS_WORKSPACE_CONFIGS = {":4096:8", ":16:8"}
CHECKPOINT_LOAD_ENV = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"


def _configure_cublas_workspace() -> str:
    """Configure cuBLAS before a deterministic CUDA training process starts."""
    value = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if value not in VALID_CUBLAS_WORKSPACE_CONFIGS:
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 "
                         "for deterministic CUDA training")
    return value


def _configure_checkpoint_loading() -> str:
    """Allow MMEngine's trusted local checkpoints under PyTorch 2.6+.

    MMEngine 0.10.x calls torch.load without ``weights_only``. Stage 1
    checkpoints contain MMEngine HistoryBuffer objects, so safe weights-only
    loading cannot deserialize them. The checkpoint paths are produced by this
    pipeline or explicitly supplied by the user.
    """
    return os.environ.setdefault(CHECKPOINT_LOAD_ENV, "1")


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def environment_text() -> str:
    lines = [f"UTC: {datetime.now(timezone.utc).isoformat()}", f"OS: {platform.platform()}",
             f"Python: {sys.version}", f"Executable: {sys.executable}",
             f"CUBLAS_WORKSPACE_CONFIG: {os.environ.get('CUBLAS_WORKSPACE_CONFIG', 'unset')}",
             f"{CHECKPOINT_LOAD_ENV}: {os.environ.get(CHECKPOINT_LOAD_ENV, 'unset')}"]
    for name in ("torch", "torchvision", "mmengine", "mmcv", "mmdet", "pycocotools"):
        lines.append(f"{name}: {_version(name)}")
    try:
        import torch
        lines.extend([f"CUDA runtime: {torch.version.cuda}", f"CUDA available: {torch.cuda.is_available()}",
                      f"GPU count: {torch.cuda.device_count()}"])
        for index in range(torch.cuda.device_count()):
            lines.append(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    except ImportError:
        lines.append("CUDA available: unknown (torch not installed)")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            text=True, capture_output=True, check=False) if shutil.which("nvidia-smi") else None
    lines.append(f"NVIDIA driver: {driver.stdout.strip() if driver and driver.returncode == 0 else 'unavailable'}")
    return "\n".join(lines) + "\n"


def _require_mm():
    missing = [name for name in ("mmengine", "mmcv", "mmdet", "pycocotools") if _version(name) == "not installed"]
    if missing:
        raise RuntimeError(f"MMDetection environment is incomplete: {', '.join(missing)}. See README.md")
    from mmengine.config import Config
    import mmdet  # noqa: F401
    return Config


def _require_cuda(num_gpus: int) -> None:
    import torch

    if num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if available < num_gpus:
        raise RuntimeError(f"full MMDetection baseline requires {num_gpus} CUDA GPU(s); found {available}. "
                           "Use `device-smoke --device mps` for macOS device/data debugging.")


def check_training_environment(config_path: Path, num_gpus: int) -> dict:
    """Fail fast on the selected CUDA/MMCV stack before allocating a run directory."""
    _require_cuda(num_gpus)
    Config = _require_mm()
    import torch

    cfg = Config.fromfile(str(config_path.resolve()))
    head_path = cfg.get("class_head_path")
    if not isinstance(head_path, str):
        raise ValueError(f"config must declare class_head_path: {config_path}")
    target = cfg
    try:
        for key in head_path.split("."):
            target = target[key]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid class_head_path: {head_path}") from exc
    if not isinstance(target, int):
        raise ValueError(f"class head value must be an integer: {head_path}")
    model_type = cfg.model.type
    try:
        if model_type == "FasterRCNN":
            from mmcv.ops import RoIAlign  # noqa: F401
        elif model_type == "DeformableDETR":
            from mmcv.ops import MultiScaleDeformableAttention  # noqa: F401
        else:
            raise ValueError(f"unsupported Stage 1 model: {model_type}")
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"required MMCV compiled ops are unavailable for {model_type}: {exc}") from exc
    return {"config": str(config_path.resolve()), "model": model_type,
            "cuda_gpus_requested": num_gpus,
            "cuda_gpus_available": torch.cuda.device_count(),
            "cuda_device_names": [torch.cuda.get_device_name(index) for index in range(num_gpus)],
            "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "mmcv": _version("mmcv"), "mmengine": _version("mmengine"),
            "mmdet": _version("mmdet")}


def set_head_classes(config: dict, path: str, count: int) -> None:
    """Set a model head size at the config-defined path."""
    keys = path.split(".")
    target = config
    for key in keys[:-1]:
        target = target[key]
    if keys[-1] not in target:
        raise KeyError(f"class head path does not exist: {path}")
    target[keys[-1]] = count


def _configure_gradient_accumulation(config: dict, num_gpus: int) -> dict:
    """Resolve an effective batch target and MMEngine's microbatch-only LR scaling."""
    batch_size = config["train_dataloader"]["batch_size"]
    for name, value in (("num_gpus", num_gpus), ("train_dataloader.batch_size", batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    global_batch_size = num_gpus * batch_size
    wrapper = config["optim_wrapper"]
    target = config.get("effective_batch_size")
    if target is not None:
        if type(target) is not int or target < 1:
            raise ValueError("effective_batch_size must be a positive integer")
        if target % global_batch_size or target < global_batch_size:
            raise ValueError("effective_batch_size must be a positive multiple of "
                             f"global batch size ({global_batch_size})")
        wrapper["accumulative_counts"] = target // global_batch_size
    counts = wrapper.get("accumulative_counts", 1)
    if type(counts) is not int or counts < 1:
        raise ValueError("optim_wrapper.accumulative_counts must be a positive integer")
    effective_batch_size = global_batch_size * counts
    auto_scale_lr = config.get("auto_scale_lr", {})
    if counts > 1 and auto_scale_lr.get("enable", False):
        base_batch_size = auto_scale_lr.get("base_batch_size")
        if type(base_batch_size) not in (int, float) or not 0 < base_batch_size < float("inf"):
            raise ValueError("auto_scale_lr.base_batch_size must be positive and finite")
        factor = effective_batch_size / base_batch_size
        wrapper["optimizer"]["lr"] *= factor
        # Runner.scale_lr ignores accumulative_counts; resolve scaling once here,
        # before optimizer construction applies the parameter-wise multipliers.
        config["resolved_auto_scale_lr"] = dict(
            base_batch_size=base_batch_size, effective_batch_size=effective_batch_size,
            factor=factor)
        auto_scale_lr["enable"] = False
    return dict(per_gpu_batch_size=batch_size, global_batch_size=global_batch_size,
                accumulative_counts=counts, effective_batch_size=effective_batch_size)


def prepare(config_path: Path, run_dir: Path, num_gpus: int, data_root: Path = DATA_ROOT) -> Path:
    if num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    started_at = timestamp()
    config_path, run_dir, data_root = config_path.resolve(), run_dir.resolve(), data_root.resolve()
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    report = validate_dataset(data_root)
    source_train = load_coco(data_root / "train.json")
    dropped = [item["id"] for item in source_train["annotations"]
               if isinstance(item.get("bbox"), list) and len(item["bbox"]) == 4
               and all(type(value) in (int, float) for value in item["bbox"])
               and (item["bbox"][2] <= 0 or item["bbox"][3] <= 0)]
    expected_errors = {f"train: invalid annotation {item}: bbox width and height must be positive" for item in dropped}
    if set(report["errors"]) != expected_errors:
        raise ValueError(f"dataset validation failed: {report['errors'][:5]}")
    Config = _require_mm()
    cfg = Config.fromfile(str(config_path))
    batch_settings = _configure_gradient_accumulation(cfg, num_gpus)
    if cfg.get("randomness", {}).get("deterministic", False):
        _configure_cublas_workspace()
    category_names = tuple(item["name"] for item in report["categories"])
    head_path = cfg.get("class_head_path")
    if not isinstance(head_path, str):
        raise ValueError(f"config must declare class_head_path: {config_path}")
    set_head_classes(cfg, head_path, len(category_names))
    for split in ("train", "val", "test"):
        dataset = cfg[f"{split}_dataloader"].dataset
        dataset.data_root = str(data_root) + os.sep
        dataset.ann_file = f"{split}.json"
        dataset.data_prefix.img = "images/"
        dataset.metainfo.classes = category_names
    cfg.val_evaluator.ann_file = str(data_root / "val.json")
    cfg.test_evaluator.ann_file = str(data_root / "test.json")
    cfg.test_evaluator.outfile_prefix = str(run_dir / "predictions" / "test")
    cfg.work_dir = str(run_dir)
    run_dir.mkdir(parents=True)
    for folder in ("logs", "predictions", "evaluation", "checkpoints", "visualizations"):
        (run_dir / folder).mkdir()
    train_annotations = data_root / "train.json"
    if dropped:
        train_annotations = run_dir / "derived_data/train.json"
        if write_clean_train(data_root / "train.json", train_annotations) != dropped:
            raise RuntimeError("source train annotations changed during preparation")
        report["derived_train"] = {"path": str(train_annotations), "dropped_annotation_ids": dropped,
                                   "reason": "nonpositive bbox width or height"}
        cfg.train_dataloader.dataset.ann_file = str(train_annotations)
    cfg.dump(str(run_dir / "config.py"))
    (run_dir / "environment.txt").write_text(environment_text(), encoding="utf-8")
    (run_dir / "command.txt").write_text(invocation() + "\n", encoding="utf-8")
    fingerprints = dataset_fingerprint(data_root)
    if dropped:
        fingerprints["derived_data/train.json"] = hashlib.sha256(train_annotations.read_bytes()).hexdigest()
    _write_json(run_dir / "dataset_fingerprint.json", fingerprints)
    _write_json(run_dir / "data_validation.json", report)
    frozen = subprocess.run(["uv", "pip", "freeze", "--python", sys.executable],
                            text=True, capture_output=True, check=True)
    (run_dir / "environment-lock.txt").write_text(frozen.stdout, encoding="utf-8")
    seed = cfg.randomness.seed if "randomness" in cfg else None
    parameters = {"config_source": str(config_path), "data_root": str(data_root),
                  "gpu_count": num_gpus, "seed": seed,
                  "dataset_preprocessing": report["preprocessing"],
                  "deterministic": bool(cfg.get("randomness", {}).get("deterministic", False)),
                  "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  "torch_force_no_weights_only_load": os.environ.get(CHECKPOINT_LOAD_ENV),
                  "max_epochs": cfg.train_cfg.max_epochs,
                  **batch_settings,
                  "train_num_workers": cfg.train_dataloader.num_workers,
                  "optimizer": dict(cfg.optim_wrapper.optimizer),
                  "auto_scale_lr": dict(cfg.get("auto_scale_lr", {})),
                  "resolved_auto_scale_lr": cfg.get("resolved_auto_scale_lr"),
                  "param_scheduler": cfg.param_scheduler}
    _write_json(run_dir / "parameters.json", parameters)
    manifest = {"experiment_id": run_dir.name, "stage": "baseline", "model": config_path.stem,
                "pipeline": pipeline_name(config_path), "run_dir": str(run_dir),
                "started_at": started_at, "updated_at": timestamp(),
                "history": [{"status": "prepared", "at": timestamp()}],
                "invocation": invocation(), "parameters": "parameters.json",
                "config_source": str(config_path), "config_snapshot": "config.py", "seed": seed,
                "dataset": {"train": str(train_annotations), "val": str(data_root / "val.json"),
                            "test": str(data_root / "test.json")},
                "dataset_preprocessing": report["preprocessing"],
                "source_train": str(data_root / "train.json"), "dropped_train_annotation_ids": dropped,
                "gpu_count": num_gpus, **batch_settings, "status": "prepared"}
    _write_json(run_dir / "manifest.json", manifest)
    return run_dir


def _manifest(run_dir: Path, **updates) -> None:
    path = run_dir / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if "status" in updates:
        value.setdefault("history", []).append({"status": updates["status"], "at": timestamp()})
        if updates["status"] in {"completed", "failed", "train_failed"}:
            value["finished_at"] = timestamp()
    value["updated_at"] = timestamp()
    value.update(updates)
    _write_json(path, value)


def _run_logged(command: list[str], log_path: Path, cwd: Path = PROJECT_ROOT) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + shlex.join(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log.write(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def _checkpoint(run_dir: Path) -> Path:
    linked = run_dir / "checkpoints" / "final.pth"
    if linked.is_file():
        return linked
    epochs = sorted(run_dir.glob("epoch_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    if not epochs:
        raise FileNotFoundError(f"no epoch checkpoint in {run_dir}")
    return epochs[-1]


def train(run_dir: Path, num_gpus: int) -> Path:
    run_dir = run_dir.resolve()
    cublas_workspace_config = _configure_cublas_workspace()
    checkpoint_load_mode = _configure_checkpoint_loading()
    _require_cuda(num_gpus)
    _require_mm()
    if num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    config = run_dir / "config.py"
    if not config.is_file():
        raise FileNotFoundError(config)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if num_gpus != manifest["gpu_count"]:
        raise ValueError(f"num_gpus differs from prepared run ({manifest['gpu_count']})")
    tool = COURSE_ROOT / "mm/tools/train.py"
    if num_gpus == 1:
        command = [sys.executable, str(tool), str(config), "--work-dir", str(run_dir)]
    else:
        command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(num_gpus),
                   str(tool), str(config), "--launcher", "pytorch", "--work-dir", str(run_dir)]
    _manifest(run_dir, status="training")
    _manifest(run_dir, train_command=shlex.join(command),
              cublas_workspace_config=cublas_workspace_config,
              torch_force_no_weights_only_load=checkpoint_load_mode)
    try:
        _run_logged(command, run_dir / "logs/train.log")
        checkpoint = _checkpoint(run_dir)
        link = run_dir / "checkpoints/final.pth"
        if not link.exists():
            link.symlink_to(checkpoint)
        best = sorted(run_dir.glob("best_*.pth"))
        if best:
            (run_dir / "checkpoints/best.pth").symlink_to(best[-1])
        _manifest(run_dir, status="trained", final_checkpoint=str(checkpoint))
        return checkpoint
    except Exception:
        _manifest(run_dir, status="train_failed")
        raise


def infer(run_dir: Path, split: str, checkpoint: Path | None = None) -> Path:
    if split not in ("val", "test"):
        raise ValueError("split must be val or test")
    run_dir = run_dir.resolve()
    checkpoint_load_mode = _configure_checkpoint_loading()
    _require_cuda(1)
    Config = _require_mm()
    checkpoint = checkpoint.resolve() if checkpoint else _checkpoint(run_dir)
    cfg = Config.fromfile(str(run_dir / "config.py"))
    cfg.test_dataloader = cfg[f"{split}_dataloader"]
    prefix = run_dir / "predictions" / split
    cfg.test_evaluator = dict(type="CocoMetric", metric="bbox", format_only=True,
                              ann_file=str(Path(cfg.test_dataloader.dataset.data_root) / f"{split}.json"),
                              outfile_prefix=str(prefix))
    inference_config = run_dir / f"{split}_inference_config.py"
    cfg.dump(str(inference_config))
    command = [sys.executable, str(COURSE_ROOT / "mm/tools/test.py"), str(inference_config),
               str(checkpoint), "--work-dir", str(run_dir / "evaluation")]
    _manifest(run_dir, status=f"inferring_{split}", **{f"infer_{split}_command": shlex.join(command),
                          f"infer_{split}_checkpoint": str(checkpoint),
                          "torch_force_no_weights_only_load": checkpoint_load_mode})
    _run_logged(command, run_dir / f"logs/infer_{split}.log")
    output = Path(f"{prefix}.bbox.json")
    if not output.is_file():
        raise FileNotFoundError(f"MMDetection did not write {output}")
    validation = validate_predictions(Path(cfg.test_evaluator.ann_file), output)
    _write_json(run_dir / f"evaluation/{split}_prediction_validation.json", validation)
    if not validation["ok"]:
        raise ValueError(f"{split} predictions failed schema validation: {validation['errors'][:5]}")
    _manifest(run_dir, status=f"{split}_predicted", **{f"{split}_prediction": str(output)})
    return output


def parse_official_metrics(text: str, categories: list[dict]) -> dict:
    metrics = {"bbox_mAP_50_95": None, "bbox_AP50": None, "bbox_AP75": None,
               "bbox_AP_small": None, "bbox_AP_medium": None, "bbox_AP_large": None,
               "per_class": {}}
    names = {item["name"] for item in categories}
    for line in text.splitlines():
        match = re.search(r"Average Precision\s*\(AP\).*IoU=\s*([0-9.:]+)\s*\| area=\s*(all|small|medium|large)\s*\| maxDets=\s*100\s*\]\s*=\s*([\d.-]+)", line)
        if match:
            iou, area = match.group(1), match.group(2)
            if area == "all":
                key = {"0.50:0.95": "bbox_mAP_50_95", "0.50": "bbox_AP50",
                       "0.75": "bbox_AP75"}.get(iou)
            else:
                key = {"small": "bbox_AP_small", "medium": "bbox_AP_medium",
                       "large": "bbox_AP_large"}.get(area) if iou == "0.50:0.95" else None
            if key:
                metrics[key] = float(match.group(3))
        if ":" in line:
            name, value = (part.strip() for part in line.rsplit(":", 1))
            if name in names:
                try:
                    parsed = float(value)
                    metrics["per_class"][name] = parsed if parsed == parsed else None
                except ValueError:
                    pass
    return metrics


def evaluate(run_dir: Path, data_root: Path | None = None) -> dict:
    run_dir = run_dir.resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if data_root is None:
        metadata = Path(manifest["dataset"]["val"])
    else:
        metadata = data_root.resolve() / "val.json"
    val_data = load_coco(metadata)
    if val_data.get("info", {}).get("preprocessing") != manifest.get("dataset_preprocessing"):
        raise ValueError("validation dataset preprocessing differs from the prepared experiment")
    prediction = run_dir / "predictions/val.bbox.json"
    validation = validate_predictions(metadata, prediction)
    if not validation["ok"] or validation["detections"] == 0:
        raise ValueError(f"validation prediction is empty or invalid: {validation['errors'][:5]}")
    command = [sys.executable, str(COURSE_ROOT / "eval.py"), "--gt", str(metadata),
               "--pred", str(prediction), "--per-class"]
    _manifest(run_dir, status="evaluating", evaluate_command=shlex.join(command))
    metrics = evaluate_prediction_file(metadata, prediction, run_dir,
                                       manifest.get("dataset_preprocessing"), validation)
    _manifest(run_dir, status="validated", metrics="logs/metrics.json")
    return metrics


def evaluate_prediction_file(metadata: Path, prediction: Path, output_dir: Path,
                             dataset_preprocessing=None, prediction_validation: dict | None = None) -> dict:
    """Score an isolated validation prediction without changing its source run."""
    validation = prediction_validation or validate_predictions(metadata, prediction)
    if not validation["ok"] or validation["detections"] == 0:
        raise ValueError(f"validation prediction is empty or invalid: {validation['errors'][:5]}")
    command = [sys.executable, str(COURSE_ROOT / "eval.py"), "--gt", str(metadata),
               "--pred", str(prediction), "--per-class"]
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    output = output_dir / "evaluation/val_metrics.txt"
    output.write_text("$ " + shlex.join(command) + "\n" + result.stdout + result.stderr,
                      encoding="utf-8")
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)
    categories = load_coco(metadata)["categories"]
    metrics = parse_official_metrics(result.stdout, categories)
    if any(metrics[key] is None for key in ("bbox_mAP_50_95", "bbox_AP50", "bbox_AP75")) or len(metrics["per_class"]) != len(categories):
        raise ValueError(f"cannot parse all official metrics; inspect {output}")
    metrics["dataset_preprocessing"] = dataset_preprocessing
    _write_json(output_dir / "logs/metrics.json", metrics)
    with (output_dir / "evaluation/per_class_ap.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category_id", "name", "AP_50_95"))
        for item in categories:
            writer.writerow((item["id"], item["name"], metrics["per_class"][item["name"]]))
    return metrics


def run_baseline(config: Path, run_dir: Path | None, num_gpus: int, data_root: Path = DATA_ROOT) -> dict:
    _configure_cublas_workspace()
    _configure_checkpoint_loading()
    check_training_environment(config, num_gpus)
    data_root = data_root.resolve()
    if run_dir is None:
        run_dir = new_run_dir(pipeline_name(config))
    prepare(config, run_dir, num_gpus, data_root)
    try:
        train(run_dir, num_gpus)
        best_checkpoint = run_dir / "checkpoints/best.pth"
        infer(run_dir, "val", checkpoint=best_checkpoint)
        metrics = evaluate(run_dir, data_root)
        test_predictions = infer(run_dir, "test", checkpoint=best_checkpoint)
        submission = run_dir.resolve() / "submission.csv"
        export_submission(data_root / "test.json", test_predictions, submission)
        _manifest(run_dir.resolve(), status="completed", submission=str(submission))
        return {"run_dir": str(run_dir.resolve()), "metrics": metrics,
                "dataset_preprocessing": metrics["dataset_preprocessing"],
                "submission": str(submission)}
    except Exception:
        _manifest(run_dir.resolve(), status="failed")
        raise
