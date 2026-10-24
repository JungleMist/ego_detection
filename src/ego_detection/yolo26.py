"""Independent Ultralytics YOLO26 orchestration with course-format artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .data import dataset_fingerprint, load_coco
from .egoobjects_data import file_sha256, prepare_egoobjects_data
from .experiment import (DATA_ROOT, PROJECT_ROOT, _configure_cublas_workspace,
                         _manifest, _run_logged, _version, _write_json, environment_text, evaluate,
                         evaluate_prediction_file)
from .predictions import validate_predictions, xyxy_to_xywh
from .paths import relocate
from .runs import invocation, new_run_dir, pipeline_name, timestamp
from .submission import export_submission, validate_submission
from .yolo26_data import prepare_yolo_data


DEFAULT_YOLO_CONFIG = PROJECT_ROOT / "configs/baseline/yolo26s_20e.yaml"
ULTRALYTICS_VERSION = "8.4.165"
RUNNER_PREDICT_ARGUMENTS = {"model", "data", "device", "project", "name", "exist_ok", "mode",
                            "task", "source", "save_dir", "resume", "fraction", "classes",
                            "single_cls", "stream", "save", "save_txt", "save_conf",
                            "save_crop", "show"}


def pretrained_cache_dir() -> Path:
    directory = os.environ.get("EGO_YOLO_WEIGHTS_DIR")
    return (Path(directory).expanduser() if directory else
            PROJECT_ROOT / "outputs/cache/yolo26" / ULTRALYTICS_VERSION).resolve()


def cached_pretrained_checkpoint(model_name: str) -> Path:
    """Publish complete downloads atomically and share them across training runs."""
    import fcntl

    if not re.fullmatch(r"yolo26[nslmx]\.pt", model_name):
        raise ValueError("expected an official YOLO26 checkpoint name")
    directory = pretrained_cache_dir()
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / model_name
    with (directory / f"{model_name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if checkpoint.is_file() and checkpoint.stat().st_size > 0:
            return checkpoint
        from ultralytics.utils.downloads import attempt_download_asset

        with tempfile.TemporaryDirectory(prefix=f".{model_name}-", dir=directory) as temporary:
            downloaded = Path(attempt_download_asset(str(Path(temporary) / model_name)))
            if not downloaded.is_file() or downloaded.stat().st_size == 0:
                raise RuntimeError(f"pretrained checkpoint download failed: {model_name}")
            downloaded.replace(checkpoint)
    return checkpoint


def _load_config_document(path: Path, ancestors: frozenset[Path] = frozenset()) -> dict:
    import yaml

    path = path.resolve()
    if path in ancestors:
        raise ValueError(f"circular YOLO config base reference: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("YOLO config must be a mapping")
    base = config.pop("base", None)
    for key in ("model", "architecture"):
        value = config.get(key)
        if isinstance(value, str) and (key != "model" or not re.fullmatch(r"yolo26[nslmx]\.pt", value)):
            config[key] = str((path.parent / relocate(value, PROJECT_ROOT)).resolve())
    if base is None:
        return config
    if not isinstance(base, str) or not base:
        raise ValueError("YOLO config base must be a nonempty path")
    inherited = _load_config_document(path.parent / base, ancestors | {path})
    for key, value in config.items():
        if key in {"train", "predict"} and isinstance(value, dict) and isinstance(inherited.get(key), dict):
            inherited[key] = {**inherited[key], **value}
        else:
            inherited[key] = value
    return inherited


def load_config(path: Path) -> dict:
    import yaml

    config = _load_config_document(path)
    required = {"model", "per_gpu_batch_size", "train", "predict"}
    if not isinstance(config, dict) or not required <= set(config) or set(config) - required - {"architecture", "supervision"}:
        raise ValueError("YOLO config requires model, per_gpu_batch_size, train, and predict")
    supervision = config.get("supervision")
    if supervision is not None:
        if supervision not in {"standard", "federated"}:
            raise ValueError("supervision must be standard or federated")
        from .federated_yolo import validate_federated_train_options
        validate_federated_train_options(config["train"])
    model = config["model"]
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a YOLO26 .pt checkpoint")
    if not re.fullmatch(r"yolo26[nslmx]\.pt", model):
        checkpoint = Path(model)
        checkpoint = (Path(relocate(str(checkpoint), PROJECT_ROOT)) if checkpoint.is_absolute()
                      else path.resolve().parent / checkpoint)
        if checkpoint.suffix != ".pt" or not checkpoint.is_file():
            raise ValueError("model must be an official YOLO26 checkpoint name or an existing .pt file")
        config["model"] = str(checkpoint.resolve())
    if "architecture" in config:
        architecture = config["architecture"]
        if not isinstance(architecture, str) or not architecture:
            raise ValueError("architecture must be a YAML file")
        architecture_path = Path(architecture)
        architecture_path = (Path(relocate(str(architecture_path), PROJECT_ROOT)) if architecture_path.is_absolute() else
                             path.resolve().parent / architecture_path).resolve()
        if architecture_path.suffix not in {".yaml", ".yml"} or not architecture_path.is_file():
            raise ValueError("architecture must be an existing YAML file")
        graph = yaml.safe_load(architecture_path.read_text(encoding="utf-8"))
        head = graph.get("head") if isinstance(graph, dict) else None
        if not isinstance(head, list) or not head or head[-1][:3] != [[19, 22, 25, 28], 1, "Detect"]:
            raise ValueError("architecture must define the YOLO26 P2/4-P5/32 detection head")
        config["architecture"] = str(architecture_path)
    if type(config["per_gpu_batch_size"]) is not int or config["per_gpu_batch_size"] < 1:
        raise ValueError("per_gpu_batch_size must be a positive integer")
    for section in ("train", "predict"):
        values = config[section]
        if not isinstance(values, dict):
            raise ValueError(f"{section} must be a mapping")
        reserved = {"model", "data", "device", "project", "name", "exist_ok", "mode", "task",
                    "source", "save_dir", "resume", "fraction", "classes", "single_cls"}
        if section == "train":
            reserved.add("batch")
        else:
            reserved.update({"stream", "save", "save_txt", "save_conf", "save_crop", "show"})
        if set(values) & reserved:
            raise ValueError(f"{section} contains runner-owned arguments: {sorted(set(values) & reserved)}")
    epochs = config["train"].get("epochs")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("train.epochs must be a positive integer")
    if config["train"].get("val", True) is not True or config["train"].get("save", True) is not True:
        raise ValueError("validation and checkpoint saving are required for best.pt selection")
    batch = config["predict"].get("batch", 16)
    if type(batch) is not int or batch < 1:
        raise ValueError("predict.batch must be a positive integer")
    return config


def _checkpoint_detection_metadata(checkpoint: Path) -> dict:
    """Read a local checkpoint on CPU instead of assuming its detection scales."""
    from ultralytics import YOLO

    checkpoint = checkpoint.resolve()
    model = YOLO(str(checkpoint), task="detect")
    strides = model.model.stride.tolist()
    if strides not in ([8, 16, 32], [4, 8, 16, 32]):
        raise ValueError(f"unsupported YOLO26 checkpoint detection strides: {strides}")
    names = dict(enumerate(model.names)) if isinstance(model.names, list) else model.names
    return {"path": str(checkpoint), "sha256": file_sha256(checkpoint),
            "names": names, "detection_strides": [int(value) for value in strides],
            "architecture": model.model.yaml}


def check_yolo_environment(num_gpus: int) -> dict:
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    if _version("ultralytics") != ULTRALYTICS_VERSION:
        raise RuntimeError(f"YOLO26 requires ultralytics=={ULTRALYTICS_VERSION}; run root uv sync --locked")
    import torch
    import torchvision

    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if available < num_gpus:
        raise RuntimeError(f"YOLO26 training/inference requires {num_gpus} CUDA GPU(s); found {available}")
    return {"ultralytics": _version("ultralytics"), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
            "cuda_gpus_requested": num_gpus, "cuda_gpus_available": available,
            "cuda_device_names": [torch.cuda.get_device_name(i) for i in range(num_gpus)],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def prepare_yolo(config_path: Path, run_dir: Path, num_gpus: int, data_root: Path = DATA_ROOT,
                 *, dataset_format: str = "course") -> Path:
    config_path, run_dir, data_root = config_path.resolve(), run_dir.resolve(), data_root.resolve()
    config = load_config(config_path)
    if config.get("supervision") is not None and dataset_format != "egoobjects-course10":
        raise ValueError("supervision comparison requires egoobjects-course10 metadata")
    if dataset_format not in {"course", "egoobjects-course10"}:
        raise ValueError(f"unsupported dataset format: {dataset_format}")
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("num_gpus must be positive")
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    if run_dir == data_root or data_root in run_dir.parents:
        raise ValueError("run directory must be outside the source dataset")
    started = timestamp()
    run_dir.mkdir(parents=True)
    for folder in ("logs", "predictions", "evaluation", "checkpoints", "visualizations"):
        (run_dir / folder).mkdir()
    pipeline = pipeline_name(config_path)
    if dataset_format == "egoobjects-course10":
        pipeline = f"egoobjects_course10_{pipeline}"
    manifest = {"experiment_id": run_dir.name, "stage": "yolo26", "pipeline": pipeline,
                "model": config["model"], "run_dir": str(run_dir), "started_at": started,
                "status": "preparing", "history": [{"status": "preparing", "at": started}],
                "config_source": str(config_path), "config_snapshot": "config.yaml",
                "parameters": "parameters.json", "invocation": invocation(), "gpu_count": num_gpus,
                "dataset_format": dataset_format, "source_data_root": str(data_root),
                "dataset": {split: str(data_root / f"{split}.json") for split in ("train", "val", "test")}}
    _write_json(run_dir / "manifest.json", manifest)
    try:
        prepared = (prepare_egoobjects_data(data_root, run_dir) if dataset_format == "egoobjects-course10"
                    else prepare_yolo_data(data_root, run_dir))
        metadata_root = Path(prepared.get("data_root", data_root))
        import yaml

        architecture_snapshot = None
        if "architecture" in config:
            scale_match = re.search(r"yolo26([nslmx])\.pt$", config["model"])
            if scale_match is None:
                raise ValueError("P2 architecture requires an official YOLO26 scale checkpoint")
            architecture_snapshot = run_dir / f"yolo26{scale_match.group(1)}-p2.yaml"
            shutil.copyfile(config["architecture"], architecture_snapshot)
        # Store the detection scales per run so later analyses can distinguish P2/4
        # experiments from older three-head runs without consulting today's config.
        detection_strides = [4, 8, 16, 32] if architecture_snapshot else [8, 16, 32]
        if architecture_snapshot is None and not re.fullmatch(r"yolo26[nslmx]\.pt", config["model"]):
            initialization = _checkpoint_detection_metadata(Path(config["model"]))
            detection_strides = initialization["detection_strides"]
            _write_json(run_dir / "initialization_checkpoint.json", initialization)
        p2_enabled = 4 in detection_strides
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (run_dir / "command.txt").write_text(invocation() + "\n", encoding="utf-8")
        (run_dir / "environment.txt").write_text(environment_text() +
                                                 f"ultralytics: {_version('ultralytics')}\n", encoding="utf-8")
        frozen = subprocess.run(["uv", "pip", "freeze", "--cache-dir", str(run_dir / "uv-cache"),
                                 "--python", sys.executable],
                                text=True, capture_output=True, check=True)
        (run_dir / "environment-lock.txt").write_text(frozen.stdout, encoding="utf-8")
        fingerprints = dataset_fingerprint(metadata_root)
        if "source_fingerprints" in prepared:
            _write_json(run_dir / "source_dataset_fingerprint.json", prepared["source_fingerprints"])
            fingerprints.update({f"source/{key}": value
                                 for key, value in prepared["source_fingerprints"].items()})
        if architecture_snapshot is not None:
            fingerprints[architecture_snapshot.name] = hashlib.sha256(architecture_snapshot.read_bytes()).hexdigest()
        fingerprints["derived_data/dataset.yaml"] = hashlib.sha256(
            Path(prepared["dataset_yaml"]).read_bytes()).hexdigest()
        if prepared["dropped_train_annotation_ids"]:
            fingerprints["derived_data/train.json"] = hashlib.sha256(
                (run_dir / "derived_data/train.json").read_bytes()).hexdigest()
        _write_json(run_dir / "dataset_fingerprint.json", fingerprints)
        for key, filename in (("validation", "data_validation.json"),
                              ("label_preparation", "label_preparation.json"),
                              ("image_map", "image_map.json"),
                              ("category_mapping", "category_mapping.json")):
            _write_json(run_dir / filename, prepared[key])
        parameters = {**({"supervision": config["supervision"],
                           "validation_protocol": "Ultralytics AP with per-image known-class filtering"}
                          if config.get("supervision") is not None else {}),
                      "config_source": str(config_path), "data_root": str(metadata_root),
                      "source_data_root": str(data_root), "dataset_format": dataset_format,
                      "dataset_yaml": prepared["dataset_yaml"], "gpu_count": num_gpus,
                      "per_gpu_batch_size": config["per_gpu_batch_size"],
                      "global_batch_size": config["per_gpu_batch_size"] * num_gpus,
                      "seed": config["train"].get("seed", 0),
                      "dataset_preprocessing": prepared["validation"]["preprocessing"],
                      "checkpoint_selection": ("Ultralytics known-class-filtered validation fitness (best.pt)"
                                               if config.get("supervision") is not None else
                                               "Ultralytics validation fitness (best.pt), not course AP"),
                      "train": config["train"], "predict": config["predict"], "model": config["model"],
                      "architecture": str(architecture_snapshot) if architecture_snapshot else None,
                      "p2_enabled": p2_enabled, "detection_strides": detection_strides}
        _write_json(run_dir / "parameters.json", parameters)
        dataset = {split: str(metadata_root / f"{split}.json") for split in ("train", "val", "test")}
        if prepared["dropped_train_annotation_ids"]:
            dataset["train"] = str(run_dir / "derived_data/train.json")
        _manifest(run_dir, status="prepared", **{key: parameters[key] for key in
                  ("dataset_preprocessing", "seed", "per_gpu_batch_size", "global_batch_size",
                   "checkpoint_selection", "p2_enabled", "detection_strides")},
                  architecture=str(architecture_snapshot) if architecture_snapshot else None,
                  dataset_yaml=prepared["dataset_yaml"],
                  dataset=dataset, source_train=prepared.get("source_train", str(data_root / "train.json")),
                  dropped_train_annotation_ids=prepared["dropped_train_annotation_ids"])
        return run_dir
    except Exception as exc:
        _manifest(run_dir, status="failed", failed_stage="prepare", error=str(exc))
        raise


def _parameters(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("stage") != "yolo26":
        raise ValueError("run directory is not a YOLO26 experiment")
    return json.loads((run_dir / "parameters.json").read_text(encoding="utf-8"))


def _worker_command(run_dir: Path, stage: str, *extra: str) -> list[str]:
    return [sys.executable, "-m", "ego_detection.yolo26", stage, "--run-dir", str(run_dir), *extra]


def _best_checkpoint(run_dir: Path) -> Path:
    """Prefer the run-local weights when an old absolute symlink is broken."""
    for candidate in (run_dir / "ultralytics/weights/best.pt",
                      run_dir / "checkpoints/best.pt"):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"best.pt is missing from {run_dir}")


def load_inference_sweep(path: Path, baseline: dict) -> list[dict]:
    import yaml

    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"variants"} or not isinstance(document["variants"], list) or not document["variants"]:
        raise ValueError("sweep config requires a nonempty variants list")
    variants, names = [], set()
    for entry in document["variants"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "predict"}:
            raise ValueError("each variant requires name and predict")
        name, override = entry["name"], entry["predict"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise ValueError(f"invalid variant name: {name}")
        if name in names:
            raise ValueError(f"duplicate variant name: {name}")
        if not isinstance(override, dict) or not override:
            raise ValueError(f"variant {name} predict must be a nonempty mapping")
        forbidden = set(override) & RUNNER_PREDICT_ARGUMENTS
        if forbidden:
            raise ValueError(f"variant {name} contains runner-owned arguments: {sorted(forbidden)}")
        effective = {**baseline, **override}
        batch = effective.get("batch", 16)
        if type(batch) is not int or batch < 1:
            raise ValueError(f"variant {name} predict.batch must be a positive integer")
        if "imgsz" in effective and (type(effective["imgsz"]) is not int or effective["imgsz"] < 1):
            raise ValueError(f"variant {name} predict.imgsz must be a positive integer")
        names.add(name)
        variants.append({"name": name, "predict": effective})
    return variants


def _effective_predict(baseline: dict, overrides: dict) -> dict:
    forbidden = set(overrides) & RUNNER_PREDICT_ARGUMENTS
    if forbidden:
        raise ValueError(f"prediction overrides contain runner-owned arguments: {sorted(forbidden)}")
    effective = {**baseline, **overrides}
    for key in ("batch", "imgsz", "max_det"):
        if key in effective and (type(effective[key]) is not int or effective[key] < 1):
            raise ValueError(f"predict.{key} must be a positive integer")
    if "conf" in effective and (type(effective["conf"]) not in (int, float) or
                                not 0 <= effective["conf"] <= 1):
        raise ValueError("predict.conf must be between 0 and 1")
    try:
        json.dumps(effective, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction overrides must be JSON values") from exc
    return effective


def _external_image_map(data_root: Path, metadata: dict, split: str) -> dict:
    """Resolve every external split image, preserving metadata order and integer IDs."""
    images_root = (data_root / "images").resolve()
    images = metadata.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError(f"{split}: metadata must contain a nonempty images list")
    image_map, ids = {}, set()
    for item in images:
        if not isinstance(item, dict):
            raise ValueError(f"{split}: image entry must be an object")
        image_id, filename = item.get("id"), item.get("file_name")
        if type(image_id) is not int or image_id in ids:
            raise ValueError(f"{split}: duplicate or invalid image_id: {image_id}")
        if not isinstance(filename, str) or not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise ValueError(f"{split}: unsafe image file_name: {filename}")
        path = (images_root / filename).resolve()
        if images_root not in path.parents or not path.is_file() or str(path) in image_map:
            raise ValueError(f"invalid or missing {split} image: {path}")
        ids.add(image_id)
        image_map[str(path)] = {"image_id": image_id, "split": split}
    return image_map


def submit_yolo(run_dir: Path, data_root: Path = DATA_ROOT, out_dir: Path | None = None,
                predict_overrides: dict | None = None) -> dict:
    """Infer every competition test image with best.pt and export a validated CSV."""
    import yaml

    run_dir, data_root = run_dir.resolve(), data_root.resolve()
    out_dir = (out_dir or run_dir / "competition_submission").resolve()
    params = _parameters(run_dir)
    predict = _effective_predict(params["predict"], predict_overrides or {})
    if out_dir == run_dir or out_dir in run_dir.parents:
        raise ValueError("submission output must not contain the source run")
    if out_dir == data_root or data_root in out_dir.parents:
        raise ValueError("submission output must be outside the competition dataset")
    if out_dir.exists():
        raise FileExistsError(f"submission output already exists: {out_dir}")
    metadata_path = data_root / "test.json"
    metadata_sha = file_sha256(metadata_path)
    metadata = load_coco(metadata_path)
    image_map = _external_image_map(data_root, metadata, "test")
    names = yaml.safe_load((run_dir / "derived_data/dataset.yaml").read_text(encoding="utf-8"))["names"]
    mapping = json.loads((run_dir / "category_mapping.json").read_text(encoding="utf-8"))["to_dataset"]
    expected_categories = {mapping[str(index)]: name for index, name in enumerate(names)}
    categories = metadata.get("categories", [])
    observed_categories = {item["id"]: item["name"] for item in categories}
    if (len(expected_categories) != len(names) or len(categories) != len(observed_categories)
            or observed_categories != expected_categories):
        raise ValueError("competition category IDs/names differ from the trained run")
    checkpoint = _best_checkpoint(run_dir)
    if checkpoint.stat().st_size == 0:
        raise ValueError(f"best.pt is empty: {checkpoint}")
    checkpoint_sha = file_sha256(checkpoint)
    check_yolo_environment(1)
    # Reserve once, without exist_ok, so concurrent commands cannot share files.
    out_dir.mkdir(parents=True)
    for folder in ("logs", "predictions", "evaluation"):
        (out_dir / folder).mkdir()
    _write_json(out_dir / "predict.json", predict)
    command = _worker_command(run_dir, "predict", "--split", "test", "--checkpoint", str(checkpoint),
                              "--data-root", str(data_root), "--predict-json", str(out_dir / "predict.json"),
                              "--output-dir", str(out_dir))
    summary = {"status": "running", "started_at": timestamp(), "source_run": str(run_dir),
               "data_root": str(data_root), "test_metadata": str(metadata_path),
               "test_sha256": metadata_sha, "images": len(image_map),
               "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
               "predict": predict, "command": shlex.join(command)}
    _write_json(out_dir / "summary.json", summary)
    stage = "infer_test"
    try:
        started = time.monotonic()
        _run_logged(command, out_dir / "logs/infer_test.log", cwd=run_dir)
        summary["inference_seconds"] = time.monotonic() - started
        stage = "validate_inputs"
        if file_sha256(metadata_path) != metadata_sha:
            raise ValueError("competition test metadata changed during inference")
        if file_sha256(checkpoint) != checkpoint_sha:
            raise ValueError("best.pt changed during inference")
        prediction = out_dir / "predictions/test.bbox.json"
        stage = "validate_predictions"
        validation = validate_predictions(metadata_path, prediction)
        _write_json(out_dir / "evaluation/test_prediction_validation.json", validation)
        if not validation["ok"]:
            raise ValueError(f"invalid competition test predictions: {validation['errors'][:5]}")
        stage = "export_submission"
        submission = out_dir / "submission.csv"
        exported = export_submission(metadata_path, prediction, submission)
        _write_json(out_dir / "evaluation/submission_validation.json", exported)
        summary.update(status="completed", finished_at=timestamp(), prediction=str(prediction),
                       submission=str(submission), rows=exported["rows"], detections=exported["detections"])
        _write_json(out_dir / "summary.json", summary)
        return summary
    except Exception as exc:
        summary.update(status="failed", finished_at=timestamp(), failed_stage=stage, error=str(exc))
        _write_json(out_dir / "summary.json", summary)
        raise


def sweep_yolo(run_dir: Path, sweep_config: Path, data_root: Path, out_dir: Path) -> dict:
    """Evaluate named inference settings against one immutable trained YOLO run."""
    import yaml

    run_dir, data_root, out_dir = run_dir.resolve(), data_root.resolve(), out_dir.resolve()
    params = _parameters(run_dir)
    variants = load_inference_sweep(sweep_config, params["predict"])
    if out_dir.exists():
        raise FileExistsError(f"sweep output already exists: {out_dir}")
    if out_dir == run_dir or out_dir in run_dir.parents:
        raise ValueError("sweep output must not contain the source run")
    metadata = data_root / "val.json"
    expected = json.loads((run_dir / "dataset_fingerprint.json").read_text(encoding="utf-8"))["val.json"]
    observed = hashlib.sha256(metadata.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError("validation metadata fingerprint differs from the trained run")
    val_data = load_coco(metadata)
    if val_data.get("info", {}).get("preprocessing") != params.get("dataset_preprocessing"):
        raise ValueError("validation dataset preprocessing differs from the trained run")
    names = yaml.safe_load((run_dir / "derived_data/dataset.yaml").read_text(encoding="utf-8"))["names"]
    mapping = json.loads((run_dir / "category_mapping.json").read_text(encoding="utf-8"))["to_dataset"]
    by_id = {item["id"]: item["name"] for item in val_data["categories"]}
    if [by_id[mapping[str(index)]] for index in range(len(names))] != names:
        raise ValueError("validation category names/order differ from the trained run")
    checkpoint = _best_checkpoint(run_dir)
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    check_yolo_environment(1)
    out_dir.mkdir(parents=True)
    summary = {"source_run": str(run_dir), "checkpoint": str(checkpoint),
               "checkpoint_sha256": checkpoint_sha, "val_sha256": observed,
               "sweep_config": str(sweep_config.resolve()), "variants": [], "status": "running"}
    _write_json(out_dir / "summary.json", summary)
    try:
        for variant in variants:
            variant_dir = out_dir / variant["name"]
            for folder in ("logs", "predictions", "evaluation"):
                (variant_dir / folder).mkdir(parents=True, exist_ok=True)
            _write_json(variant_dir / "predict.json", variant["predict"])
            command = _worker_command(run_dir, "predict", "--split", "val", "--checkpoint",
                                      str(checkpoint), "--data-root", str(data_root),
                                      "--predict-json", str(variant_dir / "predict.json"),
                                      "--output-dir", str(variant_dir))
            started = time.monotonic()
            _run_logged(command, variant_dir / "logs/infer_val.log", cwd=run_dir)
            inference_seconds = time.monotonic() - started
            prediction = variant_dir / "predictions/val.bbox.json"
            validation = validate_predictions(metadata, prediction)
            _write_json(variant_dir / "evaluation/val_prediction_validation.json", validation)
            if not validation["ok"]:
                raise ValueError(f"invalid {variant['name']} predictions: {validation['errors'][:5]}")
            metrics = evaluate_prediction_file(metadata, prediction, variant_dir,
                                               params.get("dataset_preprocessing"), validation)
            size_keys = ("bbox_AP_small", "bbox_AP_medium", "bbox_AP_large")
            if any(metrics[key] is None for key in size_keys):
                raise ValueError(f"course evaluator omitted size AP for {variant['name']}")
            record = {"name": variant["name"], "predict": variant["predict"],
                      "inference_seconds": inference_seconds, "metrics": metrics,
                      "prediction": str(prediction)}
            summary["variants"].append(record)
            _write_json(out_dir / "summary.json", summary)
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("name", "imgsz", "mAP", "AP50", "AP75", "AP_S", "AP_M", "AP_L",
                             "inference_seconds"))
            for row in summary["variants"]:
                metric = row["metrics"]
                writer.writerow((row["name"], row["predict"].get("imgsz"),
                                 metric["bbox_mAP_50_95"], metric["bbox_AP50"], metric["bbox_AP75"],
                                 metric["bbox_AP_small"], metric["bbox_AP_medium"],
                                 metric["bbox_AP_large"], row["inference_seconds"]))
        summary["status"] = "completed"
        _write_json(out_dir / "summary.json", summary)
        return summary
    except Exception as exc:
        summary["status"], summary["error"] = "failed", str(exc)
        _write_json(out_dir / "summary.json", summary)
        raise


def train_yolo(run_dir: Path, num_gpus: int) -> Path:
    run_dir = run_dir.resolve()
    params = _parameters(run_dir)
    if num_gpus != params["gpu_count"]:
        raise ValueError("GPU count differs from prepared run")
    if (run_dir / "ultralytics/results.csv").exists() or any((run_dir / "ultralytics/weights").glob("*.pt")):
        raise FileExistsError("training outputs already exist; prepare a fresh run (automatic resume is unsupported)")
    check_yolo_environment(num_gpus)
    _configure_cublas_workspace()
    command = _worker_command(run_dir, "train")
    _manifest(run_dir, status="training", train_command=shlex.join(command),
              cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    try:
        _run_logged(command, run_dir / "logs/train.log", cwd=run_dir)
        for name in ("best", "last"):
            source = run_dir / "ultralytics/weights" / f"{name}.pt"
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"Ultralytics did not write {source}")
            target = run_dir / "checkpoints" / f"{name}.pt"
            if target.is_symlink() or target.is_file():
                target.unlink()
            target.symlink_to(Path("../ultralytics/weights") / f"{name}.pt")
        best = run_dir / "checkpoints/best.pt"
        log = re.sub(r"\x1b\[[0-9;]*m", "", (run_dir / "logs/train.log").read_text(encoding="utf-8"))
        optimizers = [line.strip() for line in log.splitlines() if "optimizer:" in line]
        _write_json(run_dir / "training_summary.json", {
            "checkpoint_selection": params["checkpoint_selection"], "optimizer_log": optimizers,
            "best_checkpoint": str(best), "last_checkpoint": str(run_dir / "checkpoints/last.pt"),
            "checkpoint_sha256": {name: file_sha256(run_dir / "ultralytics/weights" / f"{name}.pt")
                                  for name in ("best", "last")},
            "native_metrics": str(run_dir / "ultralytics/results.csv"),
            "resolved_args": str(run_dir / "ultralytics/args.yaml")})
        _manifest(run_dir, status="trained", best_checkpoint=str(best),
                  final_checkpoint=str(run_dir / "checkpoints/last.pt"),
                  training_summary="training_summary.json")
        return best
    except Exception as exc:
        _manifest(run_dir, status="train_failed", failed_stage="train", error=str(exc))
        raise


def result_predictions(result, image_id: int, to_dataset: dict[int, int]) -> list[dict]:
    """Convert native original-image xyxy boxes without passing IDs through tensors."""
    output = []
    seen = set()
    for box, cls, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(),
                               result.boxes.conf.cpu().tolist()):
        if not math.isfinite(cls) or not float(cls).is_integer() or int(cls) not in to_dataset:
            raise ValueError(f"unknown predicted class: {cls}")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"invalid prediction score: {score}")
        if len(box) != 4 or any(not math.isfinite(value) for value in box):
            raise ValueError("invalid predicted box")
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        bbox = xyxy_to_xywh(box)
        key = (to_dataset[int(cls)], *bbox, score)
        if key in seen:
            continue
        seen.add(key)
        output.append({"image_id": image_id, "category_id": to_dataset[int(cls)],
                       "bbox": bbox, "score": score})
    return output


def infer_yolo(run_dir: Path, split: str, checkpoint: Path | None = None,
               predict_overrides: dict | None = None, *, out_dir: Path | None = None) -> Path:
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if split == "train" and out_dir is None:
        raise ValueError("training-set diagnostics require an independent --out-dir")
    run_dir = run_dir.resolve()
    params = _parameters(run_dir)
    effective_predict = _effective_predict(params["predict"], predict_overrides or {})
    if out_dir is not None:
        return _infer_yolo_isolated(run_dir, params, split, checkpoint, effective_predict, out_dir)
    check_yolo_environment(1)
    checkpoint = checkpoint.resolve() if checkpoint else run_dir / "checkpoints/best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    command = _worker_command(run_dir, "predict", "--split", split, "--checkpoint", str(checkpoint))
    if predict_overrides:
        content = json.dumps(effective_predict, sort_keys=True, allow_nan=False)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        predict_path = run_dir / "evaluation" / f"predict_{digest}.json"
        if predict_path.exists():
            if json.loads(predict_path.read_text(encoding="utf-8")) != effective_predict:
                raise ValueError(f"saved prediction settings differ: {predict_path}")
        else:
            _write_json(predict_path, effective_predict)
        command.extend(("--predict-json", str(predict_path)))
    _manifest(run_dir, status=f"inferring_{split}", **{f"infer_{split}_command": shlex.join(command),
                                                     f"infer_{split}_checkpoint": str(checkpoint),
                                                     f"infer_{split}_predict": effective_predict})
    try:
        _run_logged(command, run_dir / f"logs/infer_{split}.log", cwd=run_dir)
        output = run_dir / f"predictions/{split}.bbox.json"
        validation = validate_predictions(Path(params["data_root"]) / f"{split}.json", output)
        _write_json(run_dir / f"evaluation/{split}_prediction_validation.json", validation)
        if not validation["ok"]:
            raise ValueError(f"invalid {split} predictions: {validation['errors'][:5]}")
        _manifest(run_dir, status=f"{split}_predicted", **{f"{split}_prediction": str(output)})
        return output
    except Exception as exc:
        _manifest(run_dir, status="failed", failed_stage=f"infer_{split}", error=str(exc))
        raise


def _infer_yolo_isolated(run_dir: Path, params: dict, split: str, checkpoint: Path | None,
                         predict: dict, out_dir: Path) -> Path:
    """Publish diagnostics without changing the historical run or source dataset."""
    data_root = Path(params["data_root"]).resolve()
    out_dir = out_dir.resolve()
    for source in (run_dir, data_root):
        if out_dir == source or out_dir in source.parents or source in out_dir.parents:
            raise ValueError("independent inference output must be outside the source run and dataset")
    if out_dir.exists():
        raise FileExistsError(f"inference output already exists: {out_dir}")
    checkpoint = checkpoint.resolve() if checkpoint else _best_checkpoint(run_dir)
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(checkpoint)
    metadata = data_root / f"{split}.json"
    fingerprint = file_sha256(metadata)
    expected = json.loads((run_dir / "dataset_fingerprint.json").read_text())[f"{split}.json"]
    if fingerprint != expected:
        raise ValueError("source metadata fingerprint differs from the saved run")
    images = _external_image_map(data_root, load_coco(metadata), split)
    checkpoint_sha = file_sha256(checkpoint)
    source_files = {str(run_dir / name): file_sha256(run_dir / name)
                    for name in ("manifest.json", "parameters.json")}
    check_yolo_environment(1)
    detection = _checkpoint_detection_metadata(checkpoint)
    mapping = json.loads((run_dir / "category_mapping.json").read_text())["to_dataset"]
    names = {item["id"]: item["name"] for item in load_coco(metadata)["categories"]}
    expected_names = {int(index): names[category] for index, category in mapping.items()}
    if detection["names"] != expected_names or detection["detection_strides"] != params["detection_strides"]:
        raise ValueError("checkpoint classes or detection strides differ from the saved run")
    out_dir.mkdir(parents=True)
    for folder in ("logs", "predictions", "evaluation"):
        (out_dir / folder).mkdir()
    _write_json(out_dir / "predict.json", predict)
    command = _worker_command(run_dir, "predict", "--split", split, "--checkpoint", str(checkpoint),
                              "--data-root", str(data_root), "--predict-json", str(out_dir / "predict.json"),
                              "--output-dir", str(out_dir))
    record = {"stage": "yolo26_inference", "status": "running", "split": split,
              "started_at": timestamp(), "source_run": str(run_dir), "data_root": str(data_root),
              "metadata_sha256": fingerprint, "checkpoint": str(checkpoint),
              "checkpoint_sha256": checkpoint_sha, "source_files": source_files,
              "images": len(images), "predict": predict, "command": shlex.join(command),
              "detection_strides": detection["detection_strides"], "names": detection["names"],
              "training_set_diagnostic": split == "train"}
    _write_json(out_dir / "manifest.json", record)
    try:
        started = time.monotonic()
        _run_logged(command, out_dir / f"logs/infer_{split}.log", cwd=run_dir)
        if file_sha256(metadata) != fingerprint or file_sha256(checkpoint) != checkpoint_sha:
            raise ValueError("metadata or checkpoint changed during inference")
        if any(file_sha256(Path(path)) != sha for path, sha in source_files.items()):
            raise ValueError("historical run changed during inference")
        output = out_dir / f"predictions/{split}.bbox.json"
        validation = validate_predictions(metadata, output)
        _write_json(out_dir / f"evaluation/{split}_prediction_validation.json", validation)
        if not validation["ok"]:
            raise ValueError(f"invalid {split} predictions: {validation['errors'][:5]}")
        _manifest(out_dir, status="completed", inference_seconds=time.monotonic() - started,
                  prediction=str(output), finished_at=timestamp())
        return output
    except Exception as exc:
        _manifest(out_dir, status="failed", error=str(exc))
        raise


def run_yolo(config: Path, run_dir: Path | None, num_gpus: int, data_root: Path = DATA_ROOT) -> dict:
    _configure_cublas_workspace()
    check_yolo_environment(num_gpus)
    run_dir = (run_dir or new_run_dir(pipeline_name(config))).resolve()
    prepare_yolo(config, run_dir, num_gpus, data_root)
    stage = "train"
    try:
        train_yolo(run_dir, num_gpus)
        stage = "infer_val"
        infer_yolo(run_dir, "val")
        stage = "evaluate"
        metrics = evaluate(run_dir)
        stage = "infer_test"
        prediction = infer_yolo(run_dir, "test")
        stage = "export_submission"
        submission = run_dir / "submission.csv"
        export_submission(data_root.resolve() / "test.json", prediction, submission)
        validation = validate_submission(data_root.resolve() / "test.json", submission)
        _write_json(run_dir / "evaluation/submission_validation.json", validation)
        if not validation["ok"]:
            raise ValueError(f"invalid submission: {validation['errors'][:5]}")
        _manifest(run_dir, status="completed", submission=str(submission))
        return {"run_dir": str(run_dir), "metrics": metrics,
                "dataset_preprocessing": metrics["dataset_preprocessing"], "submission": str(submission)}
    except Exception as exc:
        _manifest(run_dir, status="failed", failed_stage=stage, error=str(exc))
        raise


def run_egoobjects_yolo(config: Path, run_dir: Path | None, num_gpus: int, data_root: Path) -> dict:
    """Prepare raw EgoObjects and train only; keep official test data held out."""
    _configure_cublas_workspace()
    check_yolo_environment(num_gpus)
    run_dir = (run_dir or new_run_dir(f"egoobjects_course10_{pipeline_name(config)}")).resolve()
    prepare_yolo(config, run_dir, num_gpus, data_root, dataset_format="egoobjects-course10")
    try:
        best = train_yolo(run_dir, num_gpus)
        _manifest(run_dir, status="completed", best_checkpoint=str(best),
                  final_checkpoint=str(run_dir / "checkpoints/last.pt"))
        return {"run_dir": str(run_dir), "best_checkpoint": str(best),
                "last_checkpoint": str(run_dir / "checkpoints/last.pt"),
                "training_summary": str(run_dir / "training_summary.json")}
    except Exception as exc:
        _manifest(run_dir, status="failed", failed_stage="train", error=str(exc))
        raise


def verify_yolo_checkpoints(run_dir: Path, params: dict) -> None:
    """Check loadability, class order and detection strides on the training host."""
    import yaml
    from ultralytics import YOLO

    names = yaml.safe_load(Path(params["dataset_yaml"]).read_text(encoding="utf-8"))["names"]
    report = {}
    for name in ("best", "last"):
        checkpoint = run_dir / "ultralytics/weights" / f"{name}.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"nonempty checkpoint required: {checkpoint}")
        model = YOLO(str(checkpoint), task="detect")
        actual_names = dict(enumerate(model.names)) if isinstance(model.names, list) else model.names
        strides = model.model.stride.tolist()
        if actual_names != dict(enumerate(names)) or strides != params["detection_strides"]:
            raise ValueError(f"checkpoint classes or detection strides differ: {checkpoint}")
        report[name] = {"path": str(checkpoint), "sha256": file_sha256(checkpoint),
                        "names": actual_names, "detection_strides": strides, "loadable": True}
        del model
    _write_json(run_dir / "checkpoint_validation.json", report)


def _train_worker(run_dir: Path, params: dict) -> None:
    from ultralytics import YOLO

    model_source = params["model"]
    if re.fullmatch(r"yolo26[nslmx]\.pt", model_source):
        model_source = cached_pretrained_checkpoint(model_source)
    checkpoint = Path(model_source).resolve()
    checkpoint_sha = file_sha256(checkpoint)
    initialization_path = run_dir / "initialization_checkpoint.json"
    if initialization_path.is_file():
        initialization = json.loads(initialization_path.read_text(encoding="utf-8"))
        if (initialization["path"] != str(checkpoint)
                or initialization["sha256"] != checkpoint_sha):
            raise ValueError("initialization checkpoint changed after preparation")
    _write_json(run_dir / "pretrained_checkpoint.json", {
        "path": str(checkpoint), "sha256": checkpoint_sha})
    architecture = params.get("architecture")
    model = YOLO(architecture or str(checkpoint), task="detect")
    devices = list(range(params["gpu_count"]))
    trainer_options = {}
    if params.get("supervision") is not None:
        from .federated_yolo import FederatedControlTrainer, FederatedMaskedTrainer
        trainer_options["trainer"] = (FederatedMaskedTrainer if params["supervision"] == "federated"
                                      else FederatedControlTrainer)
    model.train(**trainer_options, **params["train"], **({"pretrained": str(checkpoint)} if architecture else {}),
                data=params["dataset_yaml"], batch=params["global_batch_size"],
                device=devices if len(devices) > 1 else devices[0],
                project=str(run_dir), name="ultralytics", exist_ok=True)
    if params.get("dataset_format") == "egoobjects-course10":
        verify_yolo_checkpoints(run_dir, params)


def _predict_worker(run_dir: Path, params: dict, split: str, checkpoint: Path,
                    output_dir: Path | None = None, predict: dict | None = None,
                    data_root: Path | None = None) -> None:
    import yaml
    from ultralytics import YOLO

    metadata_path = (Path(params["data_root"]) if data_root is None else data_root) / f"{split}.json"
    checkpoint_sha = file_sha256(checkpoint)
    metadata_sha = file_sha256(metadata_path)
    mapping = json.loads((run_dir / "category_mapping.json").read_text(encoding="utf-8"))
    to_dataset = {int(key): value for key, value in mapping["to_dataset"].items()}
    if data_root is None:
        image_map = json.loads((run_dir / "image_map.json").read_text(encoding="utf-8"))
        paths = [key for key, value in image_map.items() if value["split"] == split]
    else:
        metadata = load_coco(data_root / f"{split}.json")
        image_map = _external_image_map(data_root, metadata, split)
        paths = list(image_map)
    model = YOLO(str(checkpoint), task="detect")
    names = yaml.safe_load((run_dir / "derived_data/dataset.yaml").read_text(encoding="utf-8"))["names"]
    checkpoint_names = model.names
    if isinstance(checkpoint_names, list):
        checkpoint_names = dict(enumerate(checkpoint_names))
    if checkpoint_names != dict(enumerate(names)):
        raise ValueError("checkpoint class names/order differ from the prepared dataset")
    predict = params["predict"] if predict is None else predict
    output_dir = run_dir if output_dir is None else output_dir
    batch = predict.get("batch", 16)
    output, seen = [], set()
    raw_detections = 0
    # Bounded chunks avoid loading all 2,000 images into memory at once.
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        for result in model.predict(source=chunk, device=0, stream=True, save=False, **predict):
            path = str(Path(result.path).absolute())
            if path not in image_map or path not in chunk or path in seen:
                raise ValueError(f"unexpected or duplicate prediction image path: {path}")
            seen.add(path)
            raw_detections += len(result.boxes)
            output.extend(result_predictions(result, image_map[path]["image_id"], to_dataset))
    if seen != set(paths):
        raise ValueError("Ultralytics did not return a result for every split image")
    if file_sha256(checkpoint) != checkpoint_sha or file_sha256(metadata_path) != metadata_sha:
        raise ValueError("metadata or checkpoint changed during inference")
    prediction_path = output_dir / f"predictions/{split}.bbox.json"
    prediction_path.write_text(
        json.dumps(output, allow_nan=False) + "\n", encoding="utf-8")
    _write_json(output_dir / f"evaluation/{split}_inference_summary.json", {
        "images": len(seen), "raw_detections": raw_detections, "detections": len(output),
        "dropped_degenerate_or_exact_duplicate_boxes": raw_detections - len(output),
        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
        "metadata_sha256": metadata_sha, "prediction_sha256": file_sha256(prediction_path),
        "predict": predict})


def worker_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "predict"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--predict-json", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    params = _parameters(run_dir)
    worker_dir = args.output_dir.resolve() if args.output_dir else run_dir
    settings_dir = worker_dir / "ultralytics_settings"
    settings_dir.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(settings_dir)
    matplotlib_dir = worker_dir / "matplotlib_cache"
    matplotlib_dir.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_dir)
    _configure_cublas_workspace()
    from ultralytics import settings

    settings.update({"datasets_dir": str(worker_dir if args.output_dir else
                                        run_dir / "derived_data"),
                     "weights_dir": str(pretrained_cache_dir()),
                     "runs_dir": str(worker_dir), "sync": False,
                     **{name: False for name in ("clearml", "comet", "dvc", "mlflow",
                                                "raytune", "tensorboard", "wandb")}})
    if args.stage == "train":
        _train_worker(run_dir, params)
    else:
        if args.split is None or args.checkpoint is None:
            parser.error("predict requires --split and --checkpoint")
        predict = json.loads(args.predict_json.read_text(encoding="utf-8")) if args.predict_json else None
        _predict_worker(run_dir, params, args.split, args.checkpoint, args.output_dir, predict,
                        args.data_root)


if __name__ == "__main__":
    worker_main()
