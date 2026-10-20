"""Command line entry point for the Stage 1 baseline."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .data import validate_dataset
from .device_smoke import run_device_smoke
from .experiment import (DATA_ROOT, DEFAULT_CONFIG, check_training_environment,
                         environment_text, evaluate, infer, prepare, run_baseline, train)
from .image_preprocessing import preprocess_images
from .predictions import validate_predictions
from .preview import write_preview
from .runs import new_run_dir, pipeline_name, timestamp, write_record
from .submission import export_submission, validate_submission


def _artifact_path(out: Path | None, pipeline: str, filename: str) -> tuple[Path, Path | None]:
    """Return artifact path and the new run directory, when one was created."""
    if out is None:
        run_dir = new_run_dir(pipeline)
        run_dir.mkdir(parents=True)
        return run_dir / filename, run_dir
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    return out, None


def _record_artifact(path: Path, run_dir: Path | None, *, pipeline: str,
                     parameters: dict, status: str, started_at: dict[str, str],
                     error: str | None = None) -> None:
    parent = run_dir or path.parent
    record_path = None if run_dir is not None else path.with_name(f"{path.stem}.run_record.json")
    write_record(parent, pipeline=pipeline, parameters=parameters,
                 outputs={"artifact": str(path)}, status=status,
                 started_at=started_at, error=error, record_path=record_path)


def _predict_overrides(arguments: list[str]) -> dict:
    """Parse typed --predict.KEY=VALUE arguments for infer-yolo26."""
    import yaml

    overrides = {}
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        option, separator, value = argument.partition("=")
        match = re.fullmatch(r"--predict\.([a-z][a-z0-9_]*)", option)
        if match is None:
            raise ValueError(f"unrecognized argument: {argument}")
        key = match.group(1)
        if key in overrides:
            raise ValueError(f"duplicate prediction override: {key}")
        if not separator:
            index += 1
            if index == len(arguments) or arguments[index].startswith("--"):
                raise ValueError(f"missing value for {option}")
            value = arguments[index]
        if not value:
            raise ValueError(f"missing value for {option}")
        try:
            overrides[key] = yaml.safe_load(value)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid value for {option}: {value}") from exc
        index += 1
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(prog="ego-detection")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("check-data", help="validate all COCO splits and the YOLO category order")
    data.add_argument("--data-root", type=Path, default=DATA_ROOT)
    data.add_argument("--out", type=Path)

    preview = sub.add_parser("preview", help="write an HTML gallery of training boxes")
    preview.add_argument("--data-root", type=Path, default=DATA_ROOT)
    preview.add_argument("--out", type=Path)
    preview.add_argument("--count", type=int, default=24)
    preview.add_argument("--seed", type=int, default=3407)

    image_preprocessing = sub.add_parser("preprocess-images", help="create an enhanced COCO dataset")
    image_preprocessing.add_argument("--data-root", type=Path, default=DATA_ROOT)
    image_preprocessing.add_argument("--out-root", type=Path, required=True)
    image_preprocessing.add_argument("--brightness", type=float, default=1.0)
    image_preprocessing.add_argument("--contrast", type=float, default=1.0)
    image_preprocessing.add_argument("--saturation", type=float, default=1.0)

    smoke = sub.add_parser("device-smoke", help="exercise COCO loading and short training on CPU/MPS/CUDA")
    smoke.add_argument("--data-root", type=Path, default=DATA_ROOT)
    smoke.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    smoke.add_argument("--steps", type=int, default=3)
    smoke.add_argument("--seed", type=int, default=3407)
    smoke.add_argument("--out", type=Path)

    for name in ("prepare", "run-baseline"):
        command = sub.add_parser(name)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--run-dir", type=Path)
        command.add_argument("--gpus", type=int, default=1)
        command.add_argument("--data-root", type=Path, default=DATA_ROOT)
    egoobjects = sub.add_parser("run-egoobjects-yolo26", help="train course10 on original EgoObjects splits")
    egoobjects.add_argument("--data-root", type=Path, required=True)
    egoobjects.add_argument("--config", type=Path,
                           default=DATA_ROOT.parents[1] / "configs/experiments/yolo26/yolo26x_80e_960p_p2_musgd.yaml")
    egoobjects.add_argument("--run-dir", type=Path)
    egoobjects.add_argument("--gpus", type=int, default=1)

    # Keep YOLO dependencies lazy so baseline and data commands remain independent.
    for name in ("prepare-yolo26", "run-yolo26"):
        command = sub.add_parser(name, help="prepare or run the independent YOLO26 pipeline")
        command.add_argument("--config", type=Path,
                             default=DATA_ROOT.parents[1] / "configs/baseline/yolo26s_20e.yaml")
        command.add_argument("--run-dir", type=Path)
        command.add_argument("--gpus", type=int, default=1)
        command.add_argument("--data-root", type=Path, default=DATA_ROOT)
        if name == "prepare-yolo26":
            command.add_argument("--dataset-format", choices=("course", "egoobjects-course10"),
                                 default="course")
    yolo_preflight = sub.add_parser("check-yolo26-env", help="verify Ultralytics and CUDA without MMCV")
    yolo_preflight.add_argument("--gpus", type=int, default=1)
    yolo_training = sub.add_parser("train-yolo26")
    yolo_training.add_argument("--run-dir", type=Path, required=True)
    yolo_training.add_argument("--gpus", type=int, default=1)
    yolo_inference = sub.add_parser(
        "infer-yolo26", epilog="Override saved prediction settings with --predict.KEY=VALUE "
        "(for example, --predict.imgsz=1280).")
    yolo_inference.add_argument("--run-dir", type=Path, required=True)
    yolo_inference.add_argument("--split", choices=("train", "val", "test"), required=True)
    yolo_inference.add_argument("--checkpoint", type=Path)
    yolo_inference.add_argument("--out-dir", type=Path,
                                help="independent inference output; required for training-set diagnostics")
    yolo_submission = sub.add_parser(
        "submit-yolo26", help="infer competition test images with best.pt and export submission.csv",
        epilog="Override saved prediction settings with --predict.KEY=VALUE.")
    yolo_submission.add_argument("--run-dir", type=Path, required=True)
    yolo_submission.add_argument("--data-root", type=Path, default=DATA_ROOT)
    yolo_submission.add_argument("--out-dir", type=Path)
    yolo_sweep = sub.add_parser("sweep-yolo26", help="score multiple validation inference settings")
    yolo_sweep.add_argument("--run-dir", type=Path, required=True)
    yolo_sweep.add_argument("--sweep-config", type=Path, required=True)
    yolo_sweep.add_argument("--data-root", type=Path, default=DATA_ROOT)
    yolo_sweep.add_argument("--out-dir", type=Path, required=True)

    preflight = sub.add_parser("check-training-env", help="verify CUDA, MMDetection, and model ops")
    preflight.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    preflight.add_argument("--gpus", type=int, default=1)

    training = sub.add_parser("train")
    training.add_argument("--run-dir", type=Path, required=True)
    training.add_argument("--gpus", type=int, default=1)

    inference = sub.add_parser("infer")
    inference.add_argument("--run-dir", type=Path, required=True)
    inference.add_argument("--split", choices=("val", "test"), required=True)
    inference.add_argument("--checkpoint", type=Path)

    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--run-dir", type=Path, required=True)
    evaluation.add_argument("--data-root", type=Path)

    predictions = sub.add_parser("validate-predictions")
    predictions.add_argument("--metadata", type=Path, required=True)
    predictions.add_argument("--pred", type=Path, required=True)

    submission = sub.add_parser("export-submission", help="convert test COCO detections to Kaggle CSV")
    submission.add_argument("--metadata", type=Path, default=DATA_ROOT / "test.json")
    submission.add_argument("--pred", type=Path, required=True)
    submission.add_argument("--out", type=Path)

    submission_check = sub.add_parser("validate-submission", help="check CSV rows and detection schema")
    submission_check.add_argument("--metadata", type=Path, default=DATA_ROOT / "test.json")
    submission_check.add_argument("--csv", type=Path, required=True)

    sub.add_parser("environment")
    args, extra = parser.parse_known_args()
    if extra and args.command not in {"infer-yolo26", "submit-yolo26"}:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        predict_overrides = _predict_overrides(extra) if extra else {}
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "check-data":
        started_at = timestamp()
        out, run_dir = _artifact_path(args.out, "check_data", "data_validation.json")
        parameters = {"data_root": str(args.data_root.resolve())}
        try:
            result = validate_dataset(args.data_root)
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as exc:
            _record_artifact(out, run_dir, pipeline="check_data", parameters=parameters,
                             status="failed", started_at=started_at, error=str(exc))
            raise
        _record_artifact(out, run_dir, pipeline="check_data", parameters=parameters,
                         status="valid" if result["ok"] else "invalid", started_at=started_at)
        print(f"Validation report: {out}")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "preview":
        if args.count < 1:
            parser.error("--count must be positive")
        started_at = timestamp()
        out, run_dir = _artifact_path(args.out, "preview", "dataset_preview.html")
        parameters = {"data_root": str(args.data_root.resolve()), "count": args.count, "seed": args.seed}
        try:
            count = write_preview(args.data_root, out, args.count, args.seed)
        except Exception as exc:
            _record_artifact(out, run_dir, pipeline="preview", parameters=parameters,
                             status="failed", started_at=started_at, error=str(exc))
            raise
        _record_artifact(out, run_dir, pipeline="preview", parameters=parameters,
                         status="completed", started_at=started_at)
        print(f"Wrote {count} samples to {out}")
    elif args.command == "preprocess-images":
        result = preprocess_images(args.data_root, args.out_root, brightness=args.brightness,
                                   contrast=args.contrast, saturation=args.saturation)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "device-smoke":
        started_at = timestamp()
        out, run_dir = _artifact_path(args.out, "device_smoke", "device_smoke.json")
        parameters = {"data_root": str(args.data_root.resolve()), "device": args.device,
                      "steps": args.steps, "seed": args.seed}
        try:
            result = run_device_smoke(args.data_root, args.device, args.steps, args.seed)
            out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            _record_artifact(out, run_dir, pipeline="device_smoke", parameters=parameters,
                             status="failed", started_at=started_at, error=str(exc))
            raise
        _record_artifact(out, run_dir, pipeline="device_smoke", parameters=parameters,
                         status="completed", started_at=started_at)
        print(f"Device report: {out}")
        print(json.dumps(result, indent=2))
    elif args.command in {"prepare-yolo26", "run-yolo26", "train-yolo26", "infer-yolo26",
                          "sweep-yolo26", "check-yolo26-env", "run-egoobjects-yolo26", "submit-yolo26"}:
        from .yolo26 import (check_yolo_environment, infer_yolo, prepare_yolo, run_yolo,
                             run_egoobjects_yolo, submit_yolo, sweep_yolo, train_yolo)

        if args.command == "prepare-yolo26":
            pipeline = pipeline_name(args.config)
            if args.dataset_format == "egoobjects-course10":
                pipeline = f"egoobjects_course10_{pipeline}"
            run_dir = args.run_dir or new_run_dir(pipeline)
            print(prepare_yolo(args.config, run_dir, args.gpus, args.data_root,
                               dataset_format=args.dataset_format))
        elif args.command == "run-egoobjects-yolo26":
            print(json.dumps(run_egoobjects_yolo(args.config, args.run_dir, args.gpus, args.data_root), indent=2))
        elif args.command == "run-yolo26":
            print(json.dumps(run_yolo(args.config, args.run_dir, args.gpus, args.data_root), indent=2))
        elif args.command == "train-yolo26":
            print(train_yolo(args.run_dir, args.gpus))
        elif args.command == "infer-yolo26":
            if args.out_dir is not None:
                print(infer_yolo(args.run_dir, args.split, args.checkpoint, predict_overrides,
                                 out_dir=args.out_dir))
            elif predict_overrides:
                print(infer_yolo(args.run_dir, args.split, args.checkpoint, predict_overrides))
            else:
                print(infer_yolo(args.run_dir, args.split, args.checkpoint))
        elif args.command == "submit-yolo26":
            print(json.dumps(submit_yolo(args.run_dir, args.data_root, args.out_dir,
                                         predict_overrides), indent=2))
        elif args.command == "sweep-yolo26":
            print(json.dumps(sweep_yolo(args.run_dir, args.sweep_config, args.data_root,
                                        args.out_dir), indent=2))
        else:
            print(json.dumps(check_yolo_environment(args.gpus), indent=2))
    elif args.command == "prepare":
        run_dir = args.run_dir or new_run_dir(pipeline_name(args.config))
        print(prepare(args.config, run_dir, args.gpus, args.data_root))
    elif args.command == "train":
        print(train(args.run_dir, args.gpus))
    elif args.command == "infer":
        print(infer(args.run_dir, args.split, args.checkpoint))
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.run_dir, args.data_root), indent=2))
    elif args.command == "run-baseline":
        print(json.dumps(run_baseline(args.config, args.run_dir, args.gpus, args.data_root), indent=2))
    elif args.command == "check-training-env":
        print(json.dumps(check_training_environment(args.config, args.gpus), indent=2))
    elif args.command == "validate-predictions":
        result = validate_predictions(args.metadata, args.pred)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "export-submission":
        started_at = timestamp()
        out, run_dir = _artifact_path(args.out, "export_submission", "submission.csv")
        parameters = {"metadata": str(args.metadata.resolve()), "predictions": str(args.pred.resolve())}
        try:
            result = export_submission(args.metadata, args.pred, out)
        except Exception as exc:
            _record_artifact(out, run_dir, pipeline="export_submission", parameters=parameters,
                             status="failed", started_at=started_at, error=str(exc))
            raise
        _record_artifact(out, run_dir, pipeline="export_submission", parameters=parameters,
                         status="completed", started_at=started_at)
        print(f"Submission: {out}")
        print(json.dumps(result, indent=2))
    elif args.command == "validate-submission":
        result = validate_submission(args.metadata, args.csv)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "environment":
        print(environment_text(), end="")


if __name__ == "__main__":
    main()
