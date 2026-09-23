"""Command line entry point for the Stage 1 baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import validate_dataset
from .device_smoke import run_device_smoke
from .experiment import (DATA_ROOT, DEFAULT_CONFIG, check_training_environment,
                         environment_text, evaluate, infer, prepare, run_baseline, train)
from .predictions import validate_predictions
from .preview import write_preview
from .submission import export_submission, validate_submission


def main() -> None:
    parser = argparse.ArgumentParser(prog="ego-detection")
    sub = parser.add_subparsers(dest="command", required=True)

    data = sub.add_parser("check-data", help="validate all COCO splits and the YOLO category order")
    data.add_argument("--data-root", type=Path, default=DATA_ROOT)
    data.add_argument("--out", type=Path)

    preview = sub.add_parser("preview", help="write an HTML gallery of training boxes")
    preview.add_argument("--data-root", type=Path, default=DATA_ROOT)
    preview.add_argument("--out", type=Path, default=Path("outputs/dataset_preview.html"))
    preview.add_argument("--count", type=int, default=24)
    preview.add_argument("--seed", type=int, default=3407)

    smoke = sub.add_parser("device-smoke", help="exercise COCO loading and short training on CPU/MPS/CUDA")
    smoke.add_argument("--data-root", type=Path, default=DATA_ROOT)
    smoke.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    smoke.add_argument("--steps", type=int, default=3)
    smoke.add_argument("--seed", type=int, default=3407)
    smoke.add_argument("--out", type=Path)

    for name in ("prepare", "run-baseline"):
        command = sub.add_parser(name)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--gpus", type=int, default=1)
        command.add_argument("--data-root", type=Path, default=DATA_ROOT)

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
    submission.add_argument("--out", type=Path, required=True)

    submission_check = sub.add_parser("validate-submission", help="check CSV rows and detection schema")
    submission_check.add_argument("--metadata", type=Path, default=DATA_ROOT / "test.json")
    submission_check.add_argument("--csv", type=Path, required=True)

    sub.add_parser("environment")
    args = parser.parse_args()
    if args.command == "check-data":
        result = validate_dataset(args.data_root)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "preview":
        if args.count < 1:
            parser.error("--count must be positive")
        count = write_preview(args.data_root, args.out, args.count, args.seed)
        print(f"Wrote {count} samples to {args.out.resolve()}")
    elif args.command == "device-smoke":
        result = run_device_smoke(args.data_root, args.device, args.steps, args.seed)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif args.command == "prepare":
        print(prepare(args.config, args.run_dir, args.gpus, args.data_root))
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
        print(json.dumps(export_submission(args.metadata, args.pred, args.out), indent=2))
    elif args.command == "validate-submission":
        result = validate_submission(args.metadata, args.csv)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
    elif args.command == "environment":
        print(environment_text(), end="")


if __name__ == "__main__":
    main()
