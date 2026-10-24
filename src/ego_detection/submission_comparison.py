#!/usr/bin/env python3
"""Compare two submission CSV files without relying on row/detection order.

The expected CSV shape is the competition submission format::

    id,predictions
    123,"[{""image_id"":123,""category_id"":0,""bbox"":[x,y,w,h],""score"":0.9}]"

The header is optional; both submissions and headerless CSVs such as
``resource/data/test_predictions.csv`` are accepted.

The script compares:

* rows by ``id`` (not by file position),
* detections as multisets (not by JSON-array position),
* optional diagnostic metrics from an explicitly supplied reference label directory.

Metrics require ``--metrics --labels PATH`` and use pycocotools COCO bbox evaluation.
Competition test metadata contains no ground truth; these are local reference-label diagnostics.  If pycocotools is not
installed, prediction comparison still runs and the metric section is skipped.
On a machine without it, use for example::

    uv run --with pycocotools python comparison.py a.csv b.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


COCO_METRICS = (
    ("AP", "AP @[IoU=0.50:0.95]"),
    ("AP50", "AP @[IoU=0.50]"),
    ("AP75", "AP @[IoU=0.75]"),
    ("APs", "AP (small)"),
    ("APm", "AP (medium)"),
    ("APl", "AP (large)"),
    ("AR1", "AR @maxDets=1"),
    ("AR10", "AR @maxDets=10"),
    ("AR100", "AR @maxDets=100"),
    ("ARs", "AR (small)"),
    ("ARm", "AR (medium)"),
    ("ARl", "AR (large)"),
)

NUMERIC_FIELDS = ("image_id", "category_id", "bbox", "score")


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError as exc:
                raise ValueError(f"{field} must be an integer") from exc
            if number.is_integer():
                return int(number)
    raise ValueError(f"{field} must be an integer")


def _as_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be numeric") from exc
    else:
        raise ValueError(f"{field} must be numeric")
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def parse_submission(path: Path) -> tuple[dict[int, list[dict[str, Any]]], list[str]]:
    """Read a two-column ``id,predictions`` CSV, with or without a header.

    Rows are keyed by image id, so the file's row order is irrelevant.  A
    degenerate bbox is kept for prediction comparison but reported and removed
    from COCO metric evaluation.
    """

    rows: dict[int, list[dict[str, Any]]] = {}
    warnings: list[str] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        all_rows = list(csv.reader(stream))
    if not all_rows:
        raise ValueError(f"{path}: empty file")

    first = all_rows[0]
    normalized = [item.strip().lower() for item in first]
    header_variants = (
        ["id", "predictions"],
        ["id", "prediction"],
        ["image_id", "predictions"],
        ["image_id", "prediction"],
    )
    if normalized in header_variants:
        data_rows = all_rows[1:]
        first_line = 2
    else:
        data_rows = all_rows
        first_line = 1

    for line_number, row in enumerate(data_rows, start=first_line):
        if not row or all(not item.strip() for item in row):
            continue
        if len(row) != 2:
            raise ValueError(f"{path}:{line_number}: expected 2 columns, found {len(row)}")
        try:
            image_id = _as_int(row[0], "id")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if image_id in rows:
            raise ValueError(f"{path}:{line_number}: duplicate image id {image_id}")

        payload = row[1].strip()
        if not payload:
            predictions: Any = []
        else:
            try:
                predictions = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid predictions JSON: {exc.msg}") from exc
        if not isinstance(predictions, list):
            raise ValueError(f"{path}:{line_number}: predictions must be a JSON array")

        clean_predictions: list[dict[str, Any]] = []
        for index, detection in enumerate(predictions):
            where = f"{path}:{line_number}: prediction {index}"
            if not isinstance(detection, dict):
                raise ValueError(f"{where}: must be an object")
            missing = [field for field in NUMERIC_FIELDS if field not in detection]
            if missing:
                raise ValueError(f"{where}: missing fields {missing}")

            detection_image_id = _as_int(detection["image_id"], f"{where}.image_id")
            if detection_image_id != image_id:
                raise ValueError(
                    f"{where}: image_id {detection_image_id} differs from row id {image_id}"
                )
            category_id = _as_int(detection["category_id"], f"{where}.category_id")
            if category_id < 0:
                raise ValueError(f"{where}: category_id must be non-negative")

            bbox_value = detection["bbox"]
            if not isinstance(bbox_value, (list, tuple)) or len(bbox_value) != 4:
                raise ValueError(f"{where}: bbox must contain four numbers")
            bbox = [_as_float(value, f"{where}.bbox[{i}]") for i, value in enumerate(bbox_value)]
            if bbox[2] <= 0 or bbox[3] <= 0:
                warnings.append(
                    f"{where}: nonpositive bbox size; kept for comparison, skipped in COCO metrics"
                )

            score = _as_float(detection["score"], f"{where}.score")
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{where}: score must be in [0, 1]")

            clean_predictions.append(
                {
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": bbox,
                    "score": score,
                }
            )
        rows[image_id] = clean_predictions
    return rows, warnings


def detection_key(detection: dict[str, Any], decimals: int) -> tuple[int, float, float, float, float, float]:
    """Return a hashable key that ignores detection order and tiny float noise."""

    return (
        int(detection["category_id"]),
        *(round(float(value), decimals) for value in detection["bbox"]),
        round(float(detection["score"]), decimals),
    )


def format_detection(key: tuple[int, float, float, float, float, float]) -> str:
    category_id, x, y, width, height, score = key
    return (
        f"c={category_id} bbox=({x:.3f},{y:.3f},{width:.3f},{height:.3f}) "
        f"score={score:.4f}"
    )


def summarize_rows(rows: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    per_class = Counter()
    scores = []
    for predictions in rows.values():
        for detection in predictions:
            per_class[detection["category_id"]] += 1
            scores.append(detection["score"])
    return {
        "images": len(rows),
        "detections": sum(len(value) for value in rows.values()),
        "per_class": {key: per_class[key] for key in sorted(per_class)},
        "mean_score": statistics.fmean(scores) if scores else None,
        "median_score": statistics.median(scores) if scores else None,
    }


def compare_predictions(
    rows_a: dict[int, list[dict[str, Any]]],
    rows_b: dict[int, list[dict[str, Any]]],
    decimals: int,
    top: int,
) -> dict[str, Any]:
    ids_a = set(rows_a)
    ids_b = set(rows_b)
    common = sorted(ids_a & ids_b)
    only_a = sorted(ids_a - ids_b)
    only_b = sorted(ids_b - ids_a)

    changed: list[tuple[int, Counter, Counter]] = []
    identical_rows = 0
    for image_id in common:
        counter_a = Counter(detection_key(det, decimals) for det in rows_a[image_id])
        counter_b = Counter(detection_key(det, decimals) for det in rows_b[image_id])
        if counter_a == counter_b:
            identical_rows += 1
            continue
        changed.append((image_id, counter_a, counter_b))

    all_counter_a = Counter(
        detection_key(det, decimals)
        for image_id in sorted(rows_a)
        for det in rows_a[image_id]
    )
    all_counter_b = Counter(
        detection_key(det, decimals)
        for image_id in sorted(rows_b)
        for det in rows_b[image_id]
    )
    detections_only_a = sum((all_counter_a - all_counter_b).values())
    detections_only_b = sum((all_counter_b - all_counter_a).values())

    class_delta = Counter()
    for image_id in sorted(rows_b):
        class_delta.update(det["category_id"] for det in rows_b[image_id])
    for image_id in sorted(rows_a):
        class_delta.subtract(det["category_id"] for det in rows_a[image_id])

    examples = []
    for image_id, counter_a, counter_b in sorted(
        changed,
        key=lambda item: (
            -sum((item[1] - item[2]).values()),
            -sum((item[2] - item[1]).values()),
            item[0],
        ),
    )[: max(0, top)]:
        a_only = sorted((counter_a - counter_b).elements())
        b_only = sorted((counter_b - counter_a).elements())
        examples.append(
            {
                "image_id": image_id,
                "a_detections": sum(counter_a.values()),
                "b_detections": sum(counter_b.values()),
                "a_only_count": len(a_only),
                "b_only_count": len(b_only),
                "a_only_examples": [format_detection(value) for value in a_only[:3]],
                "b_only_examples": [format_detection(value) for value in b_only[:3]],
            }
        )

    return {
        "common_rows": len(common),
        "only_a_ids": only_a,
        "only_b_ids": only_b,
        "identical_rows": identical_rows,
        "changed_rows": len(changed),
        "detections_only_a": detections_only_a,
        "detections_only_b": detections_only_b,
        "per_class_delta": {key: class_delta[key] for key in sorted(class_delta)},
        "examples": examples,
    }


def load_metadata(metadata_path: Path) -> dict[str, Any]:
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{metadata_path}: expected a JSON object")
    if not isinstance(data.get("images"), list) or not isinstance(data.get("categories"), list):
        raise ValueError(f"{metadata_path}: images and categories must be arrays")
    return data


def build_ground_truth(metadata: dict[str, Any], labels_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Convert test YOLO labels into a COCO ground-truth document."""

    warnings = []
    images = []
    annotations = []
    annotation_id = 0
    for image in metadata["images"]:
        image_id = _as_int(image.get("id"), "test image id")
        width = _as_int(image.get("width"), f"image {image_id} width")
        height = _as_int(image.get("height"), f"image {image_id} height")
        if width <= 0 or height <= 0:
            raise ValueError(f"image {image_id}: invalid dimensions {width}x{height}")
        images.append(
            {
                "id": image_id,
                "width": width,
                "height": height,
                "file_name": image.get("file_name", f"{image_id}.jpg"),
            }
        )

        label_path = labels_dir / f"{image_id}.txt"
        if not label_path.is_file():
            warnings.append(f"missing test label: {label_path}")
            continue
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            values = line.split()
            if not values:
                continue
            if len(values) not in (5, 6):
                raise ValueError(f"{label_path}:{line_number}: expected 5 or 6 columns")
            category_id = _as_int(values[0], f"{label_path}:{line_number} category")
            center_x, center_y, box_width, box_height = (
                _as_float(value, f"{label_path}:{line_number} coordinate") for value in values[1:5]
            )
            box_width_px = box_width * width
            box_height_px = box_height * height
            if box_width_px <= 0 or box_height_px <= 0:
                warnings.append(f"skipping degenerate test label: {label_path}:{line_number}")
                continue
            annotation_id += 1
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [
                        (center_x - box_width / 2) * width,
                        (center_y - box_height / 2) * height,
                        box_width_px,
                        box_height_px,
                    ],
                    "area": box_width_px * box_height_px,
                    "iscrowd": 0,
                }
            )

    return (
        {
            "images": images,
            "annotations": annotations,
            "categories": metadata["categories"],
        },
        warnings,
    )


def evaluate_coco(ground_truth: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Return COCO bbox metrics, or an explanatory error when unavailable."""

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return {
            "available": False,
            "error": "pycocotools is not installed; run this environment with pycocotools available",
        }

    with tempfile.TemporaryDirectory(prefix="comparison_coco_") as directory:
        gt_path = Path(directory) / "gt.json"
        gt_path.write_text(
            json.dumps(ground_truth, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        output = io.StringIO()
        try:
            with redirect_stdout(output):
                coco_gt = COCO(str(gt_path))
                if predictions:
                    coco_dt = coco_gt.loadRes(predictions)
                    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
                    evaluator.evaluate()
                    evaluator.accumulate()
                    evaluator.summarize()
                    stats = [float(value) for value in evaluator.stats]
                    precision = evaluator.eval.get("precision")
                    category_ids = list(evaluator.params.catIds)
                else:
                    stats = [0.0] * len(COCO_METRICS)
                    precision = None
                    category_ids = []
        except Exception as exc:  # pycocotools uses its own exception types.
            return {"available": False, "error": f"COCO evaluation failed: {exc}"}

    metrics = {}
    for index, (name, _) in enumerate(COCO_METRICS):
        value = stats[index] if index < len(stats) else -1.0
        metrics[name] = value if value >= 0 else None

    per_class = {}
    if precision is not None:
        category_names = {category["id"]: category.get("name", str(category["id"]))
                          for category in ground_truth["categories"]}
        category_order = {name: index for index, name in enumerate(category_names.values())}
        for index, category_id in enumerate(category_ids):
            values = precision[:, :, index, 0, 2]
            values = values[values > -1]
            name = category_names.get(category_id, str(category_id))
            per_class[name] = float(values.mean()) if values.size else None
        per_class = dict(
            sorted(
                per_class.items(),
                key=lambda item: (category_order.get(item[0], len(category_order)), item[0]),
            )
        )

    return {
        "available": True,
        "metrics": metrics,
        "per_class_ap": per_class,
    }


def print_summary(name: str, path: Path, rows: dict[int, list[dict[str, Any]]]) -> None:
    summary = summarize_rows(rows)
    print(f"{name}: {path}")
    if summary["mean_score"] is None:
        print(f"  images={summary['images']} detections={summary['detections']}")
    else:
        print(
            f"  images={summary['images']} detections={summary['detections']} "
            f"mean_score={summary['mean_score']:.4f}"
        )
    print(f"  per-class={summary['per_class']}")


def _format_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _format_delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def print_metric_table(
    metrics_a: dict[str, Any] | None,
    metrics_b: dict[str, Any] | None,
    labels_dir: Path,
) -> None:
    if not metrics_a or not metrics_b:
        return
    if not metrics_a.get("available") or not metrics_b.get("available"):
        return
    print(f"\nTest metrics (COCO bbox, labels from {labels_dir}):")
    print(f"{'Metric':<7} {'A':>8} {'B':>8} {'delta(B-A)':>11}")
    for name, _ in COCO_METRICS:
        value_a = metrics_a["metrics"].get(name)
        value_b = metrics_b["metrics"].get(name)
        delta = None if value_a is None or value_b is None else value_b - value_a
        print(f"{name:<7} {_format_metric(value_a):>8} {_format_metric(value_b):>8} {_format_delta(delta):>11}")

    names = list(metrics_a["per_class_ap"])
    names.extend(name for name in metrics_b["per_class_ap"] if name not in names)
    if names:
        print("\nPer-class AP:")
        print(f"{'class':<10} {'A':>8} {'B':>8} {'delta(B-A)':>11}")
        for name in names:
            value_a = metrics_a["per_class_ap"].get(name)
            value_b = metrics_b["per_class_ap"].get(name)
            delta = None if value_a is None or value_b is None else value_b - value_a
            print(f"{name:<10} {_format_metric(value_a):>8} {_format_metric(value_b):>8} {_format_delta(delta):>11}")


def print_prediction_diff(diff: dict[str, Any], decimals: int) -> None:
    print("\nPrediction comparison (row order and detection order ignored):")
    print(
        f"  common_rows={diff['common_rows']} identical_rows={diff['identical_rows']} "
        f"changed_rows={diff['changed_rows']}"
    )
    if diff["only_a_ids"]:
        print(f"  only in A: {len(diff['only_a_ids'])} images (first 10: {diff['only_a_ids'][:10]})")
    if diff["only_b_ids"]:
        print(f"  only in B: {len(diff['only_b_ids'])} images (first 10: {diff['only_b_ids'][:10]})")
    print(
        f"  detections not in B (A only)={diff['detections_only_a']} "
        f"detections not in A (B only)={diff['detections_only_b']}"
    )
    nonzero_delta = {key: value for key, value in diff["per_class_delta"].items() if value}
    print(f"  per-class count delta(B-A)={nonzero_delta or '{}'}")

    if diff["examples"]:
        print(f"\n  Top changed images (matched at {decimals} decimals):")
    for example in diff["examples"]:
        print(
            f"  id={example['image_id']} A={example['a_detections']} B={example['b_detections']} "
            f"A-only={example['a_only_count']} B-only={example['b_only_count']}"
        )
        for value in example["a_only_examples"]:
            print(f"    A only: {value}")
        for value in example["b_only_examples"]:
            print(f"    B only: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two id,predictions submission CSV files order-insensitively."
    )
    parser.add_argument("csv_a", type=Path, help="first submission CSV")
    parser.add_argument("csv_b", type=Path, help="second submission CSV")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "resource/data",
        help="course data directory (default: <project>/resource/data)",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="test metadata JSON (default: <data-root>/test.json)",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="test YOLO label directory (default: <data-root>/labels/test)",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=6,
        help="decimal places used to compare bbox and score values (default: 6)",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="number of changed images to show (default: 20)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="write a machine-readable report")
    metric_options = parser.add_mutually_exclusive_group()
    metric_options.add_argument("--metrics", action="store_true", help="explicitly evaluate against local reference labels")
    metric_options.add_argument("--no-metrics", action="store_true", help="compare predictions only (the default)")
    args = parser.parse_args()

    if args.metrics and args.labels is None:
        parser.error("--metrics requires explicit --labels; competition test metadata is unlabeled")
    if args.decimals < 0:
        parser.error("--decimals must be non-negative")
    if not args.csv_a.is_file():
        parser.error(f"not a file: {args.csv_a}")
    if not args.csv_b.is_file():
        parser.error(f"not a file: {args.csv_b}")

    data_root = args.data_root.resolve()
    metadata_path = (args.metadata or data_root / "test.json").resolve()
    labels_dir = (args.labels or data_root / "labels/test").resolve()

    try:
        rows_a, parse_warnings_a = parse_submission(args.csv_a)
        rows_b, parse_warnings_b = parse_submission(args.csv_b)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if parse_warnings_a:
        print(f"Input notes for A: {len(parse_warnings_a)} invalid prediction(s), e.g. {parse_warnings_a[:2]}")
    if parse_warnings_b:
        print(f"Input notes for B: {len(parse_warnings_b)} invalid prediction(s), e.g. {parse_warnings_b[:2]}")

    diff = compare_predictions(rows_a, rows_b, args.decimals, args.top)
    summary_a = summarize_rows(rows_a)
    summary_b = summarize_rows(rows_b)

    print_summary("A", args.csv_a, rows_a)
    print_summary("B", args.csv_b, rows_b)
    print_prediction_diff(diff, args.decimals)

    report: dict[str, Any] = {
        "csv_a": str(args.csv_a.resolve()),
        "csv_b": str(args.csv_b.resolve()),
        "summary_a": summary_a,
        "summary_b": summary_b,
        "prediction_diff": diff,
        "metrics": None,
        "warnings": parse_warnings_a + parse_warnings_b,
    }

    if not args.metrics:
        print("\nReference-label metrics skipped (enable with --metrics --labels).")
    else:
        if not metadata_path.is_file():
            print(f"\nTest metrics skipped: metadata not found: {metadata_path}")
        elif not labels_dir.is_dir():
            print(f"\nTest metrics skipped: labels directory not found: {labels_dir}")
        else:
            try:
                metadata = load_metadata(metadata_path)
                ground_truth, gt_warnings = build_ground_truth(metadata, labels_dir)
                report["warnings"].extend(gt_warnings)
                if gt_warnings:
                    print(f"\nTest metric notes: {len(gt_warnings)} label issue(s), e.g. {gt_warnings[:2]}")
                known_image_ids = {image["id"] for image in metadata["images"]}
                unknown_a = sorted(set(rows_a) - known_image_ids)
                unknown_b = sorted(set(rows_b) - known_image_ids)
                if unknown_a or unknown_b:
                    message = (
                        f"test metric skipped: CSV contains image ids not in {metadata_path}: "
                        f"A={unknown_a[:5]} B={unknown_b[:5]}"
                    )
                    print(f"\n{message}")
                    report["warnings"].append(message)
                else:
                    detections_a = [
                        det
                        for image_id in sorted(rows_a)
                        for det in rows_a[image_id]
                        if det["bbox"][2] > 0 and det["bbox"][3] > 0
                    ]
                    detections_b = [
                        det
                        for image_id in sorted(rows_b)
                        for det in rows_b[image_id]
                        if det["bbox"][2] > 0 and det["bbox"][3] > 0
                    ]
                    skipped_a = sum(len(value) for value in rows_a.values()) - len(detections_a)
                    skipped_b = sum(len(value) for value in rows_b.values()) - len(detections_b)
                    if skipped_a or skipped_b:
                        message = (
                            "COCO metrics ignore degenerate predictions: "
                            f"A={skipped_a}, B={skipped_b}"
                        )
                        print(f"\n{message}")
                        report["warnings"].append(message)
                    metrics_a = evaluate_coco(ground_truth, detections_a)
                    metrics_b = evaluate_coco(ground_truth, detections_b)
                    report["metrics"] = {"a": metrics_a, "b": metrics_b}
                    for name, value in (("A", metrics_a), ("B", metrics_b)):
                        if not value.get("available"):
                            print(f"\nTest metrics unavailable for {name}: {value.get('error')}")
                    print_metric_table(metrics_a, metrics_b, labels_dir)
            except (OSError, ValueError, KeyError) as exc:
                message = f"test metric failed: {exc}"
                print(f"\n{message}")
                report["warnings"].append(message)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nJSON report: {args.json_out}")


if __name__ == "__main__":
    main()
