"""Export and validate the competition's one-row-per-image CSV format."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from .data import load_coco
from .artifacts import file_sha256
from .predictions import validate_prediction_items, validate_predictions


FIELDS = ("image_id", "category_id", "bbox", "score")


def audit_submission_pair(metadata: Path, predictions: Path, submission: Path,
                          expected_sha256: str) -> dict:
    """Verify a completed export without rewriting historical files."""
    if file_sha256(submission) != expected_sha256:
        raise ValueError("completed submission SHA256 mismatch")
    validation = validate_predictions(metadata, predictions)
    if not validation["ok"]:
        raise ValueError(f"invalid saved predictions: {validation['errors'][:5]}")
    result = validate_submission(metadata, submission)
    if not result["ok"]:
        raise ValueError(f"invalid saved submission: {result['errors'][:5]}")
    grouped = defaultdict(list)
    for detection in json.loads(predictions.read_text()):
        grouped[detection["image_id"]].append({field: detection[field] for field in FIELDS})
    with submission.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if json.loads(row["predictions"]) != grouped[int(row["id"])]:
                raise ValueError("completed CSV differs from saved predictions")
    return dict(result, csv_json_equivalent=True, submission_sha256=expected_sha256)


def validate_submission(metadata: Path, submission: Path) -> dict:
    images = load_coco(metadata)["images"]
    expected_ids = [image["id"] for image in images]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("test metadata contains duplicate image IDs")
    errors = []
    detections = 0
    with submission.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "predictions"]:
            raise ValueError("submission header must be id,predictions")
        rows = list(reader)
    if len(rows) != len(expected_ids):
        errors.append(f"expected {len(expected_ids)} rows, found {len(rows)}")
    all_predictions = []
    for index, row in enumerate(rows):
        try:
            if set(row) != {"id", "predictions"}:
                raise ValueError("row must contain exactly id and predictions")
            image_id = int(row["id"])
            if index >= len(expected_ids) or image_id != expected_ids[index]:
                raise ValueError("image ID does not match test.json order")
            predictions = json.loads(row["predictions"])
            if not isinstance(predictions, list):
                raise ValueError("predictions must be a JSON array")
            for prediction in predictions:
                if not isinstance(prediction, dict) or set(prediction) != set(FIELDS):
                    raise ValueError("detection must contain image_id, category_id, bbox, score")
                if prediction["image_id"] != image_id:
                    raise ValueError("detection image_id differs from row id")
            detections += len(predictions)
            all_predictions.extend(predictions)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"row {index + 1}: {exc}")
    if not errors:
        errors.extend(validate_prediction_items(metadata, all_predictions)["errors"])
    return {"ok": not errors, "rows": len(rows), "detections": detections, "errors": errors}


def export_submission(metadata: Path, predictions: Path, output: Path) -> dict:
    """Create CSV only from validated, nonempty test detections."""
    validation = validate_predictions(metadata, predictions)
    if not validation["ok"]:
        raise ValueError(f"invalid test predictions: {validation['errors'][:5]}")
    if validation["detections"] == 0:
        raise ValueError("prediction file has no detections; refusing an empty baseline submission")
    if output.exists():
        raise FileExistsError(f"submission already exists: {output}")

    images = load_coco(metadata)["images"]
    ids = [image["id"] for image in images]
    if len(ids) != len(set(ids)):
        raise ValueError("test metadata contains duplicate image IDs")
    grouped = defaultdict(list)
    for detection in json.loads(predictions.read_text(encoding="utf-8")):
        grouped[detection["image_id"]].append({field: detection[field] for field in FIELDS})

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=output.parent,
                                     prefix=f".{output.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.writer(stream)
        writer.writerow(("id", "predictions"))
        for image_id in ids:
            writer.writerow((image_id, json.dumps(grouped[image_id], ensure_ascii=False,
                                                  allow_nan=False, separators=(",", ":"))))
    try:
        result = validate_submission(metadata, temporary)
        if not result["ok"] or result["detections"] != validation["detections"]:
            raise ValueError(f"generated submission failed validation: {result['errors'][:5]}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return result
