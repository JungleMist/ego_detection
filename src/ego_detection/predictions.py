"""Canonical COCO prediction checks and bbox conversion."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .data import load_coco


def xyxy_to_xywh(box: list[float]) -> list[float]:
    if len(box) != 4 or any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
        raise ValueError("xyxy box must contain four finite numbers")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("xyxy box must have positive width and height")
    return [x1, y1, x2 - x1, y2 - y1]


def validate_predictions(metadata: Path, prediction_path: Path) -> dict:
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    return validate_prediction_items(metadata, predictions)


def validate_prediction_items(metadata: Path, predictions: list) -> dict:
    source = load_coco(metadata)
    image_ids = {image["id"] for image in source["images"]}
    category_ids = {category["id"] for category in source["categories"]}
    if not isinstance(predictions, list):
        raise ValueError("prediction JSON must be a list")
    seen = set()
    errors = []
    covered = set()
    for index, prediction in enumerate(predictions):
        if not isinstance(prediction, dict):
            errors.append(f"prediction {index}: must be an object")
            continue
        image_id = prediction.get("image_id")
        category_id = prediction.get("category_id")
        bbox = prediction.get("bbox")
        score = prediction.get("score")
        valid = True
        if type(image_id) is not int or image_id not in image_ids:
            errors.append(f"prediction {index}: invalid image_id")
            valid = False
        if type(category_id) is not int or category_id not in category_ids:
            errors.append(f"prediction {index}: invalid category_id")
            valid = False
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
            errors.append(f"prediction {index}: invalid bbox")
            valid = False
        elif bbox[2] <= 0 or bbox[3] <= 0:
            errors.append(f"prediction {index}: nonpositive bbox size")
            valid = False
        if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
            errors.append(f"prediction {index}: invalid score")
            valid = False
        if type(image_id) is int and image_id in image_ids:
            covered.add(image_id)
        if valid:
            key = (image_id, category_id, *bbox, score)
            if key in seen:
                errors.append(f"prediction {index}: duplicate detection")
            seen.add(key)
    return {"ok": not errors, "detections": len(predictions), "images_with_detections": len(covered),
            "metadata_images": len(image_ids), "errors": errors}
