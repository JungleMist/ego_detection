"""Offline, class-aware fusion of original-image COCO detections.

WBF requires the optional ``ensemble-boxes`` package. No checkpoint or GPU is
needed; image IDs remain Python integers throughout coordinate conversion.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import numpy as np


def split_image_groups(images: list[dict], fraction: float = 0.6, seed: int = 3407) -> dict:
    """Split whole capture groups, independent of predictions and annotations."""
    if not 0 < fraction < 1:
        raise ValueError("split fraction must be between zero and one")
    groups = defaultdict(list)
    for image in images:
        if image.get("group_id") is None:
            raise ValueError("capture group_id is required for every image")
        groups[str(image["group_id"])].append(image["id"])
    ordered = sorted(groups, key=lambda group: hashlib.sha256(
        f"{seed}:{group}".encode()).hexdigest())
    count = round(len(ordered) * fraction)
    if not 0 < count < len(ordered):
        raise ValueError("both partitions require at least one capture group")
    result = {}
    for name, selected in (("search", ordered[:count]), ("confirm", ordered[count:])):
        result[name] = {"groups": selected,
                        "image_ids": sorted(i for group in selected for i in groups[group])}
    return result


def class_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray,
              iou_threshold: float) -> list[int]:
    """Greedy NMS with continuous xyxy geometry, separately for each class."""
    keep = []
    for label in np.unique(labels):
        indexes = np.flatnonzero(labels == label)
        order = indexes[np.argsort(-scores[indexes], kind="stable")]
        while len(order):
            first = order[0]
            keep.append(int(first))
            rest = order[1:]
            lo = np.maximum(boxes[first, :2], boxes[rest, :2])
            hi = np.minimum(boxes[first, 2:], boxes[rest, 2:])
            intersection = np.maximum(hi - lo, 0).prod(axis=1)
            area = (boxes[rest, 2:] - boxes[rest, :2]).prod(axis=1)
            first_area = (boxes[first, 2:] - boxes[first, :2]).prod()
            iou = intersection / (first_area + area - intersection)
            order = rest[iou <= iou_threshold]
    return sorted(keep, key=lambda index: -scores[index])


def validate_fusion_settings(source_count: int, *, weights: list[float],
                             method: str = "wbf", iou_thr: float = 0.7,
                             skip_box_thr: float = 0.001,
                             conf_type: str = "box_and_model_avg", max_det: int = 100) -> None:
    """Validate recipes without importing optional fusion dependencies."""
    if source_count != len(weights) or not weights:
        raise ValueError("one weight is required per prediction source")
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("model weights must be finite and positive")
    if method not in {"nms", "wbf"} or not 0 < iou_thr <= 1:
        raise ValueError("invalid fusion method or IoU threshold")
    if not 0 <= skip_box_thr <= 1 or type(max_det) is not int or max_det <= 0:
        raise ValueError("invalid confidence threshold or detection cap")
    if conf_type not in {"avg", "max", "box_and_model_avg", "absent_model_aware_avg"}:
        raise ValueError("invalid WBF confidence rule")


def fuse_predictions(images: list[dict], predictions: list[list[dict]], *,
                     weights: list[float], method: str = "wbf", iou_thr: float = 0.7,
                     skip_box_thr: float = 0.001, conf_type: str = "box_and_model_avg",
                     max_det: int = 100) -> list[dict]:
    """Fuse each image in normalized xyxy, then restore pixel xywh.

    NMS scores are multiplied by relative model weight (maximum weight = 1).
    WBF confidence follows ensemble-boxes, including penalties for missing
    model support; max_det is an explicit global per-image export cap.
    Zero-score boxes are excluded because they cannot define WBF geometry.
    """
    validate_fusion_settings(len(predictions), weights=weights, method=method,
                             iou_thr=iou_thr, skip_box_thr=skip_box_thr,
                             conf_type=conf_type, max_det=max_det)
    if method == "wbf":
        from ensemble_boxes import weighted_boxes_fusion

    image_ids = {image["id"] for image in images}
    grouped = []
    for source in predictions:
        by_image = defaultdict(list)
        for item in source:
            if (item["image_id"] in image_ids and item["score"] > 0
                    and item["score"] >= skip_box_thr):
                by_image[item["image_id"]].append(item)
        grouped.append(by_image)
    output = []
    for image in images:
        scale = np.array([image["width"], image["height"]] * 2, dtype=float)
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("image dimensions must be finite and positive")
        box_lists, score_lists, label_lists = [], [], []
        for source in grouped:
            boxes, scores, labels = [], [], []
            for item in source[image["id"]]:
                x, y, width, height = item["bbox"]
                box = np.clip(np.array([x, y, x + width, y + height]) / scale, 0, 1)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                boxes.append(box)
                scores.append(item["score"])
                labels.append(item["category_id"])
            box_lists.append(boxes)
            score_lists.append(scores)
            label_lists.append(labels)
        if not any(box_lists):
            continue
        if method == "wbf":
            boxes, scores, labels = weighted_boxes_fusion(
                box_lists, score_lists, label_lists, weights=weights,
                iou_thr=iou_thr, skip_box_thr=skip_box_thr, conf_type=conf_type)
        else:
            boxes = np.array([box for source in box_lists for box in source])
            scores = np.array([score * weight / max(weights)
                               for source, weight in zip(score_lists, weights) for score in source])
            labels = np.array([label for source in label_lists for label in source])
            selected = class_nms(boxes, scores, labels, iou_thr)
            boxes, scores, labels = boxes[selected], scores[selected], labels[selected]
        if np.any(scores > 1 + 1e-6) or np.any(scores < 0) or not np.all(np.isfinite(scores)):
            raise ValueError("WBF confidence outside [0,1]; use box_and_model_avg to handle same-model duplicates")
        if (not np.all(np.isfinite(boxes))
                or np.any(boxes[:, 2:] <= boxes[:, :2])):
            raise ValueError("fusion produced nonfinite or nonpositive box geometry")
        scores = np.clip(scores, 0, 1)  # Only tolerates floating-point roundoff.
        order = np.argsort(-scores, kind="stable")[:max_det]
        for index in order:
            x1, y1, x2, y2 = (boxes[index] * scale).tolist()
            output.append({"image_id": image["id"], "category_id": int(labels[index]),
                           "bbox": [x1, y1, x2 - x1, y2 - y1],
                           "score": float(scores[index])})
    return output
