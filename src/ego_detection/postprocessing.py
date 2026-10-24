"""Shared original-pixel COCO geometry, ranking and suppression."""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


def unflip_xywh(box, width):
    x, y, w, h = map(float, box)
    return [float(width) - x - w, y, w, h]


def topk(predictions, count=100):
    if type(count) is not int or count <= 0:
        raise ValueError("detection cap must be a positive integer")
    grouped = defaultdict(list)
    for item in predictions:
        grouped[item["image_id"]].append(item)
    return [item for image in sorted(grouped)
            for item in sorted(grouped[image], key=lambda p: -p["score"])[:count]]


def ious(box, boxes):
    other = np.asarray(boxes, dtype=np.float64)
    if other.size == 0:
        return np.empty(0, dtype=np.float64)
    b = np.asarray(box, dtype=np.float64)
    if (b.shape != (4,) or other.ndim != 2 or other.shape[1] != 4
            or not np.all(np.isfinite(b)) or not np.all(np.isfinite(other))
            or np.any(b[2:] <= 0) or np.any(other[:, 2:] <= 0)):
        raise ValueError("boxes must have finite xywh and positive dimensions")
    lo = np.maximum(b[:2], other[:, :2])
    hi = np.minimum(b[:2] + b[2:], other[:, :2] + other[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    union = b[2:].prod() + other[:, 2:].prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def rerank(predictions, components, weights, power=0.5, floor=0.0):
    if len(components) != len(weights) or not components:
        raise ValueError("components and weights must match")
    if not all(math.isfinite(w) and w > 0 for w in weights):
        raise ValueError("finite positive weights required")
    if not math.isfinite(power) or power <= 0 or not math.isfinite(floor) or not 0 <= floor <= 1:
        raise ValueError("invalid reranking parameters")
    # Preserve historical arithmetic for ordinary weights; scale only on overflow.
    total = sum(weights)
    if not math.isfinite(total):
        weights = [w / max(weights) for w in weights]
        total = sum(weights)
    grouped = []
    for component in components:
        indexes = defaultdict(list)
        for item in component:
            indexes[item["image_id"], item["category_id"]].append(item["bbox"])
        grouped.append({key: np.asarray(boxes, dtype=np.float64)
                        for key, boxes in indexes.items()})
    result = []
    for item in predictions:
        key = item["image_id"], item["category_id"]
        support = [float(ious(item["bbox"], g.get(key, [])).max(initial=0)) for g in grouped]
        quality = sum(w * overlap for w, overlap in zip(weights, support)) / total
        factor = (floor + (1 - floor) * min(1.0, max(0.0, quality))) ** power
        result.append(dict(item, score=float(item["score"] * factor)))
    return topk(result)


def suppress(predictions, spec):
    kind = spec.get("kind")
    if kind not in {"hard_nms", "soft_nms"}:
        raise ValueError("suppression kind must be hard_nms or soft_nms")
    mode = spec.get("mode", "linear")
    if kind == "soft_nms" and mode not in {"linear", "gaussian"}:
        raise ValueError("soft NMS mode must be linear or gaussian")
    if kind == "hard_nms" or mode == "linear":
        threshold = spec.get("iou", 0.5)
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("IoU threshold must be in (0, 1]")
    if kind == "soft_nms" and mode == "gaussian":
        sigma = spec.get("sigma", 0.5)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("Gaussian sigma must be finite and positive")
    groups = defaultdict(list)
    for item in predictions:
        groups[item["image_id"], item["category_id"]].append(item)
    result = []
    for entries in groups.values():
        boxes = np.asarray([p["bbox"] for p in entries], dtype=np.float64)
        scores = np.asarray([p["score"] for p in entries], dtype=np.float64)
        alive = np.arange(len(entries))
        while len(alive):
            best = int(alive[np.argmax(scores[alive])])
            score = float(scores[best])
            if score < 0.0001:
                break
            result.append(dict(entries[best], score=score))
            alive = alive[alive != best]
            if not len(alive):
                break
            overlap = ious(boxes[best], boxes[alive])
            if kind == "hard_nms":
                alive = alive[overlap <= threshold]
            elif mode == "gaussian":
                scores[alive] *= np.exp(-(overlap * overlap) / sigma)
            else:
                scores[alive] *= np.where(overlap > threshold, 1 - overlap, 1)
    return topk(result)
