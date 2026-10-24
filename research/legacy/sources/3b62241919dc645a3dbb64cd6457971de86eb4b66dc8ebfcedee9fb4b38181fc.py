"""Validate supplied YOLO labels and publish cleaned, run-local copies."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from .data import category_mapping, load_coco, validate_dataset, write_clean_train


def verify_source_image(path: Path, width: int, height: int) -> None:
    """Reject corrupt sources before upstream validation can repair a symlink target."""
    from PIL import Image

    with Image.open(path) as image:
        if image.size != (width, height):
            raise ValueError(f"{path}: image dimensions differ from COCO metadata")
        if image.format == "JPEG":
            with path.open("rb") as stream:
                stream.seek(-2, 2)
                if stream.read() != b"\xff\xd9":
                    raise ValueError(f"{path}: missing JPEG end marker; refusing source image repair")
        image.verify()


def label_root(data_root: Path) -> Path:
    if (data_root / "labels/train").is_dir() and (data_root / "labels/val").is_dir():
        return data_root / "labels"
    record = data_root / "preprocessing_record.json"
    if record.is_file():
        source = Path(json.loads(record.read_text(encoding="utf-8"))["source_root"]).resolve()
        if (source / "labels/train").is_dir() and (source / "labels/val").is_dir():
            # Every label is compared with the current COCO geometry below.
            return source / "labels"
    raise FileNotFoundError("YOLO labels/train and labels/val are required; "
                            "preprocessed data may reference its original label source")


def clean_labels(text: str, expected: list[list[float]], category_count: int) -> tuple[str, dict]:
    """Check source correspondence, clip normalized boxes, and drop empty boxes."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = [float(value) for value in line.split()]
        if len(values) != 5 or any(not math.isfinite(value) for value in values):
            raise ValueError("YOLO label rows must contain five finite numbers")
        cls = values[0]
        if not cls.is_integer() or not 0 <= cls < category_count:
            raise ValueError(f"invalid YOLO class index: {cls}")
        rows.append(values)
    remaining = list(rows)
    for row in expected:
        index = next((i for i, candidate in enumerate(remaining)
                      if candidate[0] == row[0]
                      and max(abs(candidate[j] - row[j]) for j in range(1, 5)) <= 1e-6), None)
        if index is None:
            raise ValueError("YOLO labels differ from current COCO annotations")
        remaining.pop(index)
    if remaining:
        raise ValueError("YOLO labels contain extra boxes absent from COCO annotations")
    stats = {"source_boxes": len(rows), "clipped_boxes": 0, "dropped_boxes": 0,
             "duplicate_boxes": 0, "retained_boxes": 0}
    output = []
    seen = set()
    for cls, cx, cy, width, height in rows:
        if width <= 0 or height <= 0:
            stats["dropped_boxes"] += 1
            continue
        corners = [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]
        clipped = [min(1.0, max(0.0, value)) for value in corners]
        if clipped != corners:
            stats["clipped_boxes"] += 1
        x1, y1, x2, y2 = clipped
        if x2 <= x1 or y2 <= y1:
            stats["dropped_boxes"] += 1
            continue
        line = f"{int(cls)} " + " ".join(f"{value:.10f}" for value in
                                        ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        if line in seen:
            stats["duplicate_boxes"] += 1
            continue
        seen.add(line)
        output.append(line)
    stats["retained_boxes"] = len(output)
    return "\n".join(output) + ("\n" if output else ""), stats


def prepare_yolo_data(data_root: Path, run_dir: Path) -> dict:
    import yaml

    report = validate_dataset(data_root)
    unhandled = [error for error in report["errors"]
                 if not re.fullmatch(r"train: invalid annotation \d+: bbox width and height must be positive", error)]
    if unhandled:
        raise ValueError(f"dataset validation failed: {unhandled[:5]}")
    train = load_coco(data_root / "train.json")
    dropped = [item["id"] for item in train["annotations"] if item["bbox"][2] <= 0 or item["bbox"][3] <= 0]
    allowed = {f"train: invalid annotation {item}: bbox width and height must be positive" for item in dropped}
    if set(report["errors"]) != allowed:
        raise ValueError(f"dataset validation failed: {report['errors'][:5]}")
    labels = label_root(data_root)
    to_model, to_dataset = category_mapping(report["categories"])
    derived = run_dir / "derived_data"
    summary = {"label_source": str(labels), "splits": {}, "label_fingerprints": {},
               "modified_files": []}
    image_map = {}
    for split in ("train", "val", "test"):
        coco = load_coco(data_root / f"{split}.json")
        annotations = defaultdict(list)
        for item in coco["annotations"]:
            annotations[item["image_id"]].append(item)
        stats = {"images": len(coco["images"]), "source_boxes": 0, "clipped_boxes": 0,
                 "dropped_boxes": 0, "duplicate_boxes": 0, "retained_boxes": 0}
        for image in coco["images"]:
            relative = Path(image["file_name"])
            verify_source_image(data_root / "images" / relative, image["width"], image["height"])
            # Unique image IDs also avoid label-name collisions across extensions.
            destination = derived / "images" / split / f"{image['id']}{relative.suffix}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(data_root / "images" / relative)
            image_map[str(destination)] = {"image_id": image["id"], "split": split,
                                           "source": str(data_root / "images" / relative)}
            if split == "test":
                continue
            source = labels / relative.with_suffix(".txt")
            expected = []
            for item in annotations[image["id"]]:
                if item.get("iscrowd", 0):
                    raise ValueError("YOLO labels cannot represent COCO crowd annotations")
                x, y, width, height = item["bbox"]
                expected.append([to_model[item["category_id"]], (x + width / 2) / image["width"],
                                 (y + height / 2) / image["height"], width / image["width"],
                                 height / image["height"]])
            if not source.is_file() and expected:
                raise FileNotFoundError(f"missing YOLO labels: {source}")
            text = source.read_text(encoding="utf-8") if source.is_file() else ""
            try:
                cleaned, counts = clean_labels(text, expected, len(to_model))
            except ValueError as exc:
                raise ValueError(f"{source}: {exc}") from exc
            target = derived / "labels" / split / f"{image['id']}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(cleaned, encoding="utf-8")
            summary["label_fingerprints"][str(source)] = hashlib.sha256(text.encode()).hexdigest()
            for key, value in counts.items():
                stats[key] += value
            if any(counts[key] for key in ("clipped_boxes", "dropped_boxes", "duplicate_boxes")):
                summary["modified_files"].append({"source": str(source), "image_id": image["id"],
                                                  "annotation_ids": [a["id"] for a in annotations[image["id"]]],
                                                  **counts})
        summary["splits"][split] = stats
    if dropped:
        write_clean_train(data_root / "train.json", derived / "train.json")
    dataset = {"path": str(derived), "train": "images/train", "val": "images/val", "test": "images/test",
               "nc": len(to_model), "names": [item["name"] for item in report["categories"]]}
    (derived / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    summary["derived_label_fingerprints"] = {
        str(p.relative_to(derived)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((derived / "labels").rglob("*.txt"))}
    return {"validation": report, "label_preparation": summary, "image_map": image_map,
            "category_mapping": {"to_model": to_model, "to_dataset": to_dataset},
            "dropped_train_annotation_ids": dropped, "dataset_yaml": str(derived / "dataset.yaml")}
