"""Convert YOLO labels into validated, metadata-ordered submission files."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

from PIL import Image

from .data import load_coco
from .submission import export_submission


def convert_label(label_path: Path, image_path: Path) -> list[dict]:
    image_id = int(label_path.stem)
    with Image.open(image_path) as image:
        width, height = image.size
    predictions = []
    for number, line in enumerate(label_path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) not in (5, 6):
            raise ValueError(f"{label_path}:{number}: expected five or six columns")
        category = int(fields[0])
        xc, yc, w, h = map(float, fields[1:5])
        score = float(fields[5]) if len(fields) == 6 else 1.0
        if (category < 0 or not all(math.isfinite(v) for v in (xc, yc, w, h, score))
                or not 0 <= score <= 1 or w <= 0 or h <= 0):
            raise ValueError(f"{label_path}:{number}: invalid category, geometry or score")
        predictions.append({"image_id": image_id, "category_id": category,
                            "bbox": [(xc - w / 2) * width, (yc - h / 2) * height,
                                     w * width, h * height], "score": score})
    return predictions


def organize(labels_dir: Path, images_dir: Path, output: Path, metadata: Path):
    predictions = []
    for image in load_coco(metadata)["images"]:
        label = labels_dir / f"{image['id']}.txt"
        if not label.is_file():
            continue
        path = images_dir / Path(image["file_name"]).name
        with Image.open(path) as actual:
            if actual.size != (image["width"], image["height"]):
                raise ValueError(f"image dimensions disagree with metadata: {path}")
        predictions.extend(convert_label(label, path))
    # The canonical exporter enforces category IDs, duplicate checks, empty rows and order.
    with tempfile.TemporaryDirectory(prefix="ego-label-predictions-") as directory:
        source = Path(directory) / "predictions.json"
        source.write_text(json.dumps(predictions, allow_nan=False))
        return export_submission(metadata, source, output)
