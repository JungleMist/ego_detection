"""Prepare the RF-DETR COCO layout without modifying supplied annotations."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .artifacts import file_sha256, write_json
from .egoobjects_data import COURSE_CATEGORIES
from .yolo26_data import verify_source_image


def prepare_rfdetr_data(data_root: Path, output: Path) -> dict:
    data_root, output = data_root.resolve(), output.resolve()
    if output == data_root or data_root in output.parents:
        raise ValueError("derived data must be outside the source dataset")
    if output.exists():
        raise FileExistsError(f"derived data already exists: {output}")
    categories = [name for _, name in COURSE_CATEGORIES]
    manifest = {"source": str(data_root), "dataset": str(output), "splits": {},
                "test_split_included": False}
    documents = []
    # Validate both splits before creating the destination.
    for split, destination in (("train", "train"), ("val", "valid")):
        source = data_root / f"{split}.json"
        fingerprint = file_sha256(source)
        original = json.loads(source.read_text())
        data = copy.deepcopy(original)
        if sorted(data["categories"], key=lambda c: c["id"]) != [
                {"id": i, "name": name} for i, name in enumerate(categories)]:
            raise ValueError("RF-DETR requires the course category order")
        images = {image["id"]: image for image in data["images"]}
        if len(images) != len(data["images"]):
            raise ValueError("duplicate image ID")
        filenames, links = set(), []
        images_root = (data_root / "images").resolve()
        for image in data["images"]:
            path = (images_root / image["file_name"]).resolve()
            if images_root not in path.parents or not path.is_file():
                raise ValueError(f"missing or unsafe source image: {image['file_name']}")
            if path.name in filenames:
                raise ValueError(f"duplicate image filename: {path.name}")
            if any(type(image[k]) is not int or image[k] <= 0 for k in ("width", "height")):
                raise ValueError("image dimensions must be positive integers")
            verify_source_image(path, image["width"], image["height"])
            filenames.add(path.name)
            links.append(path)
            image["file_name"] = path.name
        retained, dropped, clipped, annotation_ids = [], [], [], set()
        for annotation in data["annotations"]:
            if annotation["id"] in annotation_ids:
                raise ValueError("duplicate annotation ID")
            annotation_ids.add(annotation["id"])
            if annotation["image_id"] not in images or annotation["category_id"] not in range(10):
                raise ValueError("unknown image or category in annotation")
            bbox = annotation["bbox"]
            if (not isinstance(bbox, list) or len(bbox) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)):
                raise ValueError("annotation bbox must contain four finite numbers")
            x, y, w, h = bbox
            image = images[annotation["image_id"]]
            if split == "train":
                x1, y1 = max(0., min(image["width"], x)), max(0., min(image["height"], y))
                x2, y2 = max(0., min(image["width"], x + w)), max(0., min(image["height"], y + h))
                box = [x1, y1, max(0., x2 - x1), max(0., y2 - y1)]
                if box[2] <= 0 or box[3] <= 0:
                    dropped.append(annotation["id"])
                    continue
                if any(abs(a - b) > 1e-8 for a, b in zip(box, bbox)):
                    clipped.append(annotation["id"])
                if x < 0 or y < 0 or x + w > image["width"] or y + h > image["height"]:
                    annotation["bbox"] = box
                    annotation["area"] = box[2] * box[3]
                annotation.setdefault("iscrowd", 0)
            retained.append(annotation)
        data["annotations"] = retained
        data.setdefault("info", {})
        if split == "val" and data["annotations"] != original["annotations"]:
            raise ValueError("validation annotations changed")
        documents.append((split, destination, source, fingerprint, data, links, {
            "images": len(images), "source_boxes": len(original["annotations"]),
            "retained_boxes": len(retained), "dropped_annotation_ids": dropped,
            "clipped_box_count": len(clipped), "clipped_annotation_ids": clipped,
            "category_id_to_label": {str(i): i for i in range(10)}}))
    output.mkdir(parents=True, exist_ok=False)
    for split, destination, source, fingerprint, data, links, record in documents:
        if file_sha256(source) != fingerprint:
            raise ValueError(f"source annotations changed during preparation: {source}")
        folder = output / destination
        folder.mkdir()
        for path in links:
            (folder / path.name).symlink_to(path)
        target = folder / "_annotations.coco.json"
        write_json(target, data, compact=True)
        manifest["splits"][split] = dict(record, source_annotation=str(source),
            source_sha256=fingerprint, derived_annotation=str(target),
            derived_sha256=file_sha256(target))
    write_json(output / "data_manifest.json", manifest)
    return manifest
