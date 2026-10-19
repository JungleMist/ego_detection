"""Derive the course ten-class detection task from original EgoObjects JSON."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .data import load_coco
from .yolo26_data import verify_source_image


COURSE_CATEGORIES = (
    (413, "pillow"), (72, "box"), (64, "book"), (67, "bottle"), (118, "chair"),
    (359, "mug"), (184, "door"), (493, "shelf"), (419, "plate"), (516, "sofa"),
)
SOURCE_FILES = {name: f"data/EgoObjectsV1_unified_{name}.json"
                for name in ("train", "eval", "metadata")}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def prepare_egoobjects_data(data_root: Path, run_dir: Path) -> dict:
    """Validate raw metadata, then publish cleaned COCO/YOLO copies and image links.

    Only positive images for the ten course classes are retained. Official eval
    val/test membership is preserved, including test ground truth. Source files
    are never opened for writing, and image verification precedes linking.
    """
    import yaml

    data_root, run_dir = data_root.resolve(), run_dir.resolve()
    if run_dir == data_root or data_root in run_dir.parents:
        raise ValueError("run directory must be outside the source dataset")
    derived = run_dir / "derived_data"
    if derived.exists():
        raise FileExistsError(f"derived data already exists: {derived}")
    fingerprints = {name: file_sha256(data_root / name) for name in SOURCE_FILES.values()}
    metadata = load_coco(data_root / SOURCE_FILES["metadata"])
    categories = metadata.get("categories")
    if not isinstance(categories, list) or any(not isinstance(c, dict) for c in categories):
        raise ValueError("metadata.categories must be a list of objects")
    category_names = {}
    for category in categories:
        category_id, name = category.get("id"), category.get("name")
        if type(category_id) is not int or category_id in category_names or not isinstance(name, str) or not name:
            raise ValueError("invalid or duplicate metadata category")
        category_names[category_id] = name
    for category_id, name in COURSE_CATEGORIES:
        if category_names.get(category_id) != name:
            raise ValueError(f"course category mismatch for {category_id}: expected {name}")
    raw_to_model = {category_id: index for index, (category_id, _) in enumerate(COURSE_CATEGORIES)}
    model_categories = [{"id": index, "name": name}
                        for index, (_, name) in enumerate(COURSE_CATEGORIES)]
    splits = {split: {"images": [], "annotations": [], "categories": model_categories,
                      "info": {"source": "EgoObjectsV1", "task": "course10",
                               "supervision": "egoobjects-federated-v1"}}
              for split in ("train", "val", "test")}
    stats = {split: {key: 0 for key in ("source_images", "source_annotations", "images", "source_boxes",
                                      "clipped_boxes", "dropped_boxes", "duplicate_boxes",
                                      "retained_boxes", "category_id_fallbacks", "excluded_images")}
             for split in splits}
    images, filenames, annotation_ids = {}, set(), set()
    groups = {split: set() for split in splits}
    changes, dropped_train = [], []
    images_root = (data_root / "images").resolve()
    seen_boxes = set()
    for source_split in ("train", "eval"):
        document = load_coco(data_root / SOURCE_FILES[source_split])
        if any(not isinstance(document.get(key), list) for key in ("images", "annotations")):
            raise ValueError(f"{source_split}: images and annotations must be lists")
        document_images = set()
        for image in document["images"]:
            if not isinstance(image, dict):
                raise ValueError("image must be an object")
            image_id = image.get("id")
            split = "train" if source_split == "train" else image.get("subset")
            if split not in splits or (source_split == "eval" and split == "train"):
                raise ValueError(f"invalid eval subset: {split}")
            if type(image_id) is not int or image_id in images:
                raise ValueError(f"duplicate or invalid image ID across splits: {image_id}")
            url = image.get("url")
            if not isinstance(url, str) or not url or Path(url).is_absolute() or ".." in Path(url).parts:
                raise ValueError(f"unsafe image url: {url}")
            source = (images_root / url).resolve()
            if images_root not in source.parents:
                raise ValueError(f"unsafe image path: {url}")
            if source.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
                raise ValueError(f"unsupported image extension: {url}")
            if source in filenames:
                raise ValueError(f"image file overlaps splits or is duplicated: {url}")
            if not source.is_file():
                raise FileNotFoundError(f"missing source image: {source}")
            if any(type(image.get(k)) is not int or image[k] <= 0 for k in ("width", "height")):
                raise ValueError(f"invalid image dimensions: {image_id}")
            images[image_id] = (image, split, source)
            document_images.add(image_id)
            filenames.add(source)
            stats[split]["source_images"] += 1
            if image.get("group_id") is not None:
                groups[split].add(image["group_id"])
        for annotation in document["annotations"]:
            if not isinstance(annotation, dict):
                raise ValueError("annotation must be an object")
            annotation_id, image_id = annotation.get("id"), annotation.get("image_id")
            if type(annotation_id) is not int or annotation_id in annotation_ids:
                raise ValueError(f"duplicate or invalid annotation ID: {annotation_id}")
            annotation_ids.add(annotation_id)
            if type(image_id) is not int or image_id not in document_images:
                raise ValueError(f"unknown annotation image_id: {image_id}")
            image, split, _ = images[image_id]
            stats[split]["source_annotations"] += 1
            category_id = annotation.get("category_id", annotation.get("_category_id"))
            if type(category_id) is not int or category_id not in category_names:
                raise ValueError(f"unknown annotation category_id: {category_id}")
            bbox = annotation.get("bbox")
            if (not isinstance(bbox, list) or len(bbox) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox)):
                raise ValueError(f"annotation {annotation_id}: bbox must contain four finite numbers")
            if category_id not in raw_to_model:
                continue
            if annotation.get("iscrowd", 0):
                raise ValueError("YOLO labels cannot represent crowd annotations")
            stats[split]["source_boxes"] += 1
            stats[split]["category_id_fallbacks"] += int("category_id" not in annotation)
            x, y, width, height = bbox
            corners = [x, y, x + width, y + height]
            clipped = [min(image["width"], max(0.0, corners[0])),
                       min(image["height"], max(0.0, corners[1])),
                       min(image["width"], max(0.0, corners[2])),
                       min(image["height"], max(0.0, corners[3]))]
            x1, y1, x2, y2 = clipped
            reason = None
            if width <= 0 or height <= 0 or x2 <= x1 or y2 <= y1:
                reason = "dropped_boxes"
                if split == "train":
                    dropped_train.append(annotation_id)
            elif (image_id, category_id, *clipped) in seen_boxes:
                reason = "duplicate_boxes"
            else:
                seen_boxes.add((image_id, category_id, *clipped))
                if clipped != corners:
                    reason = "clipped_boxes"
                splits[split]["annotations"].append({
                    "id": annotation_id, "image_id": image_id, "category_id": raw_to_model[category_id],
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
                stats[split]["retained_boxes"] += 1
            if reason:
                stats[split][reason] += 1
                changes.append({"split": split, "annotation_id": annotation_id, "image_id": image_id,
                                "reason": reason, "source_bbox": bbox,
                                "clipped_bbox": [x1, y1, x2 - x1, y2 - y1]})

    image_map, label_hashes = {}, {}
    derived.mkdir(parents=True)
    for split, coco in splits.items():
        by_image = defaultdict(list)
        for annotation in coco["annotations"]:
            by_image[annotation["image_id"]].append(annotation)
        if not by_image:
            raise ValueError(f"{split}: no positive images for course10 after cleaning")
        for folder in (derived / "images" / split, derived / "labels" / split):
            folder.mkdir(parents=True)
        for image_id in sorted(by_image):
            image, _, source = images[image_id]
            verify_source_image(source, image["width"], image["height"])
            relative = Path(split) / f"{image_id}{source.suffix}"
            destination = derived / "images" / relative
            destination.symlink_to(source)
            image_map[str(destination)] = {"image_id": image_id, "split": split, "source": str(source),
                                           "source_url": image["url"], "group_id": image.get("group_id")}
            # Preserve annotation coverage: absence of a target box is not a verified negative.
            negative = image.get("neg_category_ids", [])
            non_exhaustive = image.get("not_exhaustive_category_ids", [])
            for field, values in (("neg_category_ids", negative),
                                  ("not_exhaustive_category_ids", non_exhaustive)):
                if not isinstance(values, list) or any(type(value) is not int for value in values):
                    raise ValueError(f"image {image_id}: invalid {field}")
            coco["images"].append({"id": image_id, "file_name": relative.as_posix(),
                                   "width": image["width"], "height": image["height"],
                                   "neg_category_ids": sorted({raw_to_model[x] for x in negative if x in raw_to_model}),
                                   "not_exhaustive_category_ids": sorted(
                                       {raw_to_model[x] for x in non_exhaustive if x in raw_to_model})})
            rows = []
            for annotation in by_image[image_id]:
                x, y, w, h = annotation["bbox"]
                values = ((x + w / 2) / image["width"], (y + h / 2) / image["height"],
                          w / image["width"], h / image["height"])
                rows.append(f"{annotation['category_id']} " + " ".join(f"{v:.16g}" for v in values))
            text = "\n".join(rows) + "\n"
            label = derived / "labels" / split / f"{image_id}.txt"
            label.write_text(text, encoding="utf-8")
            label_hashes[str(label.relative_to(derived))] = hashlib.sha256(text.encode()).hexdigest()
        _write_json(derived / f"{split}.json", coco)
        stats[split]["images"] = len(coco["images"])
        stats[split]["excluded_images"] = stats[split]["source_images"] - stats[split]["images"]
        print(f"EgoObjects {split}: verified {len(coco['images'])} images, "
              f"retained {len(coco['annotations'])} boxes", flush=True)
    dataset = {"path": str(derived), "train": "images/train", "val": "images/val", "test": "images/test",
               "nc": 10, "names": [name for _, name in COURSE_CATEGORIES]}
    (derived / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    if fingerprints != {name: file_sha256(data_root / name) for name in SOURCE_FILES.values()}:
        raise ValueError("source metadata changed during preparation")
    overlaps = {f"{a}/{b}": len(groups[a] & groups[b])
                for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    report = {"data_root": str(data_root), "splits": stats, "categories": model_categories,
              "preprocessing": None, "ok": True, "errors": [],
              "group_overlap_counts": overlaps,
              "warnings": [f"{pair}: {count} source groups overlap; official subsets preserved"
                           for pair, count in overlaps.items() if count]}
    return {"validation": report, "data_root": str(derived),
            "source_train": str(data_root / SOURCE_FILES["train"]),
            "source_fingerprints": fingerprints,
            "label_preparation": {"source_root": str(data_root), "splits": stats,
                                  "modified_annotations": changes,
                                  "derived_label_fingerprints": label_hashes},
            "image_map": image_map,
            "category_mapping": {"to_model": {i: i for i in range(10)},
                                 "to_dataset": {i: i for i in range(10)},
                                 "raw_to_model": raw_to_model,
                                 "model_to_raw": {v: k for k, v in raw_to_model.items()}},
            "dropped_train_annotation_ids": dropped_train,
            "dataset_yaml": str(derived / "dataset.yaml")}
