"""Validate the course COCO files and their category mapping."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


SPLITS = ("train", "val", "test")
PREPROCESSING_FACTORS = ("max_upscale", "brightness", "contrast", "saturation")


def load_coco(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a COCO object")
    return data


def category_mapping(categories: list[dict]) -> tuple[dict[int, int], dict[int, int]]:
    ids = [category["id"] for category in categories]
    if any(type(value) is not int for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("category IDs must be unique integers")
    ordered = sorted(ids)
    to_model = {category_id: index for index, category_id in enumerate(ordered)}
    return to_model, {index: category_id for category_id, index in to_model.items()}


def dataset_fingerprint(data_root: Path) -> dict[str, str]:
    hashes = {}
    for name in ("train.json", "val.json", "test.json", "dataset.yaml"):
        digest = hashlib.sha256()
        with (data_root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[name] = digest.hexdigest()
    return hashes


def write_clean_train(source: Path, destination: Path) -> list[int]:
    """Drop only annotations with nonpositive bbox size; preserve the source."""
    data = load_coco(source)
    dropped = [item["id"] for item in data["annotations"]
               if isinstance(item.get("bbox"), list) and len(item["bbox"]) == 4
               and all(type(value) in (int, float) for value in item["bbox"])
               and (item["bbox"][2] <= 0 or item["bbox"][3] <= 0)]
    if dropped:
        dropped_ids = set(dropped)
        data["annotations"] = [item for item in data["annotations"] if item["id"] not in dropped_ids]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return dropped


def _yaml_names(path: Path) -> list[str]:
    """Read the simple `names: - class` form of the supplied dataset.yaml."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "names:") + 1
    except StopIteration as exc:
        raise ValueError(f"{path}: missing names list") from exc
    names = []
    for line in lines[start:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.fullmatch(r"\s+-\s+([^#]+?)(?:\s+#.*)?", line)
        if not match:
            break
        names.append(match.group(1).strip().strip("\"'"))
    if not names:
        raise ValueError(f"{path}: empty or unsupported names list")
    return names


def _valid_preprocessing(value: object) -> bool:
    if not isinstance(value, dict) or not isinstance(value.get("method"), str) or not value["method"]:
        return False
    short_side = value.get("min_short_side")
    if type(short_side) is not int or short_side <= 0:
        return False
    for name in PREPROCESSING_FACTORS:
        factor = value.get(name)
        if type(factor) not in (int, float) or not math.isfinite(factor) or factor < 0:
            return False
    return value["max_upscale"] > 0


def validate_dataset(data_root: Path) -> dict:
    data_root = data_root.resolve()
    report = {"data_root": str(data_root), "splits": {}, "categories": [],
              "preprocessing": None, "warnings": [], "errors": []}
    all_files: dict[str, set[str]] = {}
    all_image_ids: dict[str, set[int]] = {}
    preprocessing_by_split: dict[str, dict | None] = {}
    reference_categories = None

    for split in SPLITS:
        data = load_coco(data_root / f"{split}.json")
        errors: list[str] = report["errors"]
        info = data.get("info", {})
        if not isinstance(info, dict):
            errors.append(f"{split}: info must be an object")
        elif "preprocessing" in info:
            if not _valid_preprocessing(info["preprocessing"]):
                errors.append(f"{split}: invalid preprocessing metadata")
            else:
                preprocessing_by_split[split] = info["preprocessing"]
        else:
            preprocessing_by_split[split] = None
        for key in ("images", "annotations", "categories"):
            if not isinstance(data.get(key), list):
                raise ValueError(f"{split}.json: {key} must be a list")
        categories = data["categories"]
        try:
            to_model, _ = category_mapping(categories)
        except (KeyError, ValueError) as exc:
            errors.append(f"{split}: invalid categories: {exc}")
            continue
        try:
            mapping = {item["id"]: item.get("name") for item in categories}
        except (KeyError, TypeError) as exc:
            errors.append(f"{split}: invalid category entry: {exc}")
            continue
        if any(not isinstance(name, str) or not name for name in mapping.values()):
            errors.append(f"{split}: category names must be nonempty strings")
        if reference_categories is None:
            reference_categories = mapping
            report["categories"] = [{"id": key, "name": mapping[key], "model_index": to_model[key]} for key in sorted(mapping)]
        elif mapping != reference_categories:
            errors.append(f"{split}: category ID/name mapping differs from train")

        image_ids = set()
        file_names = set()
        image_sizes = {}
        missing_files = 0
        for image in data["images"]:
            try:
                image_id, file_name = image["id"], image["file_name"]
                width, height = image["width"], image["height"]
                if type(image_id) is not int or not isinstance(file_name, str):
                    raise ValueError("invalid ID or file_name")
                if (type(width) not in (int, float) or type(height) not in (int, float)
                        or not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0):
                    raise ValueError("invalid dimensions")
                if image_id in image_ids or file_name in file_names:
                    raise ValueError("duplicate ID or file_name")
                if Path(file_name).is_absolute() or ".." in Path(file_name).parts:
                    raise ValueError("unsafe file_name")
                image_ids.add(image_id)
                file_names.add(file_name)
                image_sizes[image_id] = (width, height)
                if not (data_root / "images" / file_name).is_file():
                    missing_files += 1
            except (KeyError, ValueError, TypeError) as exc:
                label = image.get("id", "?") if isinstance(image, dict) else "?"
                errors.append(f"{split}: invalid image {label}: {exc}")
        if missing_files:
            errors.append(f"{split}: {missing_files} referenced image files are missing")

        annotation_ids = set()
        outside_boxes = 0
        for annotation in data["annotations"]:
            try:
                annotation_id = annotation["id"]
                image_id = annotation["image_id"]
                category_id = annotation["category_id"]
                bbox = annotation["bbox"]
                if type(annotation_id) is not int or annotation_id in annotation_ids:
                    raise ValueError("duplicate or invalid annotation ID")
                if image_id not in image_ids or category_id not in mapping:
                    raise ValueError("unknown image_id or category_id")
                if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
                    raise ValueError("bbox must contain four finite numbers")
                x, y, width, height = bbox
                if width <= 0 or height <= 0:
                    raise ValueError("bbox width and height must be positive")
                image_width, image_height = image_sizes[image_id]
                if x < 0 or y < 0 or x + width > image_width or y + height > image_height:
                    outside_boxes += 1
                annotation_ids.add(annotation_id)
            except (KeyError, ValueError, TypeError) as exc:
                label = annotation.get("id", "?") if isinstance(annotation, dict) else "?"
                errors.append(f"{split}: invalid annotation {label}: {exc}")
        if split == "test" and data["annotations"]:
            errors.append("test: expected no ground-truth annotations")
        if outside_boxes:
            report["warnings"].append(f"{split}: {outside_boxes} boxes cross an image boundary")
        report["splits"][split] = {
            "images": len(data["images"]), "annotations": len(data["annotations"]),
            "missing_image_files": missing_files, "out_of_bounds_boxes": outside_boxes,
        }
        all_files[split] = file_names
        all_image_ids[split] = image_ids

    if len(preprocessing_by_split) == len(SPLITS):
        values = list(preprocessing_by_split.values())
        if any(value != values[0] for value in values[1:]):
            report["errors"].append("preprocessing metadata differs across splits")
        else:
            report["preprocessing"] = values[0]
    if reference_categories is not None:
        yaml_names = _yaml_names(data_root / "dataset.yaml")
        ordered_names = [reference_categories[key] for key in sorted(reference_categories)]
        if yaml_names != ordered_names:
            report["errors"].append("dataset.yaml names differ from COCO category-ID order")
        yaml_text = (data_root / "dataset.yaml").read_text(encoding="utf-8")
        count_match = re.search(r"(?m)^nc:\s*(\d+)\s*$", yaml_text)
        if not count_match or int(count_match.group(1)) != len(ordered_names):
            report["errors"].append("dataset.yaml nc differs from COCO category count")
    for index, first in enumerate(SPLITS):
        for second in SPLITS[index + 1:]:
            first_names = {Path(name).name for name in all_files.get(first, set())}
            second_names = {Path(name).name for name in all_files.get(second, set())}
            overlap = first_names & second_names
            if overlap:
                report["errors"].append(f"{first}/{second}: {len(overlap)} image filenames overlap")
            shared_ids = all_image_ids.get(first, set()) & all_image_ids.get(second, set())
            if shared_ids:
                report["errors"].append(f"{first}/{second}: {len(shared_ids)} image IDs overlap")
    report["ok"] = not report["errors"]
    return report
