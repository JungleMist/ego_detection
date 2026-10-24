"""Offline image enhancement with matching COCO geometry."""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageEnhance

from .data import SPLITS, dataset_fingerprint, load_coco, validate_dataset
from .runs import timestamp


MIN_SHORT_SIDE = 800
MAX_UPSCALE = 2.0


def _check_factor(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number")


def _output_size(width: int, height: int) -> tuple[int, int]:
    scale = min(MAX_UPSCALE, MIN_SHORT_SIDE / min(width, height))
    if scale <= 1:
        return width, height
    return max(width + 1, round(width * scale)), max(height + 1, round(height * scale))


def _image_path(root: Path, file_name: str) -> Path:
    relative = Path(file_name)
    if relative.is_absolute() or ".." in relative.parts or not file_name:
        raise ValueError(f"unsafe image file_name: {file_name!r}")
    return root / "images" / relative


def _scale_annotation(annotation: dict, sx: float, sy: float) -> dict:
    result = copy.deepcopy(annotation)
    x, y, width, height = result["bbox"]
    result["bbox"] = [x * sx, y * sy, width * sx, height * sy]
    if "area" in result:
        result["area"] *= sx * sy
    segmentation = result.get("segmentation", [])
    if segmentation:
        if not isinstance(segmentation, list):
            raise ValueError(f"annotation {result['id']}: unsupported segmentation format")
        result["segmentation"] = [
            [coordinate * (sx if index % 2 == 0 else sy)
             for index, coordinate in enumerate(polygon)]
            for polygon in segmentation
        ]
    return result


def _save_image(source: Path, destination: Path, expected_size: tuple[int, int],
                output_size: tuple[int, int], brightness: float, contrast: float,
                saturation: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        if image.size != expected_size:
            raise ValueError(f"{source}: decoded size {image.size} differs from COCO {expected_size}")
        if output_size == expected_size and (brightness, contrast, saturation) == (1, 1, 1):
            image.verify()
            shutil.copyfile(source, destination)
            return
        processed = image.convert("RGB")
    if output_size != expected_size:
        processed = processed.resize(output_size, Image.Resampling.LANCZOS)
    if brightness != 1:
        processed = ImageEnhance.Brightness(processed).enhance(brightness)
    if contrast != 1:
        processed = ImageEnhance.Contrast(processed).enhance(contrast)
    if saturation != 1:
        processed = ImageEnhance.Color(processed).enhance(saturation)
    suffix = destination.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        processed.save(destination, format="JPEG", quality=95, subsampling=0)
    elif suffix == ".png":
        processed.save(destination, format="PNG")
    else:
        raise ValueError(f"unsupported image extension: {destination}")


def preprocess_images(source_root: Path, output_root: Path, *, brightness: float = 1.0,
                      contrast: float = 1.0, saturation: float = 1.0) -> dict:
    """Create a new COCO dataset; publish it only after every split validates."""
    for name, value in (("brightness", brightness), ("contrast", contrast),
                        ("saturation", saturation)):
        _check_factor(name, value)
    source_root, output_root = source_root.resolve(), output_root.resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output_root == source_root or source_root in output_root.parents or output_root in source_root.parents:
        raise ValueError("source and output data directories must be separate")
    if output_root.exists():
        raise FileExistsError(f"output directory already exists: {output_root}")

    source_report = validate_dataset(source_root)
    unhandled_errors = [error for error in source_report["errors"]
                        if not re.fullmatch(r"train: invalid annotation \d+: bbox width and height must be positive", error)]
    if unhandled_errors:
        raise ValueError(f"source dataset validation failed: {unhandled_errors[:5]}")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent))
    try:
        preprocessing = {"method": "lanczos", "min_short_side": MIN_SHORT_SIDE,
                         "max_upscale": MAX_UPSCALE, "brightness": brightness,
                         "contrast": contrast, "saturation": saturation}
        split_stats = {}
        for split in SPLITS:
            data = load_coco(source_root / f"{split}.json")
            data.setdefault("info", {})["preprocessing"] = preprocessing.copy()
            dimensions = {}
            changed = 0
            original_pixels = output_pixels = 0
            for image in data["images"]:
                if type(image["width"]) is not int or type(image["height"]) is not int:
                    raise ValueError(f"image {image['id']}: COCO dimensions must be integers")
                original_size = int(image["width"]), int(image["height"])
                target_size = _output_size(*original_size)
                file_name = image["file_name"]
                _save_image(_image_path(source_root, file_name), _image_path(stage, file_name),
                            original_size, target_size, brightness, contrast, saturation)
                image["width"], image["height"] = target_size
                dimensions[image["id"]] = (target_size[0] / original_size[0],
                                           target_size[1] / original_size[1])
                changed += target_size != original_size
                original_pixels += original_size[0] * original_size[1]
                output_pixels += target_size[0] * target_size[1]
            data["annotations"] = [_scale_annotation(annotation, *dimensions[annotation["image_id"]])
                                   for annotation in data["annotations"]]
            (stage / f"{split}.json").write_text(
                json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            split_stats[split] = {"images": len(data["images"]), "upscaled_images": changed,
                                  "original_pixels": original_pixels, "output_pixels": output_pixels}

        yaml_text = (source_root / "dataset.yaml").read_text(encoding="utf-8")
        yaml_text = re.sub(r"(?m)^path:.*$", "path: .", yaml_text)
        (stage / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
        # Normalized xywh labels are invariant under this axis-wise resize.
        # Copy only text labels, leaving Ultralytics caches at their source.
        copied_labels = 0
        if (source_root / "labels").is_dir():
            for label in (source_root / "labels").rglob("*.txt"):
                destination = stage / "labels" / label.relative_to(source_root / "labels")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(label, destination)
                copied_labels += 1
        output_report = validate_dataset(stage)
        if output_report["errors"] != source_report["errors"]:
            raise ValueError(f"processed dataset validation failed: {output_report['errors'][:5]}")
        record = {"source_root": str(source_root), "output_root": str(output_root),
                  "completed_at": timestamp(), **preprocessing,
                  "source_metadata_fingerprint": dataset_fingerprint(source_root),
                  "output_metadata_fingerprint": dataset_fingerprint(stage),
                  "copied_yolo_label_files": copied_labels,
                  "splits": split_stats, "validation_errors": output_report["errors"]}
        (stage / "preprocessing_record.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if output_root.exists():
            raise FileExistsError(f"output directory appeared during processing: {output_root}")
        stage.rename(output_root)
        return record
    except Exception:
        shutil.rmtree(stage)
        raise
