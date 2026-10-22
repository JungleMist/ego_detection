"""Auditable course-label review and train-only derived datasets."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import tempfile

from .data import dataset_fingerprint, load_coco, validate_dataset


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def box_iou(a, b) -> float:
    x, y, w, h = a
    xx, yy, ww, hh = b
    intersection = max(0, min(x + w, xx + ww) - max(x, xx)) * max(0, min(y + h, yy + hh) - max(y, yy))
    union = w * h + ww * hh - intersection
    return intersection / union if union > 0 else 0.0


def label_digest(data_root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((data_root / "labels").rglob("*.txt")):
        digest.update(str(path.relative_to(data_root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def audit_annotations(data_root: Path, raw_train: Path | None = None) -> dict:
    """Return candidates, never infer annotation correctness from geometry alone."""
    result = {"fingerprints": dataset_fingerprint(data_root), "source_labels_digest": label_digest(data_root),
              "splits": {}, "issues": []}
    instances = defaultdict(list)
    for split in ("train", "val"):
        data = load_coco(data_root / f"{split}.json")
        images = {image["id"]: image for image in data["images"]}
        annotations = defaultdict(list)
        mapping = defaultdict(set)
        for annotation in data["annotations"]:
            annotations[annotation["image_id"]].append(annotation)
            mapping[annotation["category_id"]].add(annotation.get("_category_id"))
            if annotation.get("instance_id") is not None:
                instances[annotation["instance_id"]].append((split, annotation))
        if any(len(ids) != 1 or None in ids for ids in mapping.values()):
            raise ValueError("course classes need an unambiguous original-category mapping")
        raw_to_course = {next(iter(ids)): category for category, ids in mapping.items()}
        category_mapping = [{"course_id": category["id"], "name": category["name"],
                             "original_id": next(iter(mapping[category["id"]]))}
                            for category in sorted(data["categories"], key=lambda item: item["id"])]
        if "category_mapping" in result and category_mapping != result["category_mapping"]:
            raise ValueError("train/val original category mappings differ")
        result["category_mapping"] = category_mapping
        counters = Counter()
        for image_id, image in images.items():
            rows = annotations[image_id]
            positives = {a["category_id"] for a in rows}
            negatives = {raw_to_course[c] for c in image.get("neg_category_ids", []) if c in raw_to_course}
            counters["unknown_image_class_pairs"] += len(data["categories"]) - len(positives | negatives)
            for category in sorted(positives & negatives):
                result["issues"].append({"split": split, "image_id": image_id, "category_id": category,
                                          "type": "positive_negative_conflict", "priority": 0.8})
                counters["positive_negative_conflicts"] += 1
            for annotation in rows:
                x, y, w, h = annotation["bbox"]
                issue = {"split": split, "image_id": image_id, "category_id": annotation["category_id"],
                         "annotation_id": annotation["id"], "bbox": annotation["bbox"]}
                if w <= 0 or h <= 0:
                    counters["degenerate_boxes"] += 1
                    result["issues"].append({**issue, "type": "existing_pipeline_degenerate_cleanup", "priority": 1.0})
                elif x < 0 or y < 0 or x + w > image["width"] or y + h > image["height"]:
                    counters["boundary_boxes"] += 1
                    visible = max(0, min(x + w, image["width"]) - max(x, 0)) * max(
                        0, min(y + h, image["height"]) - max(y, 0))
                    if visible == 0:
                        counters["existing_pipeline_empty_clip_boxes"] += 1
                    result["issues"].append({**issue, "type": "boundary_box", "priority": 1 - visible / (w*h),
                                              "ideal_clipped_iou": visible / (w*h)})
            for index, first in enumerate(rows):
                for second in rows[index + 1:]:
                    iou = box_iou(first["bbox"], second["bbox"])
                    if iou >= 0.9:
                        counters["high_overlap_pairs"] += 1
                        result["issues"].append({"split": split, "image_id": image_id,
                            "category_id": first["category_id"], "annotation_id": first["id"],
                            "other_annotation_id": second["id"], "bbox": first["bbox"],
                            "type": "same_class_overlap" if first["category_id"] == second["category_id"] else "cross_class_overlap",
                            "iou": iou, "priority": 1.6 + iou / 10})
            label = data_root / "labels" / Path(image["file_name"]).with_suffix(".txt")
            actual = [[float(v) for v in line.split()] for line in label.read_text().splitlines() if line.strip()]
            expected = [[a["category_id"], (a["bbox"][0] + a["bbox"][2]/2)/image["width"],
                         (a["bbox"][1] + a["bbox"][3]/2)/image["height"],
                         a["bbox"][2]/image["width"], a["bbox"][3]/image["height"]] for a in rows]
            remaining = list(actual)
            for row in expected:
                match = next((i for i, other in enumerate(remaining) if len(other) == 5
                              and other[0] == row[0] and max(abs(a-b) for a,b in zip(row[1:],other[1:])) <= 1e-6), None)
                if match is None:
                    counters["coco_yolo_mismatched_images"] += 1
                    break
                remaining.pop(match)
            else:
                if remaining:
                    counters["coco_yolo_mismatched_images"] += 1
        result["splits"][split] = {"images": len(images), "annotations": len(data["annotations"]),
                                    "image_class_pairs": len(images)*len(data["categories"]),
                                    "groups": len({i["group_id"] for i in images.values()}),
                                    "counts": dict(counters)}
    for instance, rows in instances.items():
        if len({a["category_id"] for _, a in rows}) > 1:
            for split, annotation in rows:
                result["issues"].append({"split": split, "image_id": annotation["image_id"],
                    "category_id": annotation["category_id"], "annotation_id": annotation["id"],
                    "bbox": annotation["bbox"], "instance_id": instance,
                    "type": "instance_category_inconsistency", "priority": 1.0})
    if raw_train is not None:
        original = load_coco(raw_train)
        lookup = {a["id"]: a for a in original["annotations"]}
        image_lookup = {i["id"]: i for i in original["images"]}
        comparison = Counter()
        examples = []
        for split in ("train", "val"):
            course = load_coco(data_root / f"{split}.json")
            for image in course["images"]:
                source_image = image_lookup.get(image["id"])
                keys = ("width", "height", "group_id", "video_id", "frame_id", "neg_category_ids")
                comparison["images_matched" if source_image and all(image.get(k)==source_image.get(k) for k in keys)
                           else "images_different"] += 1
            for annotation in course["annotations"]:
                source = lookup.get(annotation["id"])
                if source is None:
                    comparison["missing_annotation_id"] += 1
                    continue
                differences = [key for key in ("image_id", "bbox", "area", "instance_id")
                               if annotation.get(key) != source.get(key)]
                if annotation["_category_id"] != source.get("_category_id", source.get("category_id")):
                    differences.append("original_category")
                comparison["matched" if not differences else "different"] += 1
                if differences and len(examples) < 30:
                    examples.append({"split": split, "annotation_id": annotation["id"], "differences": differences})
        result["raw_source_correspondence"] = {"source": str(raw_train),
            "sha256": hashlib.sha256(raw_train.read_bytes()).hexdigest(), "counts": dict(comparison), "examples": examples}
    train, val = [load_coco(data_root / f"{s}.json") for s in ("train", "val")]
    result["split_overlap"] = {
        "image_ids": len({i["id"] for i in train["images"]} & {i["id"] for i in val["images"]}),
        "capture_groups": len({i["group_id"] for i in train["images"]} & {i["group_id"] for i in val["images"]}),
        "instances": len({a.get("instance_id") for a in train["annotations"]} & {a.get("instance_id") for a in val["annotations"]})}
    return result


def error_candidates(metadata: Path, predictions: Path, split: str, source: str) -> dict:
    """Use COCO's one-to-one matches; classify unmatched predictions diagnostically."""
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = load_coco(metadata)
    data["annotations"] = [a for a in data["annotations"] if a["bbox"][2] > 0 and a["bbox"][3] > 0]
    items = json.loads(predictions.read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = data; gt.createIndex()
        if items:
            dt = gt.loadRes(items)
        else:
            dt = COCO()
            dt.dataset = {"images": copy.deepcopy(data["images"]),
                          "categories": copy.deepcopy(data["categories"]), "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    events = []
    by_image = defaultdict(list)
    for annotation in data["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    for record in evaluator.evalImgs:
        if record is None or record["aRng"] != evaluator.params.areaRng[0]:
            continue
        for index, detection_id in enumerate(record["dtIds"]):
            detection = dt.anns[detection_id]
            if record["dtIgnore"][0, index] or detection["score"] < 0.5 or record["dtMatches"][0, index]:
                continue
            nearby = sorted(((box_iou(detection["bbox"], a["bbox"]), a) for a in by_image[detection["image_id"]]),
                            key=lambda pair: pair[0], reverse=True)
            best_iou, nearest = nearby[0] if nearby else (0, None)
            kind = "background_or_unannotated"
            if nearest and best_iou >= .5:
                kind = "duplicate_prediction" if nearest["category_id"] == detection["category_id"] else "class_confusion"
            elif best_iou >= .1:
                kind = "unmatched_localization"
            events.append({"split": split, "source": source, "image_id": detection["image_id"],
                "category_id": detection["category_id"], "bbox": detection["bbox"], "score": detection["score"],
                "nearest_annotation_id": nearest["id"] if nearest else None,
                "nearest_iou": best_iou, "type": kind, "priority": detection["score"] + .25})
        for index, annotation_id in enumerate(record["gtIds"]):
            if record["gtIgnore"][index]:
                continue
            annotation = gt.anns[annotation_id]
            matched = record["gtMatches"][0, index]
            detection = dt.anns[int(matched)] if matched else None
            if detection is None or detection["score"] < .25:
                kind, priority = "miss_or_low_confidence", 1.1
            elif not record["gtMatches"][8, index]:
                kind, priority = "localization_below_090", 1 - box_iou(annotation["bbox"], detection["bbox"])
            else:
                continue
            events.append({"split": split, "source": source, "image_id": annotation["image_id"],
                "category_id": annotation["category_id"], "annotation_id": annotation_id,
                "bbox": annotation["bbox"], "type": kind, "priority": priority,
                "prediction_bbox": detection["bbox"] if detection else None})
    return {"source": source, "split": split, "metadata": str(metadata.resolve()),
            "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
            "predictions": str(predictions.resolve()),
            "matching": "COCOeval bbox one-to-one, IoU 0.50 for unmatched and 0.90 for localization candidates",
            "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
            "metrics": {k: float(v) for k,v in zip(("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"), evaluator.stats)},
            "events": events, "event_counts": dict(Counter(e["type"] for e in events)),
            "train_predictions_are_in_sample": split == "train"}


def select_review_images(data_root: Path, events: list[dict], train_limit=140, val_limit=60) -> list[dict]:
    """Deterministic, image-deduplicated quota with a shared capture-group cap."""
    counts, result = Counter(), []
    # Freeze validation review rows while the optional training prediction job runs.
    for split, limit in (("val", val_limit), ("train", train_limit)):
        data = load_coco(data_root / f"{split}.json")
        images = {i["id"]: i for i in data["images"]}
        grouped = defaultdict(list)
        for event in events:
            if event["split"] == split:
                grouped[event["image_id"]].append(event)
        ranked = sorted(grouped, key=lambda i: (-max(e["priority"] for e in grouped[i]), i))
        selected = set()
        weak_quota = round(limit * .7)
        for weak_only, quota in ((True, weak_quota), (False, limit)):
            ordered = ranked if weak_only else [i for i in ranked if any(e["category_id"] not in {1,3,4}
                                                                       for e in grouped[i])] + ranked
            for image_id in ordered:
                if len(selected) >= quota:
                    break
                image = images[image_id]
                cases = sorted(grouped[image_id], key=lambda e: -e["priority"])
                weak = [e for e in cases if e["category_id"] in {1,3,4}]
                if image_id in selected or counts[str(image["group_id"])] >= 2 or (weak_only and not weak):
                    continue
                selected.add(image_id); counts[str(image["group_id"])]+=1
                others = [e for e in cases if e["category_id"] not in {1,3,4}]
                lead = weak[0] if weak_only else (others[0] if others else cases[0])
                result.append({"review_id": f"{split}_{image_id}", "split": split, "image_id": image_id,
                    "group_id": image["group_id"], "file_name": image["file_name"], "focus_category": lead["category_id"],
                    "lead": lead, "cases": cases[:8], "status": "pending", "reason": ""})
    return result


def sampling_pairs(data: dict, reviews: list[dict], seed=3407) -> list[dict]:
    """Hard/random duplicates have the same (capture group, focus class) strata."""
    images = {i["id"]: i for i in data["images"]}
    classes = defaultdict(set)
    for annotation in data["annotations"]:
        classes[annotation["image_id"]].add(annotation["category_id"])
    eligible = sorted({r["image_id"]: r for r in reviews if r["split"] == "train" and r["status"] == "verified_hard"}.values(),
                      key=lambda r: r["image_id"])
    if any(r["image_id"] not in images for r in eligible):
        raise ValueError("hard examples must be original training images")
    rng, selected, pairs = random.Random(seed), set(), []
    hard_ids = {r["image_id"] for r in eligible}
    for review in eligible[:len(images)//10]:
        image = images[review["image_id"]]
        alternatives = sorted(i for i, item in images.items() if item["group_id"] == image["group_id"]
                              and review["focus_category"] in classes[i] and i not in hard_ids and i not in selected)
        if not alternatives:
            continue
        control = rng.choice(alternatives); selected.add(control)
        pairs.append({"hard_image_id": image["id"], "random_image_id": control,
                      "group_id": image["group_id"], "focus_category": review["focus_category"]})
    return pairs


def build_derived_dataset(source_root: Path, output_root: Path, review_manifest: dict, mode: str) -> dict:
    """Publish a validated full course-layout dataset, applying approved train edits only."""
    if mode not in {"baseline", "labels", "hard", "random"}:
        raise ValueError("unknown governance mode")
    source_root, output_root = source_root.resolve(), output_root.resolve()
    if output_root == source_root or source_root in output_root.parents or output_root in source_root.parents:
        raise ValueError("derived data must be outside the source dataset")
    if output_root.exists():
        raise FileExistsError(output_root)
    fingerprints = dataset_fingerprint(source_root)
    if fingerprints != review_manifest["source_fingerprints"]:
        raise ValueError("review manifest source fingerprints do not match")
    originals = {split: load_coco(source_root / f"{split}.json") for split in ("train", "val", "test")}
    train = copy.deepcopy(originals["train"])
    images = {i["id"]: i for i in train["images"]}
    annotations = {a["id"]: a for a in train["annotations"]}
    next_annotation = max(a["id"] for d in originals.values() for a in d["annotations"]) + 1
    applied = []
    for correction in review_manifest.get("corrections", []):
        if correction.get("status") != "approved":
            continue
        if correction["split"] != "train" or correction["image_id"] not in images:
            raise ValueError("only original training annotations can be corrected")
        if not correction.get("reason") or not correction.get("evidence"):
            raise ValueError("approved changes require a reason and visual evidence")
        if mode != "labels":
            continue
        annotation_id = correction.get("annotation_id")
        before = annotations.get(annotation_id)
        if before != correction.get("before") or (before and before["image_id"] != correction["image_id"]):
            raise ValueError("correction before-state differs from source")
        operation = correction["operation"]
        if operation in {"replace", "delete"} and before is None:
            raise ValueError("correction references a missing annotation")
        if operation == "delete":
            del annotations[annotation_id]
        elif operation in {"add", "replace"}:
            after = copy.deepcopy(correction["after"])
            if operation == "add":
                if before is not None:
                    raise ValueError("add must not replace an existing annotation")
                after["id"] = next_annotation; next_annotation += 1
            else:
                after["id"] = annotation_id
            after["image_id"] = correction["image_id"]
            bbox = after.get("bbox")
            if (not isinstance(bbox, list) or len(bbox) != 4 or
                    any(type(v) not in (int,float) or not math.isfinite(v) for v in bbox) or bbox[2] <= 0 or bbox[3] <= 0):
                raise ValueError("corrected boxes require finite positive geometry")
            if type(after.get("category_id")) is not int or after["category_id"] not in {c["id"] for c in train["categories"]}:
                raise ValueError("corrected annotation has an invalid category")
            after["area"] = bbox[2] * bbox[3]
            after.setdefault("iscrowd", 0)
            after["_category_id"] = next(a["_category_id"] for a in train["annotations"]
                                         if a["category_id"] == after["category_id"])
            annotations[after["id"]] = after
        else:
            raise ValueError("unsupported correction operation")
        applied.append({**correction, "resolved_annotation_id": annotation_id if operation == "delete" else after["id"],
                        "after": None if operation == "delete" else copy.deepcopy(after)})
    removed = [a["id"] for a in annotations.values() if a["bbox"][2] <= 0 or a["bbox"][3] <= 0]
    train["annotations"] = [a for a in annotations.values() if a["id"] not in removed]
    pairs = sampling_pairs(originals["train"], review_manifest.get("reviews", []))
    repeat_sources = [p[f'{mode}_image_id'] for p in pairs] if mode in {"hard", "random"} else []
    next_image = max(i["id"] for d in originals.values() for i in d["images"]) + 1
    next_annotation = max(next_annotation, max(a["id"] for a in train["annotations"]) + 1)
    by_image = defaultdict(list)
    for a in train["annotations"]:
        by_image[a["image_id"]].append(a)
    lineage = []
    for original_id in repeat_sources:
        image = copy.deepcopy(images[original_id]); image["id"] = next_image; next_image += 1
        image["file_name"] = f'train/repeat_{image["id"]}{Path(image["file_name"]).suffix}'
        train["images"].append(image)
        lineage.append({"image_id": image["id"], "source_image_id": original_id,
                        "file_name": image["file_name"], "source_file_name": images[original_id]["file_name"]})
        for original in by_image[original_id]:
            annotation = copy.deepcopy(original)
            annotation.update(id=next_annotation, image_id=image["id"]); next_annotation += 1
            train["annotations"].append(annotation)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{output_root.name}-', dir=output_root.parent))
    try:
        (temporary / "images/train").mkdir(parents=True)
        (temporary / "labels/train").mkdir(parents=True)
        for split in ("val", "test"):
            shutil.copyfile(source_root / f"{split}.json", temporary / f"{split}.json")
            (temporary / f"images/{split}").symlink_to(source_root / f"images/{split}", target_is_directory=True)
        (temporary / "labels/val").symlink_to(source_root / "labels/val", target_is_directory=True)
        write_json(temporary / "train.json", train)
        paths = {image["file_name"]: image["file_name"] for image in originals["train"]["images"]}
        paths.update({item["file_name"]: item["source_file_name"] for item in lineage})
        labels = defaultdict(list)
        for a in train["annotations"]:
            labels[a["image_id"]].append(a)
        for image in train["images"]:
            destination = temporary / "images" / image["file_name"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.symlink_to(source_root / "images" / paths[image["file_name"]])
            lines = []
            for a in labels[image["id"]]:
                x,y,w,h = a["bbox"]
                lines.append(f'{a["category_id"]} ' + ' '.join(f'{v:.10f}' for v in
                    ((x+w/2)/image["width"], (y+h/2)/image["height"], w/image["width"], h/image["height"])))
            label = temporary / "labels" / Path(image["file_name"]).with_suffix(".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text('\n'.join(lines)+ ('\n' if lines else ''))
        names = '\n'.join('  - '+c['name'] for c in sorted(train['categories'], key=lambda c:c['id']))
        (temporary / "dataset.yaml").write_text(f'names:\n{names}\nnc: {len(train["categories"])}\npath: {output_root}\n'
                                              'train: images/train\nval: images/val\ntest: images/test\n')
        validation = validate_dataset(temporary)
        if not validation["ok"]:
            raise ValueError(f'derived data validation failed: {validation["errors"][:5]}')
        if dataset_fingerprint(source_root) != fingerprints:
            raise ValueError("source changed while building derived data")
        result = {"mode": mode, "source_fingerprints": fingerprints, "applied_corrections": applied,
                  "existing_pipeline_cleanup_ids": removed, "lineage": lineage, "sampling_pairs": pairs,
                  "validation": validation, "train_images": len(train["images"]),
                  "val_test_bytes_preserved": all((temporary/f'{s}.json').read_bytes() == (source_root/f'{s}.json').read_bytes()
                                                 for s in ("val", "test"))}
        write_json(temporary / "governance_record.json", result)
        temporary.rename(output_root)
        result["validation"]["data_root"] = str(output_root)
        result["fingerprints"] = dataset_fingerprint(output_root)
        write_json(output_root / "governance_record.json", result)
        return result
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
