"""Audit the three distinct 2026-10-08 YOLO runs against their saved COCO data."""

import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/20261008/analysis"
RUNS = {
    "base960": ROOT / "outputs/20261008/yolo26x_50e_960p/202610081313",
    "p2_960": ROOT / "outputs/20261008/yolo26x_50e_960p_p2/202610082103",
    "p2_640": ROOT / "outputs/20261008/yolo26x_50e_640p_p2/202610082115",
}
CONF = 0.5


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    values = sorted(values)
    if not values:
        return (None, None, None)
    return (values[0], statistics.median(values), values[-1])


def pearson(xs, ys):
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    den = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return sum(x * y for x, y in zip(dx, dy)) / den if den else None


def ranks(values):
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    for start, index in enumerate(ordered):
        if start and values[index] == values[ordered[start - 1]]:
            continue
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[index]:
            end += 1
        for position in range(start, end):
            result[ordered[position]] = (start + 1 + end) / 2
    return result


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def size_of(annotation):
    area = annotation["area"]
    return "small" if area < 1024 else "medium" if area < 9216 else "large"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {split: json.loads((ROOT / f"resource/data/{split}.json").read_text())
                for split in ("train", "val")}
    names = {category["id"]: category["name"] for category in datasets["val"]["categories"]}
    images = {image["id"]: image for image in datasets["val"]["images"]}
    gt_by_image = defaultdict(list)
    for annotation in datasets["val"]["annotations"]:
        gt_by_image[annotation["image_id"]].append(annotation)

    class_stats = {}
    image_rows = []
    box_rows = []
    dimension_stats = {}
    for split, dataset in datasets.items():
        split_images = {image["id"]: image for image in dataset["images"]}
        counts = Counter(annotation["image_id"] for annotation in dataset["annotations"])
        dimension_stats[split] = {
            "images": len(split_images), "gt": len(dataset["annotations"]),
            "targets_per_image_min_median_max": quantiles([counts[image_id] for image_id in split_images]),
            "width_min_median_max": quantiles([image["width"] for image in split_images.values()]),
            "height_min_median_max": quantiles([image["height"] for image in split_images.values()]),
            "image_dimensions": dict(Counter(f'{image["width"]}x{image["height"]}'
                                             for image in split_images.values())),
        }
        for image in dataset["images"]:
            image_rows.append({"split": split, "image_id": image["id"], "file_name": image["file_name"],
                               "width": image["width"], "height": image["height"],
                               "gt_count": counts[image["id"]]})
        for annotation in dataset["annotations"]:
            category_id = annotation["category_id"]
            key = (split, category_id)
            stats = class_stats.setdefault(key, {"split": split, "category_id": category_id,
                                                  "name": names[category_id], "gt": 0,
                                                  "small": 0, "medium": 0, "large": 0,
                                                  "widths": [], "heights": []})
            stats["gt"] += 1
            stats[size_of(annotation)] += 1
            x, y, width, height = annotation["bbox"]
            stats["widths"].append(width)
            stats["heights"].append(height)
            box_rows.append({"split": split, "image_id": annotation["image_id"],
                             "annotation_id": annotation["id"], "category_id": category_id,
                             "name": names[category_id], "x": x, "y": y, "width_px": width,
                             "height_px": height, "area_px2": annotation["area"],
                             "coco_size": size_of(annotation)})
    class_rows = []
    for key in sorted(class_stats):
        stats = class_stats[key].copy()
        for dimension in ("widths", "heights"):
            minimum, median, maximum = quantiles(stats.pop(dimension))
            stats[dimension[:-1] + "_min"] = minimum
            stats[dimension[:-1] + "_median"] = median
            stats[dimension[:-1] + "_max"] = maximum
        class_rows.append(stats)
    write_csv(OUT / "gt_by_class.csv", class_rows, list(class_rows[0]))
    write_csv(OUT / "images.csv", image_rows, list(image_rows[0]))
    write_csv(OUT / "gt_boxes.csv", box_rows, list(box_rows[0]))

    ap = {}
    metrics = {}
    for run, folder in RUNS.items():
        with (folder / "evaluation/per_class_ap.csv").open() as handle:
            ap[run] = {int(row["category_id"]): float(row["AP_50_95"])
                       for row in csv.DictReader(handle)}
        config = (folder / "config.yaml").read_text()
        lines = (folder / "evaluation/val_metrics.txt").read_text().splitlines()
        ap_lines = [line for line in lines if "Average Precision" in line]
        metrics[run] = {"folder": str(folder), "p2": "architecture:" in config,
                        "ap_all": float(ap_lines[0].split("=")[-1]),
                        "ap_small": float(ap_lines[3].split("=")[-1]),
                        "ap_medium": float(ap_lines[4].split("=")[-1]),
                        "ap_large": float(ap_lines[5].split("=")[-1])}

    comparison = []
    for category_id in names:
        train, val = class_stats[("train", category_id)], class_stats[("val", category_id)]
        row = {"category_id": category_id, "name": names[category_id],
               "train_gt": train["gt"], "train_small": train["small"],
               "val_gt": val["gt"], "val_small": val["small"],
               "all_gt": train["gt"] + val["gt"],
               "all_small": train["small"] + val["small"],
               "val_small_pct": val["small"] / val["gt"] * 100,
               **{f"ap_{run}": ap[run][category_id] for run in RUNS}}
        row["delta_p2_960_minus_base960"] = row["ap_p2_960"] - row["ap_base960"]
        row["delta_p2_640_minus_p2_960"] = row["ap_p2_640"] - row["ap_p2_960"]
        comparison.append(row)
    write_csv(OUT / "class_ap_comparison.csv", comparison, list(comparison[0]))

    correlation = []
    for predictor in ("train_gt", "val_gt", "all_gt", "train_small", "val_small",
                      "all_small", "val_small_pct"):
        xs = [row[predictor] for row in comparison]
        for response in ("ap_base960", "ap_p2_960", "ap_p2_640",
                         "delta_p2_960_minus_base960", "delta_p2_640_minus_p2_960"):
            ys = [row[response] for row in comparison]
            correlation.append({"predictor": predictor, "response": response, "n_classes": len(xs),
                                "pearson_r": pearson(xs, ys),
                                "spearman_rho": pearson(ranks(xs), ranks(ys))})
    write_csv(OUT / "correlation.csv", correlation, list(correlation[0]))

    cases = []
    error_counts = {}
    size_recall = {}
    for run, folder in RUNS.items():
        predictions = json.loads((folder / "predictions/val.bbox.json").read_text())
        pred_by_image = defaultdict(list)
        for index, prediction in enumerate(predictions):
            if prediction["score"] >= CONF:
                pred_by_image[prediction["image_id"]].append((index, prediction))
        error_counts[run] = defaultdict(Counter)
        size_recall[run] = defaultdict(Counter)
        for image_id, image in images.items():
            ground_truth = gt_by_image[image_id]
            candidates = pred_by_image[image_id]
            matches = set()
            matched_gt = set()
            # Score-ordered greedy matching per class at IoU 0.50.
            for pred_index, prediction in sorted(candidates, key=lambda pair: -pair[1]["score"]):
                options = [(iou(prediction["bbox"], gt["bbox"]), position)
                           for position, gt in enumerate(ground_truth)
                           if gt["category_id"] == prediction["category_id"] and position not in matched_gt]
                best_iou, position = max(options, default=(0.0, -1))
                if best_iou >= 0.5:
                    matches.add(pred_index)
                    matched_gt.add(position)
                    size_recall[run][size_of(ground_truth[position])]["tp50"] += 1
                    if best_iou >= 0.75:
                        size_recall[run][size_of(ground_truth[position])]["tp75"] += 1
                    if prediction["category_id"] not in (1, 3, 4):
                        continue
                    if best_iou < 0.75:
                        error_counts[run][names[prediction["category_id"]]]["matched_iou_50_75"] += 1
                    elif best_iou < 0.9:
                        error_counts[run][names[prediction["category_id"]]]["matched_iou_75_90"] += 1
                    else:
                        error_counts[run][names[prediction["category_id"]]]["matched_iou_90_100"] += 1
                    if prediction["category_id"] in (1, 3, 4) and best_iou < 0.9:
                        cases.append({"run": run, "type": "localization_50_75" if best_iou < 0.75 else "localization_75_90",
                                      "category": names[prediction["category_id"]], "image_id": image_id,
                                      "image_path": str(ROOT / "resource/data/images" / image["file_name"]),
                                      "gt_id": ground_truth[position]["id"], "gt_size": size_of(ground_truth[position]),
                                      "gt_bbox": ground_truth[position]["bbox"], "pred_index": pred_index,
                                      "pred_bbox": prediction["bbox"], "score": prediction["score"],
                                      "iou": best_iou})
            for position, gt in enumerate(ground_truth):
                size_recall[run][size_of(gt)]["gt"] += 1
                if position in matched_gt or gt["category_id"] not in (1, 3, 4):
                    continue
                same = [(iou(pred["bbox"], gt["bbox"]), index, pred)
                        for index, pred in candidates if pred["category_id"] == gt["category_id"]]
                best = max(same, default=(0.0, None, None), key=lambda item: item[0])
                if best[0] == 0:
                    best = (0.0, None, None)
                error_counts[run][names[gt["category_id"]]]["fn"] += 1
                cases.append({"run": run, "type": "FN", "category": names[gt["category_id"]],
                              "image_id": image_id, "image_path": str(ROOT / "resource/data/images" / image["file_name"]),
                              "gt_id": gt["id"], "gt_size": size_of(gt), "gt_bbox": gt["bbox"],
                              "pred_index": best[1], "pred_bbox": best[2]["bbox"] if best[2] else None,
                              "score": best[2]["score"] if best[2] else None, "iou": best[0]})
            for index, pred in candidates:
                if index in matches or pred["category_id"] not in (1, 3, 4):
                    continue
                same = [(iou(pred["bbox"], gt["bbox"]), gt) for gt in ground_truth
                        if gt["category_id"] == pred["category_id"]]
                best = max(same, default=(0.0, None), key=lambda item: item[0])
                if best[0] == 0:
                    best = (0.0, None)
                error_counts[run][names[pred["category_id"]]]["fp"] += 1
                cases.append({"run": run, "type": "FP", "category": names[pred["category_id"]],
                              "image_id": image_id, "image_path": str(ROOT / "resource/data/images" / image["file_name"]),
                              "gt_id": best[1]["id"] if best[1] else None,
                              "gt_size": size_of(best[1]) if best[1] else None,
                              "gt_bbox": best[1]["bbox"] if best[1] else None,
                              "pred_index": index, "pred_bbox": pred["bbox"],
                              "score": pred["score"], "iou": best[0]})
    write_csv(OUT / "bottle_chair_box_cases.csv", cases, list(cases[0]))
    selected = []
    for run in RUNS:
        for category in ("bottle", "chair", "box"):
            for kind in ("FP", "FN", "localization_50_75", "localization_75_90"):
                eligible = [case for case in cases if case["run"] == run and
                            case["category"] == category and case["type"] == kind]
                if kind == "FP":
                    eligible.sort(key=lambda case: (-case["score"], case["image_id"]))
                elif kind == "FN":
                    eligible.sort(key=lambda case: (case["iou"], case["image_id"]))
                else:
                    eligible.sort(key=lambda case: (case["iou"], case["image_id"]))
                selected.extend(eligible[:1])
    write_csv(OUT / "selected_cases.csv", selected, list(selected[0]))
    count_rows = [{"run": run, "category": category, **count}
                  for run, categories in error_counts.items() for category, count in categories.items()
                  if category in ("bottle", "chair", "box")]
    fields = ["run", "category", "fn", "fp", "matched_iou_50_75", "matched_iou_75_90", "matched_iou_90_100"]
    write_csv(OUT / "case_counts.csv", count_rows, fields)
    recall_rows = [{"run": run, "size": size, "gt": counts["gt"],
                    "tp50": counts["tp50"], "recall50": counts["tp50"] / counts["gt"],
                    "tp75": counts["tp75"], "recall75": counts["tp75"] / counts["gt"]}
                   for run, by_size in size_recall.items() for size, counts in by_size.items()]
    write_csv(OUT / "size_recall_conf05.csv", recall_rows, list(recall_rows[0]))
    summary = {"dimensions": dimension_stats, "metrics": metrics, "confidence_threshold": CONF,
               "class_count": len(names), "cases": len(cases)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
