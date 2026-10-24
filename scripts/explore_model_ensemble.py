#!/usr/bin/env python3
"""Explore saved COCO predictions with a frozen capture-group holdout.

Example (optional analysis dependencies: pycocotools, ensemble-boxes):
    PYTHONPATH=src python scripts/explore_model_ensemble.py \
        --config configs/experiments/ensemble/existing_models.json \
        --output-dir outputs/analysis/model_ensemble --workers 3
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import csv
import importlib.metadata
import io
import json
import multiprocessing
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import warnings

import numpy as np
from ego_detection.ensemble import fuse_predictions, split_image_groups, validate_fusion_settings
from ego_detection.predictions import validate_prediction_items
from ego_detection.submission import export_submission
from ego_detection.artifacts import file_sha256


ROOT = Path(__file__).resolve().parents[1]
STATE = {}
METRICS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
           "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return file_sha256(path)


def initialize(config, output):
    from pycocotools.coco import COCO

    STATE["config"] = config
    STATE["output"] = Path(output)
    STATE["metadata"] = ROOT / config["metadata"]
    STATE["data"] = json.loads(STATE["metadata"].read_text())
    STATE["predictions"] = {
        name: json.loads((ROOT / source / "predictions/val.bbox.json").read_text())
        for name, source in config["sources"].items()}
    STATE["split"] = json.loads((Path(output) / "partition.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        STATE["coco"] = COCO(str(STATE["metadata"]))


def evaluate(predictions, image_ids, path):
    """Same COCOeval defaults and GT as resource/eval.py, with optional imgIds."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        if predictions:
            detections = STATE["coco"].loadRes(predictions)
        else:
            # loadRes assumes anns[0] exists; COCOeval supports an empty index.
            detections = COCO()
            detections.dataset = {"images": STATE["coco"].dataset["images"],
                                  "categories": STATE["coco"].dataset["categories"],
                                  "annotations": []}
            detections.createIndex()
        evaluator = COCOeval(STATE["coco"], detections, "bbox")
        evaluator.params.imgIds = sorted(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".txt").write_text(buffer.getvalue())
    result = dict(zip(METRICS, map(float, evaluator.stats)))
    result["per_class"] = {}
    for index, category_id in enumerate(evaluator.params.catIds):
        precision = evaluator.eval["precision"][:, :, index, 0, -1]
        values = precision[precision > -1]
        category = STATE["coco"].cats[category_id]["name"]
        result["per_class"][category] = float(values.mean()) if values.size else None
    result["AP_by_IoU"] = {}
    for index, threshold in enumerate(evaluator.params.iouThrs):
        precision = evaluator.eval["precision"][index, :, :, 0, -1]
        values = precision[precision > -1]
        result["AP_by_IoU"][f"{threshold:.2f}"] = float(values.mean()) if values.size else None
    write_json(path, result)
    return result


def run_candidate(spec):
    directory = STATE["output"] / "candidates" / spec["name"]
    write_json(directory / "fusion.json", spec)
    started = time.monotonic()
    if spec["method"] == "single":
        predictions = STATE["predictions"][spec["sources"][0]]
    else:
        predictions = fuse_predictions(
            STATE["data"]["images"], [STATE["predictions"][s] for s in spec["sources"]],
            **{key: spec[key] for key in ("weights", "method", "iou_thr", "skip_box_thr",
                                          "conf_type", "max_det")})
    fusion_seconds = time.monotonic() - started
    validation = validate_prediction_items(STATE["metadata"], predictions)
    if not validation["ok"]:
        raise ValueError(f"{spec['name']}: {validation['errors'][:3]}")
    write_json(directory / "validation.json", validation)
    prediction_path = directory / "val.bbox.json"
    prediction_path.write_text(json.dumps(predictions, separators=(",", ":"), allow_nan=False) + "\n")
    result = {"spec": spec, "fusion_seconds": fusion_seconds, "detections": len(predictions),
              "prediction_sha256": sha256(prediction_path),
              "search": evaluate(predictions, STATE["split"]["search"]["image_ids"],
                                  directory / "search_metrics.json")}
    write_json(directory / "result.json", result)
    return result


def candidates(config):
    specs = [{"name": f"single_{name}", "family": "single", "method": "single", "sources": [name]}
             for name in config["sources"]]
    for combination in config["combinations"]:
        sources = combination["sources"]
        if (not sources or len(set(sources)) != len(sources)
                or any(source not in config["sources"] for source in sources)):
            raise ValueError("combination sources must be nonempty, unique, and known")
        for method in combination.get("methods", ["wbf"]):
            confidence_rules = config["conf_types"] if method == "wbf" else ["avg"]
            for confidence in confidence_rules:
                for iou in config["iou_thresholds"]:
                    spec = {**combination, "method": method, "conf_type": confidence,
                            "iou_thr": iou, "skip_box_thr": config["skip_box_thr"],
                            "max_det": config["max_det"]}
                    spec.pop("methods", None)
                    spec["family"] = combination["family"] if method == "wbf" else "nms"
                    spec["name"] = f"{combination['name']}_{method}_{confidence}_{iou:g}"
                    validate_fusion_settings(len(sources), **{key: spec[key] for key in (
                        "weights", "method", "iou_thr", "skip_box_thr", "conf_type", "max_det")})
                    specs.append(spec)
    if len({s["name"] for s in specs}) != len(specs):
        raise ValueError("candidate names must be unique")
    return specs


def audit_inference(directory, metadata, *, allow_unverified=False):
    """Bind both split predictions to the recorded model and effective settings.

    Historical records may be explicitly accepted as unverified. A known
    mismatch is always an error, including in historical compatibility mode.
    """
    summaries, missing = {}, []
    for split, metadata_path in metadata.items():
        path = directory / f"evaluation/{split}_inference_summary.json"
        if not path.is_file():
            missing.append(f"{split}: missing inference summary")
            continue
        summary = json.loads(path.read_text())
        if not isinstance(summary, dict):
            raise ValueError(f"invalid inference summary: {path}")
        summaries[split] = summary
        if not isinstance(summary.get("predict"), dict):
            missing.append(f"{split}: missing effective predict settings")
        for key in ("checkpoint_sha256", "metadata_sha256", "prediction_sha256"):
            digest = summary.get(key)
            if digest is None:
                missing.append(f"{split}: missing {key}")
            elif not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"invalid {key}: {path}")
        for key, actual in (
                ("metadata_sha256", sha256(metadata_path)),
                ("prediction_sha256", sha256(directory / f"predictions/{split}.bbox.json"))):
            if summary.get(key) is not None and summary[key] != actual:
                raise ValueError(f"{split} {key} mismatch: {directory}")
    if len(summaries) == 2:
        val, test = summaries["val"], summaries["test"]
        for key in ("checkpoint_sha256", "predict"):
            if key in val and key in test and val[key] != test[key]:
                raise ValueError(f"val/test inference conditions differ ({key}): {directory}")
        # Paths can differ after moving identical weights. Legacy paths still
        # expose a known conflict when content hashes are unavailable.
        if not all(s.get("checkpoint_sha256") for s in summaries.values()):
            if val.get("checkpoint") and test.get("checkpoint") and val["checkpoint"] != test["checkpoint"]:
                raise ValueError(f"val/test inference conditions differ (checkpoint): {directory}")
    record = {"status": "unverified" if missing else "verified",
              "issues": missing, "summaries": summaries}
    if missing:
        message = f"unverified inference source {directory}: {'; '.join(missing)}"
        if not allow_unverified:
            raise ValueError(message + "; historical replay requires --allow-unverified-sources")
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return record


def audit(config, *, allow_unverified=False):
    metadata = ROOT / config["metadata"]
    records, hashes = {}, set()
    for name, source in config["sources"].items():
        directory = ROOT / source
        fingerprints = json.loads((directory / "dataset_fingerprint.json").read_text())
        if fingerprints["val.json"] != sha256(metadata):
            raise ValueError(f"validation fingerprint mismatch: {name}")
        params = json.loads((directory / "parameters.json").read_text())
        if params.get("dataset_preprocessing") is not None:
            raise ValueError("this exploration requires original unscaled course images")
        prediction = directory / "predictions/val.bbox.json"
        digest = sha256(prediction)
        if digest in hashes:
            raise ValueError("identical source prediction files must not be counted as separate models")
        hashes.add(digest)
        validation = validate_prediction_items(metadata, json.loads(prediction.read_text()))
        if not validation["ok"]:
            raise ValueError(f"invalid source: {name}")
        records[name] = {"run_dir": str(directory), "prediction_sha256": digest,
                         "fingerprint": fingerprints, "validation": validation,
                         "parameters": params,
                         "inference_audit": audit_inference(directory, {
                             "val": metadata, "test": ROOT / config["test_metadata"]},
                             allow_unverified=allow_unverified)}
    return records


def confirm(results, config):
    singles = [r for r in results if r["spec"]["method"] == "single"]
    baseline = max(singles, key=lambda r: r["search"]["AP"])
    frozen = []
    for family in sorted({r["spec"]["family"] for r in results} - {"single"}):
        family_results = [r for r in results if r["spec"]["family"] == family]
        frozen.append(max(family_results, key=lambda r: r["search"]["AP"]))
    # Freeze before computing any confirm/full-set fusion metrics.
    write_json(STATE["output"] / "frozen_shortlist.json", {
        "baseline": baseline["spec"], "candidates": [r["spec"] for r in frozen],
        "selection": "highest search AP per predeclared family; no confirm-based parameter changes"})
    all_ids = [i["id"] for i in STATE["data"]["images"]]
    for row in singles + frozen:
        directory = STATE["output"] / "candidates" / row["spec"]["name"]
        predictions = json.loads((directory / "val.bbox.json").read_text())
        row["confirm"] = evaluate(predictions, STATE["split"]["confirm"]["image_ids"],
                                  directory / "confirm_metrics.json")
        row["full"] = evaluate(predictions, all_ids, directory / "full_metrics.json")
        write_json(directory / "result.json", row)
        print(f"CONFIRM {row['spec']['name']} search={row['search']['AP']:.6f} "
              f"confirm={row['confirm']['AP']:.6f} full={row['full']['AP']:.6f}", flush=True)
    # Rank only on search; the confirm partition is a go/no-go check, not a new search.
    proposed = max(frozen, key=lambda r: r["search"]["AP"])
    accepted = (proposed["search"]["AP"] > baseline["search"]["AP"]
                and proposed["confirm"]["AP"] > baseline["confirm"]["AP"])
    return singles, frozen, baseline, proposed, accepted


def export_test(config, selected, *, allow_unverified=False):
    spec = selected["spec"]
    metadata = ROOT / config["test_metadata"]
    data = json.loads(metadata.read_text())
    predictions, provenance = [], {}
    for source in spec["sources"]:
        directory = ROOT / config["sources"][source]
        fingerprints = json.loads((directory / "dataset_fingerprint.json").read_text())
        if fingerprints["test.json"] != sha256(metadata):
            raise ValueError(f"test fingerprint mismatch: {source}")
        path = directory / "predictions/test.bbox.json"
        items = json.loads(path.read_text())
        validation = validate_prediction_items(metadata, items)
        if not validation["ok"]:
            raise ValueError(f"invalid test predictions: {source}")
        inference_audit = audit_inference(directory, {
            "val": ROOT / config["metadata"], "test": metadata},
            allow_unverified=allow_unverified)
        predictions.append(items)
        provenance[source] = {"prediction_sha256": sha256(path), "validation": validation,
                              "inference_audit": inference_audit}
    fused = predictions[0] if spec["method"] == "single" else fuse_predictions(
        data["images"], predictions, **{key: spec[key] for key in (
            "weights", "method", "iou_thr", "skip_box_thr", "conf_type", "max_det")})
    directory = STATE["output"] / "selected"
    write_json(directory / "fusion.json", spec)
    write_json(directory / "test_sources.json", provenance)
    path = directory / "test.bbox.json"
    path.write_text(json.dumps(fused, separators=(",", ":"), allow_nan=False) + "\n")
    validation = export_submission(metadata, path, directory / "submission.csv")
    write_json(directory / "submission_validation.json", validation)
    return {"spec": spec, "validation": validation, "test_prediction_sha256": sha256(path),
            "inference_verified": all(p["inference_audit"]["status"] == "verified"
                                      for p in provenance.values()),
            "submission": str(directory / "submission.csv")}


def write_report(summary):
    baseline = summary["baseline"]
    rows = summary["singles"] + summary["shortlist"]
    lines = ["# 现有模型聚合探索", "", "采用现有预测做离线融合；没有新增训练或 GPU 推理。", "",
             f"按 group_id 固定分组：搜索区 {len(summary['partition']['search']['image_ids'])} 图，"
             f"复核区 {len(summary['partition']['confirm']['image_ids'])} 图。"
             "参数仅由搜索区选择，复核前冻结每类方案的第一名。", "",
             "注意：源 checkpoint 已经使用原课程验证集选模；这里的复核区只是本次融合搜索的内部复核，"
             "并非全新独立测试集。全验证集分数也不是竞赛测试分数。", "",
             "| 方案 | 搜索 AP | 复核 AP | 全集 AP | 相对基线 | AP50 | AP75 | AP_S | AP_M | AP_L |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        m = row["full"]
        lines.append(f"| {row['spec']['name']} | {row['search']['AP']:.6f} | {row['confirm']['AP']:.6f} "
                     f"| {m['AP']:.6f} | {m['AP'] - baseline['full']['AP']:+.6f} | "
                     + " | ".join(f"{m[k]:.6f}" for k in METRICS[1:6]) + " |")
    lines += ["", f"搜索区选择的单模型基线：`{baseline['spec']['name']}`。",
              f"搜索区最优聚合：`{summary['proposed']['spec']['name']}`；"
              f"搜索和复核区是否均优于基线：**{summary['accepted']}**。", "",
              "## 逐类 AP（全验证集，供诊断）", "", "| 类别 | 单模型基线 | 聚合 | 差值 |", "|---|---:|---:|---:|"]
    for category, value in baseline["full"]["per_class"].items():
        fused = summary["proposed"]["full"]["per_class"][category]
        lines.append(f"| {category} | {value:.6f} | {fused:.6f} | {fused-value:+.6f} |")
    lines += ["", "## 验证和复现", "",
              f"- 入选测试来源的推理指纹是否全部验证：{summary['exported']['inference_verified']}。",
              "- 统一使用原始 val.json 与 COCOeval 默认 IoU/area/maxDets，未修改标注。",
              "- 非空基线和入围聚合另用 resource/eval.py --per-class 复核；空预测仅使用本脚本的 COCOeval，跳过原因写入 course_evaluator.json。",
              "- 原图像 ID 保持整数；融合在逐图归一化 xyxy 上完成，输出还原为像素 xywh。",
              "- WBF 使用 ensemble-boxes；NMS 类别内去重，模型分数按相对模型权重缩放。",
              "- 检测上限为每图 100；小目标只有 51 个，AP_S 变化需谨慎解读。",
              "- fusion_seconds 是本机 CPU 后处理时间，不含各模型 GPU 推理，不能当作端到端速度。",
              "- test 仅按冻结配方导出，没有利用测试标签或排行榜选择参数，没有上传提交。",
              "- 结论未经过新种子训练或外部独立测试复现。", "",
              "全部搜索结果见 search_results.csv；指纹、版本和原始参数见 provenance.json。",
              "入围方案的独立预测和逐类指标保存在 candidates/。", "",
              "WBF 来源：https://github.com/ZFTurbo/Weighted-Boxes-Fusion", ""]
    (STATE["output"] / "analysis.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--allow-unverified-sources", action="store_true",
                        help="replay legacy inputs with missing inference fingerprints; record as unverified")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = json.loads(args.config.read_text())
    specs = candidates(config)
    provenance = audit(config, allow_unverified=args.allow_unverified_sources)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "config.json", config)
    data = json.loads((ROOT / config["metadata"]).read_text())
    partition = split_image_groups(data["images"], config["search_fraction"], config["seed"])
    write_json(args.output_dir / "partition.json", partition)
    write_json(args.output_dir / "provenance.json", {
        "sources": provenance, "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "pycocotools", "ensemble-boxes")},
        "metadata_sha256": sha256(ROOT / config["metadata"]),
        "source_code_sha256": {str(p): sha256(p) for p in
                               (Path(__file__), ROOT / "src/ego_detection/ensemble.py")},
        "allow_unverified_sources": args.allow_unverified_sources, "command": sys.argv})
    write_json(args.output_dir / "status.json", {"status": "running"})
    results = []
    try:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context,
                                 initializer=initialize, initargs=(config, str(args.output_dir))) as pool:
            futures = [pool.submit(run_candidate, spec) for spec in specs]
            for future in as_completed(futures):
                row = future.result()
                results.append(row)
                print(f"SEARCH {len(results)}/{len(specs)} {row['spec']['name']} "
                      f"AP={row['search']['AP']:.6f}", flush=True)
        results.sort(key=lambda r: (-r["search"]["AP"], r["spec"]["name"]))
        write_json(args.output_dir / "search_results.json", results)
        with (args.output_dir / "search_results.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["name", "family", *METRICS[:6], "fusion_seconds", "detections"])
            for row in results:
                writer.writerow([row["spec"]["name"], row["spec"]["family"],
                                 *[row["search"][k] for k in METRICS[:6]],
                                 row["fusion_seconds"], row["detections"]])
        initialize(config, str(args.output_dir))
        singles, shortlist, baseline, proposed, accepted = confirm(results, config)
        for row in singles + shortlist:
            directory = args.output_dir / "candidates" / row["spec"]["name"]
            if row["detections"] == 0:
                write_json(directory / "course_evaluator.json", {
                    "status": "skipped", "reason": "course loadRes does not support empty predictions"})
                continue
            command = [sys.executable, str(ROOT / "resource/eval.py"), "--gt", str(STATE["metadata"]),
                       "--pred", str(directory / "val.bbox.json"), "--per-class"]
            process = subprocess.run(command, capture_output=True, text=True, check=True)
            (directory / "course_evaluator.txt").write_text(process.stdout)
            printed = re.findall(r"Average Precision.*?=\s+(-?[0-9.]+)", process.stdout)
            if len(printed) != 6 or any(abs(float(value) - row["full"][key]) > 0.000501
                                        for value, key in zip(printed, METRICS[:6])):
                raise ValueError("course evaluator disagrees with full-set metrics")
        selected = proposed if accepted else baseline
        exported = export_test(config, selected, allow_unverified=args.allow_unverified_sources)
        summary = {"partition": partition, "singles": singles, "shortlist": shortlist,
                   "baseline": baseline, "proposed": proposed, "accepted": accepted,
                   "exported": exported, "search_candidates": len(specs)}
        write_json(args.output_dir / "summary.json", summary)
        write_report(summary)
        write_json(args.output_dir / "status.json", {"status": "completed"})
    except Exception as error:
        write_json(args.output_dir / "status.json", {"status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
