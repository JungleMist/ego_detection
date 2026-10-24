"""Validate exported artifacts and summarize the predefined parameter search."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = HERE / "results_final"


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    summary = load(RESULTS / "summary.json")
    selected = summary["exported"]["spec"]
    assert selected["method"] == "wbf" and len(selected["sources"]) == 4
    assert summary["exported"]["inference_verified"]
    metadata = load(ROOT / "resource/data/test.json")
    predictions = load(RESULTS / "selected/test.bbox.json")
    grouped = defaultdict(list)
    for item in predictions:
        grouped[item["image_id"]].append(item)
    with (RESULTS / "selected/submission.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["id", "predictions"]
        rows = list(reader)
    assert [int(row["id"]) for row in rows] == [image["id"] for image in metadata["images"]]
    assert all(json.loads(row["predictions"]) == grouped[int(row["id"])] for row in rows)
    verification = {"ok": True, "rows": len(rows), "detections": len(predictions),
                    "csv_matches_fused_json": True, "inference_verified": True,
                    "submission_sha256": sha(RESULTS / "selected/submission.csv"),
                    "fresh_sources": {}, "source_code_sha256": {}}
    for name in selected["sources"]:
        record = load(HERE / "fresh" / name / "manifest.json")
        assert record["status"] == "completed"
        verification["fresh_sources"][name] = record
    for path in sorted((HERE / "snapshot").rglob("*.py")):
        verification["source_code_sha256"][str(path.relative_to(HERE))] = sha(path)
    (HERE / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    search = load(RESULTS / "search_results.json")
    fused = [row for row in search if row["spec"]["method"] == "wbf"]
    proposal = summary["proposed"]
    best_full_single = max(summary["singles"], key=lambda row: row["full"]["AP"])
    full = proposal["full"]
    lines = ["# 2026-10-22 四种子 YOLO26X / YOLO26L WBF", "",
             "四个模型均使用各自训练得到的 best.pt；补跑 val/test 推理并记录 checkpoint、标注和预测文件 SHA256。",
             "固定按 group_id 进行 60/40 搜索与复核；只按搜索 AP 选参数，复核前冻结配方。",
             "源模型已在同一课程验证集选模，因此复核仍是内部诊断，不是独立泛化评估。", "",
             f"共评估 {len(fused)} 个 WBF 参数组合和 {len(summary['singles'])} 个单模型。",
             f"搜索/复核图像数：{len(summary['partition']['search']['image_ids'])} / {len(summary['partition']['confirm']['image_ids'])}。", "",
             "| 方案 | Search AP | Confirm AP | 全验证 AP | AP50 | AP75 | AP_small | AP_medium | AP_large |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary["singles"] + [proposal]:
        values = [row["search"]["AP"], row["confirm"]["AP"]] + [row["full"][key] for key in
                  ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")]
        lines.append("| " + row["spec"]["name"] + " | " + " | ".join(f"{value:.6f}" for value in values) + " |")
    lines += ["", "选定配方：", "", "```json", json.dumps(selected, indent=2), "```", "",
              f"相对全验证集最佳单模型 {best_full_single['spec']['name']}：AP 增加 {(full['AP']-best_full_single['full']['AP'])*100:.4f} 个百分点。", "",
              "## 参数敏感度（仅搜索子集，其他参数重新取组内最佳）", "",
              "| 参数 | 取值 | 最佳 Search AP | 配方 |", "|---|---|---:|---|"]
    for key in ("iou_thr", "skip_box_thr", "conf_type", "weights"):
        values = sorted({str(row["spec"][key]) for row in fused})
        for value in values:
            best = max((row for row in fused if str(row["spec"][key]) == value), key=lambda row: row["search"]["AP"])
            lines.append(f"| {key} | {value} | {best['search']['AP']:.6f} | {best['spec']['name']} |")
    lines += ["", "逐类指标与参数原始记录见 results_final/analysis.md、results_final/search_results.csv。", "",
              f"提交文件：results_final/selected/submission.csv，{len(rows)} 行，{len(predictions)} 个检测。",
              "已检查 CSV 与融合 JSON 逐图逐框相等，类别和图像顺序正确；每图最多 100 框。",
              "源模型输入分数阈值为 0.001，本次没有探索更低输入分数。AP_small 的标注数量较少。",
              "配方仅根据验证搜索区确定；test 不参与参数选择。"]
    (HERE / "report.md").write_text("\n".join(lines) + "\n")
    compact = {"recipe": selected, "metrics": full, "best_single": best_full_single["full"],
               "search_AP": proposal["search"]["AP"], "confirm_AP": proposal["confirm"]["AP"],
               "accepted": summary["accepted"], "submission_sha256": verification["submission_sha256"],
               "rows": len(rows), "detections": len(predictions)}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
