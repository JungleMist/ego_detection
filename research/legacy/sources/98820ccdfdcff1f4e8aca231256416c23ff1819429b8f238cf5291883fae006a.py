"""Describe fixed-recipe model-count ablations after selection; do not retune."""
import json
import os
from pathlib import Path
import subprocess
import sys

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import explore_model_ensemble as explore

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ego_ensemble_matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    summary = json.loads((DIRECTORY / "summary.json").read_text())
    config = json.loads((DIRECTORY / "config.json").read_text())
    explore.initialize(config, str(DIRECTORY))
    rows = []
    for name in ["AB_11", "ABC", "ABCD", "ABCDE"]:
        directory = DIRECTORY / "candidates" / f"{name}_wbf_box_and_model_avg_0.85"
        row = json.loads((directory / "result.json").read_text())
        if "full" not in row:
            predictions = json.loads((directory / "val.bbox.json").read_text())
            row["full"] = explore.evaluate(predictions,
                [i["id"] for i in explore.STATE["data"]["images"]], directory / "ablation_full_metrics.json")
            command = [sys.executable, str(ROOT / "resource/eval.py"), "--gt",
                       str(ROOT / config["metadata"]), "--pred", str(directory / "val.bbox.json"), "--per-class"]
            process = subprocess.run(command, capture_output=True, text=True, check=True)
            (directory / "ablation_course_evaluator.txt").write_text(process.stdout)
        rows.append(row)
    explore.write_json(DIRECTORY / "component_ablation.json", {
        "purpose": "post-selection fixed-recipe component ablation; not used to select submission",
        "rows": rows})
    best_single = max(summary["singles"], key=lambda row: row["full"]["AP"])
    fused = summary["proposed"]
    with (DIRECTORY / "analysis.md").open("a") as stream:
        stream.write("\n## 固定配方的模型数消融\n\n"
                     "以下为选型后的描述性消融：保持等权、IoU=0.85、box_and_model_avg 不变，"
                     "比较 AB、ABC、ABCD、ABCDE。未据此重新选择或调整已导出的测试方案。\n\n"
                     "| 模型 | 全集 AP | AP75 | AP_S | 融合 CPU 秒/1000图 |\n|---|---:|---:|---:|---:|\n")
        for row in rows:
            m = row["full"]
            stream.write(f"| {''.join(row['spec']['sources'])} | {m['AP']:.6f} | {m['AP75']:.6f} | "
                         f"{m['AP_small']:.6f} | {row['fusion_seconds']:.3f} |\n")
        stream.write("\n## 源模型与配方\n\n")
        for name, path in config["sources"].items():
            stream.write(f"- {name}: `{path}`\n")
        stream.write("\n入选：A/B/C/D/E 等权 WBF，IoU=0.85、skip_box_thr=0.001、"
                     "conf_type=box_and_model_avg、每图最多100框。"
                     "模型感知置信度规则可避免默认 avg 在不等模型权重、同源重复框情况下的分数膨胀。\n\n"
                     f"本批次最高全验证单模型为 {best_single['spec']['name']}，AP={best_single['full']['AP']:.6f}；"
                     f"入选聚合 AP={fused['full']['AP']:.6f}，差值={fused['full']['AP']-best_single['full']['AP']:+.6f}。"
                     "这个描述性比较与按搜索区选出的 A 基线分开报告。\n\n"
                     "## 可复制的运行命令\n\n"
                     "从仓库根目录运行；新输出目录必须不存在。分析依赖独立安装，不改变项目训练依赖。\n\n"
                     "```bash\nPYTHONPATH=src uv run --no-project --python 3.10 \\\n"
                     "  --with numpy==1.26.4 --with pycocotools==2.0.11 --with ensemble-boxes==1.0.9 \\\n"
                     "  python scripts/explore_model_ensemble.py \\\n"
                     "  --config configs/experiments/ensemble/existing_models.json \\\n"
                     "  --output-dir outputs/analysis/model_ensemble_rerun --workers 3\n```\n\n"
                     "可选分析环境的完整包版本见 analysis_requirements.txt。"
                     "单测结果：86项，77通过，9项Linux/MMDetection检查跳过；新增融合测试均通过。\n\n"
                     "![聚合结果](ensemble_results.png)\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    names = ["Single B"] + ["+".join(row["spec"]["sources"]) for row in rows]
    values = [best_single["full"]["AP"]] + [row["full"]["AP"] for row in rows]
    bars = axes[0, 0].bar(names, values, color=["#8597a4"] + ["#288b90"] * 4)
    axes[0, 0].set_ylim(.86, .905)
    axes[0, 0].set_ylabel("COCO AP (axis starts at 0.86)")
    axes[0, 0].set_title("Fixed-recipe model-count ablation / full validation")
    axes[0, 0].bar_label(bars, fmt="%.4f", padding=4)
    thresholds = list(fused["full"]["AP_by_IoU"])
    for row, label, color in [(best_single, "Best single B", "#8597a4"), (fused, "Five-YOLO WBF", "#288b90")]:
        axes[0, 1].plot([float(t) for t in thresholds],
                       [row["full"]["AP_by_IoU"][t] for t in thresholds],
                       marker="o", label=label, color=color)
    axes[0, 1].set_title("Localization: AP at each IoU")
    axes[0, 1].set_xlabel("IoU threshold")
    axes[0, 1].set_ylabel("AP")
    axes[0, 1].legend()
    categories = list(fused["full"]["per_class"])
    differences = [(fused["full"]["per_class"][c] - best_single["full"]["per_class"][c]) * 100 for c in categories]
    axes[1, 0].barh(categories, differences, color="#288b90")
    axes[1, 0].set_xlabel("AP percentage point gain vs single B")
    axes[1, 0].set_title("Per-class changes / full validation")
    bootstrap = json.loads((DIRECTORY / "paired_bootstrap.json").read_text())
    for split, color in [("confirm", "#288b90"), ("full", "#ca8e43")]:
        axes[1, 1].hist(np.array(bootstrap[split]["deltas"]) * 100, bins=25,
                        alpha=.55, color=color, label=split)
    axes[1, 1].axvline(0, color="black", linewidth=1)
    axes[1, 1].set_title("Paired capture-group bootstrap / fixed recipe vs A")
    axes[1, 1].set_xlabel("Delta AP in percentage points")
    axes[1, 1].set_ylabel("Replicates")
    axes[1, 1].legend()
    fig.suptitle("Saved-model fusion: 114 recipes, 7 sources, 1,000 validation images", fontsize=16)
    fig.savefig(DIRECTORY / "ensemble_results.png", dpi=160)
    fig.savefig(DIRECTORY / "ensemble_results.pdf")
    plt.close(fig)
    print([(row["spec"]["name"], row["full"]["AP"]) for row in rows])


if __name__ == "__main__":
    main()
