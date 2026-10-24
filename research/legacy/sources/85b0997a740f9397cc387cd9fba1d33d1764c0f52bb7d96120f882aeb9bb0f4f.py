"""Build a source-backed analysis of run 202610191502 and isolated diagnostics."""

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


base = Path(__file__).resolve().parent
project = base.parents[2]
records = [json.loads(line) for line in
           (base / "20261019_150236/vis_data/scalars.json").read_text().splitlines()]
train = [row for row in records if "loss" in row]
original_val = [row for row in records if "coco/bbox_mAP" in row]
evidence = json.loads((base / "diagnostics_summary.json").read_text())
diagnostics = {row["variant"]: row for row in evidence["diagnostics"]}
original = json.loads((base / "logs/metrics.json").read_text())
manifest = json.loads((base / "manifest.json").read_text())
params = json.loads((base / "parameters.json").read_text())
historical = project / "outputs/20260929/deformable_detr_r50_tune_adamw_4x8/202609290743"
historical_metrics = json.loads((historical / "logs/metrics.json").read_text())
historical_fingerprint = json.loads((historical / "dataset_fingerprint.json").read_text())
assert historical_fingerprint == json.loads((base / "dataset_fingerprint.json").read_text())

def metrics(name):
    return diagnostics[name]["metrics"]


rect = metrics("resize640_rect_final")
square = metrics("letterbox640_content_shape_final")
identity = metrics("letterbox640_square_final")
assert square == identity
checkpoints = [(33, metrics("letterbox640_square_best33")),
               (48, metrics("letterbox640_square_epoch48")),
               (49, metrics("letterbox640_square_epoch49")), (50, square)]
metric_keys = ["bbox_mAP_50_95", "bbox_AP50", "bbox_AP75"]
colors = ["#2065a8", "#e59b2c", "#308b72"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), layout="constrained")
fig.suptitle("Deformable DETR · accumulation batch 64 · run 202610191502",
             fontsize=17, weight="bold")
ax = axes[0, 0]
x = np.arange(3)
for offset, key, label, color in zip((-.24, 0, .24), metric_keys,
                                    ("AP", "AP50", "AP75"), colors):
    values = [row[key] for row in (original, rect, square)]
    bars = ax.bar(x + offset, values, .23, label=label, color=color)
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
ax.set(xticks=x, xticklabels=["1333 × 800\nrectangular (original)",
                            "640 max side\nrectangular", "640 × 640\nresize + pad"],
       ylim=(0, 1.07), ylabel="Validation AP", title="A. Same epoch-50 weights; preprocessing only")
ax.legend(ncol=3, loc="upper left")
ax.grid(axis="y", alpha=.15)

ax = axes[0, 1]
x = np.arange(4)
for offset, key, label, color in zip((-.24, 0, .24), metric_keys,
                                    ("AP", "AP50", "AP75"), colors):
    values = [row[key] for _, row in checkpoints]
    bars = ax.bar(x + offset, values, .23, label=label, color=color)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
ax.set(xticks=x, xticklabels=["Epoch 33\nold selected best", "Epoch 48", "Epoch 49", "Epoch 50"],
       ylim=(0, 1.15), ylabel="Validation AP", title="B. Retained checkpoints with square preprocessing")
ax.legend(ncol=3, loc="upper left")
ax.grid(axis="y", alpha=.15)

ax = axes[1, 0]
epochs = [row["iter"] / 313 for row in train]
ax.plot(epochs, [row["loss"] for row in train], color=colors[0], lw=1.4,
        alpha=.8, label="Training total loss")
ax.set(xlabel="Epoch", ylabel="Logged total loss", xlim=(0, 51),
       title="C. Optimization ran normally; 7,825 updates")
ax.axvline(40, color="#747d88", ls="--", lw=1)
ax.axvline(45, color="#747d88", ls=":", lw=1)
ax.text(40.3, 22, "LR / 10", fontsize=9)
ax.text(45.3, 18, "Mosaic off\nfrom epoch 46", fontsize=8)
ax.grid(alpha=.15)
ax.legend(loc="upper right")

ax = axes[1, 1]
names = sorted(square["per_class"], key=square["per_class"].get)
y = np.arange(len(names))
ax.barh(y - .17, [square["per_class"][name] for name in names], .33,
        color=colors[0], label="Current: square 640, effective batch 64")
ax.barh(y + .17, [historical_metrics["per_class"][name] for name in names], .33,
        color="#b6c2cc", label="Historical: multiscale, batch 32")
ax.set(yticks=y, yticklabels=names, xlim=(0, 1), xlabel="Per-class AP",
       title="D. Historical comparison is not a controlled ablation")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -.16), frameon=False)
ax.grid(axis="x", alpha=.15)
fig.savefig(base / "analysis.png", dpi=180)
plt.close(fig)

elapsed = (datetime.fromisoformat(manifest["finished_at"]["local"]) -
           datetime.fromisoformat(manifest["started_at"]["local"]))
best_original = max(original_val, key=lambda row: row["coco/bbox_mAP"])
summary = {
    "run": evidence["run"], "original_final_metrics": original,
    "corrected_final_metrics": square,
    "corrected_retained_checkpoints": {str(epoch): row for epoch, row in checkpoints},
    "nominal_effective_batch_size": params["effective_batch_size"],
    "iterations": 15650, "optimizer_updates": 7825,
    "same_dataset_fingerprints_as_historical": True,
    "historical_final_metrics": historical_metrics,
    "full_workflow_seconds": elapsed.total_seconds(),
    "original_best_epoch": best_original["step"],
    "original_best_ap": best_original["coco/bbox_mAP"],
    "training_logged_loss_first_last": [train[0]["loss"], train[-1]["loss"]],
    "historical_comparison_is_controlled": False,
}
(base / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

rows = "\n".join(f"| {name} | {m['bbox_mAP_50_95']:.3f} | {m['bbox_AP50']:.3f} | "
                 f"{m['bbox_AP75']:.3f} | {m['bbox_AP_small']:.3f} | "
                 f"{m['bbox_AP_medium']:.3f} | {m['bbox_AP_large']:.3f} |"
                 for name, m in (("原始 1333×800 矩形验证", original),
                                  ("仅 Resize 至最大边 640，矩形", rect),
                                  ("Resize + Pad 至 640×640", square)))
checkpoint_rows = "\n".join(f"| {epoch} | {m['bbox_mAP_50_95']:.3f} | {m['bbox_AP50']:.3f} | "
                            f"{m['bbox_AP75']:.3f} | {m['bbox_AP_small']:.3f} |"
                            for epoch, m in checkpoints)
class_rows = "\n".join(f"| {name} | {square['per_class'][name]:.4f} | "
                       f"{historical_metrics['per_class'][name]:.4f} |"
                       for name in names)
source_rows = "\n".join(f"- `{row['source']}`\n  - 配置 SHA-256：`{row['config_sha256']}`"
                        for row in evidence["diagnostics"])
report = f"""# Deformable DETR 梯度积累实验 202610191502

本次训练有效。原始验证 mAP 0.028 的主要原因是训练与验证的输入画布和几何定义失配；同一第 50 轮权重改用与训练一致的 640×640 方形填充，mAP 恢复到 **0.748**，AP50/AP75 为 **0.958/0.861**。这是已完成的 1,000 张验证图实测，不是重新训练或预计收益。

## 实验身份和优化过程

- 服务器：`sujunhang@3090-server`；运行目录：`{evidence['run']}`。
- Git：`0f11d91ca607fa25e80c6c2295e1dec2295ba6f6`；以运行快照为准。
- 完整流程：2026-10-19 15:02:24–17:08:41，Asia/Shanghai，耗时 {elapsed}，包含训练、验证、测试推理及提交文件生成。
- 8×RTX 3090，每卡 batch 4，单 iteration 全局 batch 32，积累 2 步，名义有效 batch 64。实际最后微批可能不足 32，所以不是每次更新都恰好包含 64 张图。
- 最终 checkpoint：epoch 50、iteration 15,650；AdamW 状态记录 step=7,825，确认两步一次更新。50 epochs，seed 3407；LR 4e-4，epoch 41 起为 4e-5；backbone/sampling_offsets/reference_points 保持 0.1 倍 LR。
- 日志记录的总 loss 从首个采样点 24.1842 降至末个采样点 3.1630。没有观察到非有限 loss；不能仅凭 loss 下降判断泛化，但正确预处理后的 AP 已独立证明模型学到了检测能力。
- train/val/test=10,000/1,000/2,000；验证 GT=4,195，small/medium/large=51/867/3,277。small 仅 51 个，AP_S 波动需结合样本量解释。

## 同权重预处理诊断

所有行均使用 epoch_50.pth、同一 1,000 张验证集、max_per_img=100、相同课程 evaluator；不增加 conf 过滤，不改变权重。

| 验证预处理 | AP | AP50 | AP75 | AP_S | AP_M | AP_L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

额外使用零随机性的 identity affine 核对方形画布时，六项汇总指标和逐类 AP 与普通 Pad 完全一致。普通 `Resize(640,640, keep_ratio=True) + Pad(size=(640,640), pad_val=114)` 已足够，无需保留 identity affine。

例图原始高宽为 480×852；Resize 后图像和 img_shape 均为 361×640。Pad 后二者均为 640×640，scale_factor 保持原始缩放系数，填充位于右侧/底部。服务器实际 MMCV 2.1.0 的 Pad 会更新 img_shape。原训练经过方形 Mosaic/affine，模型学习的是方形画布；原验证却使用非方形画布。DETR 的 attention mask、位置编码及 bbox 归一化/还原依赖这些形状，失配会明显损害定位。实验确认主因是预处理几何失配；未进一步拆分所有 mask、位置编码与尺度泛化分量的独立贡献。

原始逐轮验证最高 epoch 33/AP 0.037，最后 AP 0.028。这条曲线使用失配管线，不能用来断言模型未收敛或后期过拟合。

## 权重重评和现有提交

| Epoch | 正确预处理 AP | AP50 | AP75 | AP_S |
| ---: | ---: | ---: | ---: | ---: |
{checkpoint_rows}

旧最佳 epoch 33 在正确预处理下仅为 0.639，比 epoch 50 低 0.109。现存 epoch 48 与 50 汇总 AP 均为 0.748（课程输出四舍五入至三位）；不能据此声称二者精确相等或已找到全 50 轮真正最佳，因为仅重评了目前保留的 33/48/49/50 轮。

原 `logs/metrics.json` 和 `predictions/val.bbox.json` 来自最终 epoch 50 的旧管线；原 `submission.csv` 来自旧管线选出的 epoch 33 权重。该提交既不是当前正确预处理，也不是保留权重中较好的候选。分析未覆盖或改写这些原始产物；测试集没有 GT，未报告测试 AP。应在固定正确验证/测试管线后，用重新选择的权重另存测试预测和提交文件。

## 与历史运行比较

本地历史 `202609290743` 同数据指纹、8×batch4、无积累、原始多尺度训练、AdamW 实际 LR 2e-4，最终 AP 0.768。当前正确评估 AP 0.748，差 -0.020（2.0 AP 点），不构成梯度积累效果的因果结论：训练增强、输入尺寸、LR、优化器更新次数和硬件同时不同。

远程历史 `202609291554` 使用同数据指纹和同 640 方形增强、无积累、global batch 24、实际 LR 1.5e-4，旧管线最高 AP 0.037、最终 AP 0.032。它尚未用本次正确管线重评，因此此前的低分同样需要重新解释，不能以其低分证明这种增强配方无效。

| 类别 | 当前 epoch 50 正确预处理 AP | 历史多尺度 batch32 AP |
| --- | ---: | ---: |
{class_rows}

当前优先改善类别为 bottle、chair、box；更改模型前先修复并统一验证/测试预处理。若要研究积累本身，应固定同一方形训练/验证管线、GPU、微批、初始 LR、weight decay、seed、训练轮数与推理限制，仅改变积累步数。固定轮数会改变更新次数，若要固定更新预算，需要单独设计实验，不能混称同一控制。

## 建议执行顺序

1. 给方形训练配置配置一致的确定性方形验证/测试流水线，同时保留正确的 scale_factor/ori_shape；不要给所有历史多尺度模型强制套用这一新管线。
2. 按正确验证指标选择保留 checkpoint；epoch 50 是当前可靠候选，48 是同 AP 的备选。
3. 重新生成测试预测/提交，使用新的输出位置和可追溯配置；保留原始错误管线结果作为诊断证据。
4. 之后再进行积累/LR 的单变量对照。本轮没有验证积累使 AP 提升。

## 图与证据

![诊断对照]({base / 'analysis.png'})

- 原运行的 `config.py`、`parameters.json`、`manifest.json`、`logs/train.log`、`logs/metrics.json`、`evaluation/val_metrics.txt` 已复制到本目录，原远程文件保留不变。
- `diagnostics_summary.json` 保存所有独立诊断结果、配置 hash 和证据路径；`analysis_summary.json` 为精简机器可读结果。
- 服务器源码核对：`mmcv/transforms/processing.py:388` 的 Pad 更新 img_shape；`mmdet/models/detectors/deformable_detr.py:153` 起构造 mask；`mmdet/models/dense_heads/detr_head.py:606` 起按 img_shape 和 scale_factor 还原框。行号对应这台服务器已安装版本。
- 内部名 `letterbox640_content_shape_final` 是 Pad-only 对照；实测其 img_shape 为 640×640，名称不代表保留了矩形 img_shape。

{source_rows}
"""
(base / "analysis.md").write_text(report, encoding="utf-8")
print(json.dumps({"report": str(base / "analysis.md"), "figure": str(base / "analysis.png"),
                  "corrected_AP": square["bbox_mAP_50_95"], "optimizer_steps": 7825}, ensure_ascii=False))
