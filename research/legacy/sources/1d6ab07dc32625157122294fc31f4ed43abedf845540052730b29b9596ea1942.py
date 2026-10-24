"""Summarize the completed matched server pilot from the read-only audit."""

from pathlib import Path
import csv
import json
import os
import re
import statistics

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(ROOT / 'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data = json.loads((ROOT / 'completed_audit.json').read_text())
arms = data['arms']
assert data['comparison']['status'] == 'completed'
assert all(len(arm['rows']) == 10 for arm in arms.values())
assert all(record['merged_target_count'] == 7573
           for arm in arms.values() for record in arm['validation_audit'])
assert all(len(arm['validation_audit']) == 11 for arm in arms.values())
assert arms['control']['parameters.json']['train'] == arms['masked']['parameters.json']['train']
assert arms['control']['parameters.json']['predict'] == arms['masked']['parameters.json']['predict']
assert arms['control']['initialization_state.json']['state_dict_sha256'] == arms['masked']['initialization_state.json']['state_dict_sha256']
assert all(data['current_source_sha256'][name] == sha
           for name, sha in data['comparison']['source_files_sha256'].items())
for field in ['train.json', 'val.json', 'test.json', 'yolo26x-p2.yaml']:
    assert arms['control']['dataset_fingerprint.json'][field] == arms['masked']['dataset_fingerprint.json'][field]
for a, b in zip(arms['control']['rows'], arms['masked']['rows']):
    assert all(a[key] == b[key] for key in a if key.startswith('lr/'))

best = {name: max(arm['rows'], key=lambda r: float(r['metrics/mAP50-95(B)']))
        for name, arm in arms.items()}
last = {name: arm['rows'][-1] for name, arm in arms.items()}
class_names = ['pillow', 'box', 'book', 'bottle', 'chair', 'mug', 'door', 'shelf', 'plate', 'sofa']
per_class = {}
for name, arm in arms.items():
    per_class[name] = {}
    for line in arm['tail']:
        parts = line.split()
        if len(parts) == 7 and parts[0] in class_names:
            per_class[name][parts[0]] = float(parts[-1])
    assert len(per_class[name]) == 10

matched = []
for a, b in zip(arms['control']['rows'], arms['masked']['rows']):
    matched.append({'epoch': int(a['epoch']), 'control_AP': float(a['metrics/mAP50-95(B)']),
                    'masked_AP': float(b['metrics/mAP50-95(B)']),
                    'AP_gain': float(b['metrics/mAP50-95(B)'])-float(a['metrics/mAP50-95(B)']),
                    'control_recall': float(a['metrics/recall(B)']),
                    'masked_recall': float(b['metrics/recall(B)'])})
assert all(row['AP_gain'] > 0 for row in matched)
with (ROOT / 'matched_epoch_comparison.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=matched[0].keys())
    writer.writeheader()
    writer.writerows(matched)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
epochs = list(range(1, 11))
for name, color in [('control', '#657481'), ('masked', '#007c83')]:
    rows = arms[name]['rows']
    for ax, key, title in [
        (axes[0, 0], 'metrics/mAP50-95(B)', 'Validation mAP50-95 (known-class filtered)'),
        (axes[0, 1], 'metrics/recall(B)', 'Validation recall (native best-F1 operating point)'),
        (axes[1, 0], 'val/box_loss', 'Validation box loss (same definition in both arms)'),
    ]:
        ax.plot(epochs, [float(r[key]) for r in rows], marker='o', label=name, color=color)
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.2)
        ax.legend()
axes[0, 0].scatter([int(best[name]['epoch']) for name in ['control', 'masked']],
                   [float(best[name]['metrics/mAP50-95(B)']) for name in ['control', 'masked']],
                   color=['#657481', '#007c83'], s=110, marker='*', zorder=5)
gain = [(per_class['masked'][name]-per_class['control'][name])*100 for name in class_names]
axes[1, 1].barh(class_names, gain, color='#007c83')
axes[1, 1].set_title('Per-class AP gain: each arm best.pt reload (rounded logs)')
axes[1, 1].set_xlabel('AP percentage points')
axes[1, 1].grid(axis='x', alpha=.2)
fig.suptitle('Completed 10-epoch matched pilot / same data, initial weights and evaluation', fontsize=13)
fig.savefig(ROOT / 'completed_comparison.png', dpi=180)
plt.close(fig)

metrics = [
    ('最佳 mAP50–95', float(best['control']['metrics/mAP50-95(B)']), float(best['masked']['metrics/mAP50-95(B)'])),
    ('第 10 轮 mAP50–95', float(last['control']['metrics/mAP50-95(B)']), float(last['masked']['metrics/mAP50-95(B)'])),
    ('第 10 轮 AP50', float(last['control']['metrics/mAP50(B)']), float(last['masked']['metrics/mAP50(B)'])),
    ('第 10 轮 Recall', float(last['control']['metrics/recall(B)']), float(last['masked']['metrics/recall(B)'])),
    ('第 10 轮 Precision', float(last['control']['metrics/precision(B)']), float(last['masked']['metrics/precision(B)'])),
]
table = '\n'.join(f'| {label} | {a:.5f} | {b:.5f} | {(b-a)*100:+.3f} |' for label, a, b in metrics)
class_table = '\n'.join(f"| {name} | {per_class['control'][name]:.4f} | {per_class['masked'][name]:.4f} | {(per_class['masked'][name]-per_class['control'][name])*100:+.2f} |" for name in class_names)
epoch_table = '\n'.join(f"| {r['epoch']} | {r['control_AP']:.5f} | {r['masked_AP']:.5f} | {r['AP_gain']*100:+.3f} |" for r in matched)

report = f'''# 未知类别监督修复：10 轮对照的最终判断

结论：**在本次匹配的 10 轮、seed=3407 实验中，修复有效，应保留作为后续全量 EgoObjects 实验的基础。它改善了跨组检测表现并减轻后期退化，但没有完全解决泛化问题。**

两组于北京时间 2026-10-19 23:04–23:05 完成，管理器 status=completed，退出码均为 0；各有 10 行结果和可重载的 best/last。证据来自服务器原始 CSV、参数快照、初始化哈希、验证审计与 checkpoint 检查，而非配置名称。

## 1. 最终量化结果

| 指标 | 原 BCE control | 未知负项屏蔽 masked | 差值（百分点） |
|---|---:|---:|---:|
{table}

最佳分别位于 control 第 **5** 轮、masked 第 **7** 轮；最佳 AP 提高 **7.971 个百分点 / 相对 24.58%**。末轮 AP 提高 **9.492 个百分点**。末轮 Precision 略降而 Recall 明显提高，整体 AP 仍提升；P/R 是原生最佳 F1 工作点摘要，不能据此推导固定部署阈值下的误报数量。

两组都使用同一种 known-class 过滤验证，增益来自训练监督差异。在 matched epochs 上，修复组 **10/10 轮均优于控制组**，不依赖仅比较各自最好的单点。10 个轮次高度相关，不能当成 10 次独立重复实验。

| Epoch | control AP | masked AP | 差值（百分点） |
|---|---:|---:|---:|
{epoch_table}

![完成后的对照曲线](completed_comparison.png)

## 2. 比较有效性核查

- train/val/test 派生 JSON 与 P2 架构 SHA-256 相同；训练图 49,037 张，验证图 3,434 张。
- 实际初始 state_dict SHA-256 相同：`{data['comparison']['initial_model_sha256']}`。
- train/predict 参数一致；解析后的 args 仅 model/data/project/save_dir 路径不同；960、global batch 16、4 张 3090/组、nbs=64、seed、MuSGD、增强均一致。10 轮逐组 LR 序列一致。
- 两组每轮及最佳权重重载后均正确聚合 **7,573 GT**，共各 11 次验证检查。
- best/last 均通过十类顺序与 `[4,8,16,32]` 步长检查。当前相关服务器源码哈希与启动记录一致。

本次操作改变的是 unknown 类别负 BCE 项。屏蔽同时减少分类负损失总量，若需要进一步区分“消除错误负监督”与“整体负项权重降低”的贡献，应增加负项总权重匹配的对照；当前实验支持这套修改有效，但不足以唯一确定所有作用机制。

## 3. 改善覆盖多个类别

以下为各自 best.pt 最终重载复验日志中的 AP 约数，不是同一 epoch 的比较；日志只保留约 3 位有效数字。十类均有所改善，box 的改善仍较小。

| 类别 | control best.pt | masked best.pt | 差值（百分点，约） |
|---|---:|---:|---:|
{class_table}

## 4. 仍未解决的问题

masked 的 AP 从第 7 轮 **0.40399** 回落到第 10 轮 **0.38285**，相对回落 **5.23%**；control 从最佳 **0.32428** 回落到 **0.28793**，相对回落 **11.21%**。修复减轻但未消除后期退化。

修复组自身的验证分类损失从第 2 轮约 **1.982** 上升到末轮 **2.792**，说明后期验证趋势仍变差。由于两组分类损失定义不同，不能仅用二者 loss 数值大小证明效果；本报告主要依据相同协议下的 AP、Recall 和定义相同的 box loss。

当前 AP 为 **十类正图子集上的 known-class-filtered Ultralytics AP**，不是完整官方 EgoObjects API，也没有包含全部官方 5,696 张 val 图中的已验证负类图。本次只有一个随机种子；尚无多 seed 稳定性或独立测试集结论。与旧 80e run 的评估协议、batch、增强及调度不同，不直接相减归因。

## 5. 后续决策

1. 保留未知负项屏蔽修复；本次权重优先使用 masked 第 7 轮选出的 `best.pt`，无需再用末轮覆盖它。
2. 优先在全部官方 val 图和完整官方类别检测协议下复评两组最佳权重，保留源负类别信息；不要用已被全量训练包含的课程 val/test 证明泛化。
3. 若要确定稳定性，增加独立种子复验；若要进一步解释机制，再加负项权重匹配控制组。
4. 修复组已经出现后期回落，下一轮应独立比较更温和的学习率、早停或组均衡采样，不根据本次收益直接扩展到 80 epochs，也不将多个改动混在一起。

上述后续实验均尚未运行。本次仅完成已结束实验的只读审计、结果提取和分析。

服务器主记录：`~/ego_detection/outputs/20261019/egoobjects_federated_10e_controlled/comparison.json`。
修复组最佳权重：`~/ego_detection/outputs/20261019/egoobjects_federated_10e_controlled/masked/ultralytics/weights/best.pt`。
权重 SHA-256：`{arms['masked']['checkpoint_validation.json']['best']['sha256']}`。

本地证据：`completed_audit.json`、`matched_epoch_comparison.csv`、`completed_comparison.png`。
'''
(ROOT/'completed_analysis.md').write_text(report)
print(ROOT/'completed_analysis.md')
print(ROOT/'completed_comparison.png')
