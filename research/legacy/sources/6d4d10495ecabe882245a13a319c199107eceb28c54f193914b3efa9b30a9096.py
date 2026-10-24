from pathlib import Path
import csv
import json
import os

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(ROOT / 'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

snapshot = json.loads((ROOT / 'remote_snapshot.json').read_text())
audit = json.loads((ROOT / 'data_audit.json').read_text())
federated = json.loads((ROOT / 'federated_audit.json').read_text())
run_name, full = next((k, v) for k, v in snapshot.items() if 'egoobjects_course10' in k)
rows = full['rows']
best = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']))
with (ROOT / 'full_training_trajectory.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
epochs = [int(r['epoch']) for r in rows]
ax = axes[0, 0]
ax.plot(epochs, [float(r['metrics/mAP50-95(B)']) for r in rows], color='#b83e32', label='Full source: official val (3,434 positive images)')
ax.scatter([2], [0.25485], color='#b83e32')
ax.annotate('Peak: epoch 2, 0.25485', (2, 0.25485), (13, 0.29), arrowprops={'arrowstyle': '->'})
ax.set(title='Observed full-source validation trajectory', ylabel='Ultralytics mAP50-95 (not federated AP)', ylim=(0, 0.33))
ax = axes[0, 1]
for key, label, color in [('train/cls_loss', 'Train', '#246b97'), ('val/cls_loss', 'Validation', '#b83e32')]:
    ax.plot(epochs, [float(r[key]) for r in rows], label=label, color=color)
ax.set(title='Classification loss diverges', ylabel='Classification loss')
ax.legend()
ax = axes[1, 0]
for key, label, color in [('train/box_loss', 'Train', '#246b97'), ('val/box_loss', 'Validation', '#b83e32')]:
    ax.plot(epochs, [float(r[key]) for r in rows], label=label, color=color)
ax.set(title='Localization also loses generalization', ylabel='Box loss')
ax.legend()
ax = axes[1, 1]
for key, label, color in [('metrics/precision(B)', 'Precision', '#246b97'), ('metrics/recall(B)', 'Recall', '#b83e32')]:
    ax.plot(epochs, [float(r[key]) for r in rows], label=label, color=color)
ax.set(title='Recall falls while training loss improves', ylabel='Native validation metric', ylim=(0, 0.6))
ax.legend()
for ax in axes.flat:
    ax.set_xlabel('Epoch')
    ax.grid(alpha=0.2)
fig.suptitle('EgoObjects course10 / run 202610181703 / recorded on 2 x A800', fontsize=14)
fig.savefig(ROOT / 'training_diagnosis.png', dpi=180)
plt.close(fig)

trajectory_table = '\n'.join(
    '| ' + ' | '.join([r['epoch'], r['metrics/mAP50-95(B)'], r['metrics/recall(B)'], r['train/cls_loss'], r['val/cls_loss']]) + ' |'
    for r in rows if int(r['epoch']) in [1, 2, 10, 20, 40, 60, 80]
)
subset_table = '\n'.join(
    f"| {k.split('/')[-1]} | {v['parameters.json']['train']['lr0']} | {v['parameters.json']['train']['momentum']} | {v['logs/metrics.json']['bbox_mAP_50_95']:.3f} |"
    for k, v in snapshot.items() if v.get('logs/metrics.json')
)
unknown_table = '\n'.join(
    f"| {split} | {federated[split]['unknown_image_class_pairs']:,} / {federated[split]['total_image_class_pairs']:,} | {federated[split]['unknown_image_class_pairs'] / federated[split]['total_image_class_pairs']:.2%} |"
    for split in ['train', 'val']
)

report = f'''# 2026-10-18 EgoObjects 全量训练诊断

审计日期：2026-10-19。通过 SSH 只读核查 `sujunhang@3090-server:~/ego_detection`。未启动训练、推理或修改服务器文件；只在本地 `outputs/analysis/20261018_egoobjects_audit/` 保存证据与分析。

## 核心判断

目标 run 为 `{run_name}`。训练完整完成，属于验证性能随训练退化，而非运行崩溃。优先问题是联邦式标注被转换为普通全监督 YOLO 标签、验证协议不匹配，以及课程数据与官方划分混用。跨拍摄组/实例泛化不足有直接证据；其与标注语义问题各贡献多少，需要控制实验量化。当前证据不支持把主因归结为显存、AMP、MuSGD 本身或 P2 必然失效。

## 1. 实际训练记录

- 开始：10 月 18 日 17:03；完成：10 月 19 日 10:01，北京时间。训练日志记载 16.889 小时。
- 日志及 `environment.txt` 显示训练硬件是 **2 × A800-SXM4-80GB**，训练路径位于 `/hpc2ssd/JH_DATA/spooler/...`；3090-server 当前存有这份结果。不能把存放主机当作原训练硬件。
- YOLO26X-P2，检测步长 `[4,8,16,32]`；960 输入，80 epochs，seed 3407，global batch 32（16/GPU）。
- 实际优化器日志：`MuSGD(lr=0.005, momentum=0.937)`；weight decay 0.0005；warmup 3 epochs；`warmup_bias_lr=0.1`；`nbs=64`；`close_mosaic=5`。
- 这里“全量”是官方源数据中保留课程十类正样本：train **49,037 图 / 104,398 框**；val **3,434 / 7,573**；test **17,596 / 38,579**。不是全部 638 元数据类别，也未保留所有无十类正框的图。
- `manifest.status=completed`；best/last 重载、类别顺序、步长检查均通过。CSV 80 行全部为有限数值，日志未显示 OOM/NaN/异常中断。

## 2. 轨迹：第 2 轮以后持续退化

| Epoch | 原生 mAP50-95 | Recall | Train cls loss | Val cls loss |
|---|---|---|---|---|
{trajectory_table}

最佳原生 mAP 第 2 轮 **0.25485**，末轮 **0.13231**，下降 **12.254 个百分点 / 相对 48.1%**。最佳原生 checkpoint 的训练末尾复验约为 P=0.441、R=0.410、AP50=0.348、AP=0.255。其 shelf/box/chair AP 分别约 0.0532/0.0822/0.144，plate 为 0.495，类别差异很大。

训练 box loss 从 1.938 降到 0.334，而验证 box loss 末轮为 1.359。训练分类损失从 5.112 降到 0.115，验证分类损失从 2.672 升到 5.595。下降发生在关闭 mosaic 的第 76 轮之前；关闭 mosaic 不是起因。召回率同步下降，说明不能把全部退化仅解释为 AP 计算偏差。

![训练诊断](training_diagnosis.png)

上述 AP 是 **Ultralytics 普通检测协议**，不是官方 federated AP。`best.pt` 是该原生协议下的最佳；换成正确协议后，最佳 checkpoint 排名仍待复核。best SHA-256：`726d75d60bb77ba85f279abd642897bb39478ed68fca6ce9ad46a514168df219`。

## 3. 原因按证据强度排序

### A. 已确认：标注语义与训练/验证机制不匹配，优先修正

原始数据带 `neg_category_ids`，未标类别不能一律解释为不存在。官方评估会忽略既不在正标注中、也未经确认不存在的类别预测。当前转换在 `src/ego_detection/egoobjects_data.py:183–190` 仅保存图像尺寸、十类框与普通 YOLO 标签，丢失负类别/非穷尽标注信息；当前安装的 Ultralytics loss 在全部类别上累加 BCE，未读取每图的已验证类别掩码。

实测“未知图像—类别对”（不在十类正标注中，也不在十类已验证负类别中）：

| 集合 | 未知对 / 全部图像—类别对 | 占比 |
|---|---|---|
{unknown_table}

这说明 **83% 左右的图像—类别组合没有正负确认**，不意味着 83% 的框标错或漏标。普通训练会对未知类别的预测施加负监督；普通验证会把部分未知类别预测算作误报。这是明确的协议缺陷，符合训练损失变好、跨组召回变差的机制，但其因果贡献尚未通过修复前后实验测量。

依据：[EgoObjects 论文的联邦标注及类别检测协议](https://arxiv.org/html/2309.08816#S3.SS3)；[官方 evaluator `_prepare` 与 ignore 逻辑](https://github.com/facebookresearch/EgoObjects/blob/main/egoobjects_api/eval.py#L708-L736)。

### B. 已确认：课程集与官方集不是同一验证问题

按原始 image ID 精确核查：课程 train 10,000 张、val 1,000 张、test 2,000 张，**全部属于本次 full-source train**。原始训练 JSON 的 SHA-256 与该次保存的指纹一致，因此是同一份源数据，不是通过目录名称推断。

所以本次模型不能再用课程 val/test 证明泛化；课程 test 图甚至已有标注参与梯度更新。是否允许用于课程提交须按课程规定决定；本报告不推测规定。单纯对这次权重做课程 val 重测也不能消除污染。

课程原 train/val 有 **244 个拍摄组重合**（val 共 245 组），train/test 有 **272 个组重合**（test 共 273 组）。官方十类 train 为 632 组、val 为 262 组，二者 **0 组重合**；目标十类实例 ID 也 **0 重合**（train 2,817 个，val 1,051 个）。旧课程高 AP 更接近已见拍摄组内评估，新验证考察未见拍摄组及实例，不能把两者相减当成“加数据后的退步”。

同日课程子集实验仅作背景：

| Run | MuSGD lr0 | momentum | 课程 evaluator AP |
|---|---|---|---|
{subset_table}

这些结果稳定在 0.876–0.878，但它们与全量 run 的数据、验证协议、GPU 和每卡 batch 不同，不能作为 MuSGD 或数据规模的因果对照。

### C. 强关联：跨组过拟合与冗余帧；不能靠再堆 epochs 解决

验证性能早早见顶，训练/验证损失长期背离，且 full-source 的 49,037 图来自 632 个拍摄组；帧数增长并不等于独立场景同比增长。同 batch/nbs 下，全量每 epoch 的更新量约为 10k 子集的 4.9 倍，直接沿用 80 epochs 会显著增加总更新数。这能解释训练日程应重新标定，但不是已经验证的单一根因。

### D. 次级待测：P2 初始化和 warmup

预训练仅 `Transferred 709/1370 items`，表明并非整个 P2 网络都继承预训练参数。该计数是 state-dict 项目数，不能当作参数量比例。相同预训练 SHA-256、相同 transfer 计数的课程实验仍可收敛，因此它不是这次全量失败的独有解释。

`warmup_bias_lr=0.1`，第 1/2 轮 bias 相关 LR 组约 0.0718/0.0432，相对配置 lr0 较高，可作为后续稳定性变量；日志没有梯度爆炸或 NaN，不能直接断言学习率过大。

### 已检查但未发现直接故障证据

- 十类原始 ID、模型索引及 checkpoint names 一致；category fallback 次数为 0。
- train/val/test 各抽查 101 份实际 YOLO 标签，与派生 COCO 的 xywh→归一化中心坐标转换一致，合计 **303 份，0 不匹配**。不是全面目视检查，也没有证明所有原始框完整。
- train 裁边 17,663 框，实际丢弃 18 框；val 裁边 1,151 框，丢弃 0。裁边本身没有构成坐标全面失效的证据。
- 10 月 19 日生成的课程提交使用 best.pt，但 `conf=0.25`，不是保存配置中的 0.001。这会截断低分检测，可能另行损害 AP/召回；它不能解释此前 80 轮训练轨迹。没有读取到公开测试真值分数。
- 另一条 `202610181257` 记录停在 training，未生成结果 CSV；它是同日课程子集启动记录，不是本次已完成的全量 run。

## 4. 下一步方案：按先后顺序

### P0：先建立可信评估与数据边界，不新增长训练

1. 明确目标：课程十类比赛与官方未见组泛化分别维护数据/评估记录。课程路线保留课程原 train，避免把 val/test 及其标注用于训练；官方路线继续采用官方 train/val，不能以课程 val 选模型。
2. 对现有 **best.pt 和 last.pt** 在相同官方 val 上各推理一次：固定 `imgsz=960, conf=0.001, max_det=100`、类别映射与图像集合。先在已有 3,434 图上并列计算普通 AP 和 federated AP，隔离评估协议影响；再扩到官方全部 5,696 val 图，纳入对十类没有正框但有已验证负类别的图。两阶段结果分开报告。
3. 评估时映射回原始类别 ID，保留原始负类别和可用的 `not_exhaustive_category_ids`。同时报告 AP50/AP75、每类 AP、召回、FP/FN 诊断；官方 size 指标为相对框尺度，不要与课程 COCO 绝对面积 AP_S 混作同指标。
4. 如 last 在正确协议下仍大幅差于 best，可确认退化不仅是 checkpoint 选择协议偏差。没有每轮 checkpoint 时，不能凭现有 CSV 恢复全部 epoch 的 federated AP。

### P1：修复部分标注监督，先做短控制实验

1. 保留每图“已穷尽正类 / 已验证负类 / 未知类”信息。分类损失对未知类的负项置零；GT 正项始终保留；box 回归仍只使用正框。检查正负冲突时以正 GT 为准并记录冲突；有非穷尽正类时还需避免把其未匹配候选当可靠负样本。
2. YOLO26 的 one-to-many、one-to-one 两条检测损失都要应用一致规则，并检查 DDP、collate、增强后的掩码传递。mosaic/mixup 不能简单把某一张图的 known mask 套到整幅拼图；应传递区域来源掩码。
3. 为降低首轮实现复杂度，可先让**两组对照都关闭 mosaic/mixup/cutmix**：U 为原 BCE，M 为带未知类掩码的 BCE，其余数据、架构、初始化、优化器、batch、seed、epoch/更新预算及正确验证全部一致。先跑 10–15 epochs，并保存每轮权重。这是排查实验，非已验证最优设置；它与原 80e 的差异不能全部归因于 mask。
4. 先做微型梯度检查：未知类负项梯度为零，已验证负类能被压低，GT 正类仍有梯度；再做 20–50 图可过拟合检查。验收重点是修复后验证分类损失/召回和跨组 AP 是否改变，而非训练 loss 数值更小。

### P2：语义修复有效后，再逐项改善泛化

- 固定有效监督与正确评估，先单独比较当前 lr0 0.005 与 0.001；同一短预算、warmup/动量/decay/初始化固定。再独立测试 `warmup_bias_lr=0.0`。这些是候选值，不保证提高 AP。
- 同架构对比 COCO→P2 初始化与已有十类 P2 checkpoint 初始化；后者仅在数据边界合法且不含当前 held-out 图像/组时使用。与换优化器或降 LR 分开比较。
- 做按 group/video/instance 均衡采样、每段视频间隔取帧，降低同组重复曝光；检查类级组覆盖，不能只按框数均衡。
- 先以 10–20 epochs 的跨组验证观察趋势，按正确指标早停并保存最佳权重；趋势改善后再延长，避免再无条件花约 17 小时跑 80 轮。
- mask + 合理日程仍不改善，再比较非 P2 或较小模型，以及正则化/增强变量；每次只改变一个因素。

## 5. 证据与复核边界

- `remote_snapshot.json`：六条同日记录的配置、状态、指标、CSV 和日志片段。
- `data_audit.json`：远程当前适配器源码副本、类别/组/课程数据对应关系。
- `federated_audit.json`：原始 JSON 指纹、未知类比例、实例交叉、303 份标签抽查、当前 BCE 源码片段。
- `full_training_trajectory.csv`、`training_diagnosis.png`：本次 run 的实际 80 轮轨迹。

本次完成的是记录与数据语义审计，尚未执行正确协议重评、梯度掩码修复、控制训练或新 CUDA 推理；不能宣称任何改进已经带来 AP 提升。远程当前源码与原始训练时源码未保存完整 commit/diff 对照，因此源码结论与保存的派生文件/日志交叉验证后使用。
'''
(ROOT / 'analysis.md').write_text(report)
print(ROOT / 'analysis.md')
print(ROOT / 'training_diagnosis.png')
