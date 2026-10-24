# 顺序策略探索（2026-10-23）

本实验全部在 sujunhang@3090-server 的 /home/sujunhang/ego_detection 执行。
新增文件和结果仅写服务器；保留原始标注、历史训练及预测。未上传竞赛提交。

## 冻结基线与选择边界

- 单模型：X1，YOLO26X seed 2077，课程验证 AP=0.8829375242429044。
- 最新严格来源融合：20261023_expanded_wbf，课程验证 AP=0.9012140701493425。
- 沿用 group_id / seed 3407：搜索 563 图，确认 437 图。
- 配方只按搜索区选择，确认前保存 frozen.json；确认区作保留/回退检查。
- 验证图已参与历史选模和多轮探索，确认结果是内部诊断，不能当作外部泛化。
- 不使用测试标签或 Public 榜单调整参数。

## 顺序与网格

1. 同一 X1 checkpoint，800/960/1152 × 原图/水平翻转；验证 960 原图逐项复现。
   比较尺度、翻转、全部视图，WBF IoU 0.75/0.85/0.9/0.925，
   max/box_and_model_avg/absent_model_aware_avg，输入 conf=0.001、max_det=100、FP32。
2. 仅向 X1/X3/L1 扩展冻结的视图配方；与最新 11 源基线比较分层和平铺融合。
   平铺时每个 checkpoint 的总权重保持不变；比较 IoU 0.875/0.925/0.95、
   box_and_model_avg/absent_model_aware_avg。不把视图数直接当模型权重。
3. 固定第二阶段配方，先保留全部 WBF 簇，再按同类最大 IoU 支持度调整分数。
   分组为全部 YOLO 与全部 MMDetection；组权重 2:1 / 4:1，
   指数 0.25/0.5/1，支持度下限混合 0/0.5，最终每图 top-100。
   支持度是相关预测上的启发式，不是框正确概率。
4. 固定上述配方，做候选池与匹配训练对照。
   - X1 输入：conf/max_det = 0.0001/100、0.001/300、0.0001/300。
     如 X1 使用 TTA，则对相同视图作相同改变。
   - R1：score_thr 0.05/0.001 × hard/linear soft-NMS × 中间输出 100/300。
     RPN 保持原设定；最终融合仍 top-100。
   - 继续训练四分支：control、weak_augmentation、cosine、multi_scale。
     统一从 X1 best checkpoint 初始化，15 epochs、patience=0、seed=2077、
     960 输入、global batch=32、8 GPU、MuSGD lr0=0.0005、
     momentum=0.937、weight_decay=0.0005、warmup=0、nbs=64。
     weak 分支关闭 Mosaic（MixUp/CopyPaste 本来为零）；
     cosine 只启用 cos_lr；
     multi_scale 只设为 0.2（相对 960 的 ±20%）。
     其他参数与控制分支一致，native best.pt 再作统一 FP32 课程推理。
     这比较的是相同预算的继续训练策略，不是完整从预训练开始的训练消融。
   - 预先规定训练分支加入现有冻结系统的权重只比较 0.25/0.5/1。
     不按确认分数改权重或增加网格。

每阶段不通过搜索/确认双区增益检查时回退该阶段基线，仍继续后续预定实验。
失败必须写 status.json / manifest.json，不把 PID 或训练启动当结果。

## 程序与状态

- scripts/strategy_exploration.py：TTA / MMDetection 推理、坐标逆变换、严格指纹和排序。
- scripts/run_strategy_exploration.py：顺序调度、冻结搜索、确认、最终导出。
- scripts/train_strategy_branch.py：匹配继续训练。
- configs/experiments/inference_sweep/strategy_exploration_20261023.json：首轮冻结网格。
- outputs/analysis/20261023_strategy_exploration/status.json：当前阶段。
- outputs/analysis/20261023_strategy_exploration/report.md：逐阶段结果。
- outputs/analysis/strategy_preflight_20261023/sequential.log：主进程日志。

从已有完整阶段恢复（拒绝静默覆盖失败或不匹配的推理目录）：

    export PATH=/home/sujunhang/.local/bin:$PATH
    export PYTHONPATH=scripts:src
    outputs/analysis/four_seed_wbf_20261022_env/bin/python \
      scripts/run_strategy_exploration.py --through 4

最终配方在读取新测试预测之前写 frozen_final_recipe.json。
最终检查 val/test 权重与推理参数一致、CSV/JSON 逐项一致、2000 行、
合法类别/坐标/分数、每图最多100框，以及各源权重/元数据/预测 SHA256。
