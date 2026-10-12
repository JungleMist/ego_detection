# YOLO26X 训练集信息增强对照

以 `configs/experiments/yolo26/yolo26x_80e_960p_p2.yaml` 为对照，每份 YAML 只改变一个训练增强参数：

| 配置 | 唯一改动 | 要检验的问题 |
| --- | --- | --- |
| `yolo26x_80e_960p_p2_mosaic_05.yaml` | `train.mosaic: 0.5`（默认 1.0） | 减少四图拼接是否有利于原图中的小目标和定位 |
| `yolo26x_80e_960p_p2_scale_03.yaml` | `train.scale: 0.3`（默认 0.5） | 减少随机缩小是否能保留更多目标细节 |

`architecture` 使用相对于本目录的路径；训练器会把该文件解析为同一个 P2 架构。其余配置保持基线一致，包括 `close_mosaic: 5`、随机种子、训练轮数和推理阈值。

在相同 GPU 数、数据指纹和软件环境下，先运行基线，再分别运行两个对照：

```bash
bash scripts/run_yolo26.sh --config configs/experiments/yolo26/yolo26x_80e_960p_p2.yaml --gpus 4
bash scripts/run_yolo26.sh --config configs/experiments/data_enhance/yolo26x_80e_960p_p2_mosaic_05.yaml --gpus 4
bash scripts/run_yolo26.sh --config configs/experiments/data_enhance/yolo26x_80e_960p_p2_scale_03.yaml --gpus 4
```

可以用 `CUDA_VISIBLE_DEVICES` 指定物理显卡；`--gpus` 是可见显卡中的使用数量。输出位于 `outputs/<日期>/<配置文件名>/<运行时间>/`。比较 `evaluation/val_metrics.txt`、`evaluation/per_class_ap.csv`，并查看 `ultralytics/train_batch*.jpg` 中实际增强效果。整体 AP、AP75、AP_S 和 bottle/chair/box 的逐类 AP 应一起判断；验证集只有 51 个 COCO-small 标注，不能仅凭 AP_S 决策。

目标周围裁剪、错例标注复核、真实样本补充和困难背景采样需要先生成或核验新的训练数据，不能仅添加 Ultralytics YAML 参数实现。准备好带 `train.json`、`val.json`、`test.json`、`images/` 和匹配 `labels/` 的派生数据集后，可对上述配置使用 `--data-root <派生数据目录>`；保持验证集和测试集内容、类别映射与基线一致，并检查图像或场景组是否泄漏。不要修改 `resource/data/` 中的原始标注。
