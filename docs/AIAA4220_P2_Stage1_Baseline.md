# AIAA 4220 Project 2 — Stage 1: Baseline 工程方案

> **目标**：在不追求极限 Kaggle 分数的前提下，建立一个**可训练、可验证、可推理、可提交、可复现、可扩展**的 EgoObject Detection baseline 工程，为后续 Stage 2 Error Analysis 和 Stage 3 Model Improvement 提供稳定基础。
>
> **参考材料**：课程提供的 Kaggle `data.html` / resource README，以及 AIAA 4220 Project 2 课程说明。
>
> **Stage 1 核心原则**：先保证整个 pipeline 正确，再追求性能。

---

## 1. Stage 1 的完成标准

Stage 1 不以“最高 mAP”为主要目标，而以端到端工程闭环为目标。

完成 Stage 1 时，应满足：

- [ ] 能从一个全新 Python 环境完成依赖安装；
- [ ] 能验证数据集结构、COCO annotation schema 和类别映射；
- [ ] 能可视化若干训练样本及 bounding boxes；
- [ ] 能使用课程提供的 baseline configuration 完成训练；
- [ ] 能从 checkpoint 对 validation set 生成预测；
- [ ] 能调用课程提供的 `eval.py` 得到 COCO-style metrics；
- [ ] 能输出 AP@0.5、AP@0.75、AP@0.5:0.95 和 per-class AP；
- [ ] 能生成 test set prediction；
- [ ] prediction 的 `image_id`、`category_id`、`bbox` 和 `score` schema 正确；
- [ ] 每次实验都有独立的 experiment directory；
- [ ] experiment directory 中保存 config、seed、环境版本、日志、checkpoint、prediction 和 metrics；
- [ ] 同一代码版本 + 同一数据版本 + 同一 config 可以重新运行；
- [ ] 后续能够在不修改核心训练代码的情况下增加新的模型、augmentation、optimizer 和训练 schedule。

建议把 Stage 1 的目标表示为：

```text
Dataset
  ↓
Sanity Check
  ↓
Baseline Config
  ↓
Training
  ↓
Validation Inference
  ↓
Official Evaluation
  ↓
Test Inference
  ↓
Submission Validation
```

---

# 2. 已知数据与课程资源

根据课程提供的 `data.html`，项目使用 EgoObjects 数据集的一个子集，任务为第一视角的 2D object detection。

## 2.1 Dataset structure

课程提供的结构为：

```text
resource/
├── data/
│   ├── images/
│   │   ├── train/        # 10,000 images
│   │   ├── val/          # 1,000 images
│   │   └── test/         # 2,000 images
│   ├── labels/           # auto-generated YOLO-format labels
│   ├── train.json        # COCO annotations
│   ├── val.json          # COCO annotations
│   ├── test.json         # test metadata, no labels
│   └── dataset.yaml      # Ultralytics-compatible dataset config
│
├── mm/                   # MMDetection implementation
├── eval.py               # official COCO-style evaluator
└── README.md
```

数据规模：

| Split | Images | Ground Truth |
|---|---:|---|
| train | 10,000 | Yes |
| val | 1,000 | Yes |
| test | 2,000 | No |

主要 annotation format：

```text
COCO JSON
```

同时提供：

```text
YOLO-format labels
dataset.yaml
```

因此后续模型可以在 **MMDetection** 与 **Ultralytics/YOLO** 之间切换，而不需要重新设计整个数据层。

---

## 2.2 一个必须首先检查的数据问题

课程页面写明：

> Categories: 10 predefined object classes

但页面列出的类别名称只有：

```text
Box
book
bottle
chair
mug
door
shelf
plate
sofa
```

即页面文字只明确列出了 **9 个名称**。

因此：

> **不要手工把这 9 个名称写死为类别定义，也不要猜测缺失的第 10 类。**

Stage 1 中应直接读取以下文件中的 authoritative category metadata：

```text
data/train.json -> categories
data/val.json   -> categories
data/dataset.yaml
```

然后检查：

```text
category count
category_id
category name
train/val mapping consistency
YOLO class index mapping
```

训练、验证和 submission 全部以数据文件中的实际映射为准。

---

# 3. Baseline 模型选择

课程提供了两个明确 baseline。

## 3.1 Baseline A — Faster R-CNN

课程配置：

```text
mm/config/faster-rcnn_r50_fpn_giou_20e.py
```

结构：

```text
Faster R-CNN
    +
ResNet-50 backbone
    +
Feature Pyramid Network (FPN)
    +
GIoU localization loss
```

课程给出的 validation reference：

```text
AP@0.5:0.95 ≈ 0.759
```

### 为什么建议它作为 Stage 1 主 baseline

Faster R-CNN 是一个适合工程基线的选择：

- architecture 成熟；
- two-stage pipeline 容易理解；
- MMDetection 支持稳定；
- debugging 相对直接；
- detection head、backbone、FPN、augmentation 等模块容易独立替换；
- 课程已经提供针对该数据集的 config。

因此建议定义：

```text
baseline_v1 = Faster R-CNN R50-FPN + GIoU + 20 epochs
```

Stage 1 首先完整复现这个 baseline。

---

## 3.2 Baseline B — Deformable DETR

课程配置：

```text
mm/config/deformable-detr_r50.py
```

结构：

```text
ResNet-50
    +
Deformable Attention
    +
Transformer Detector
```

课程给出的 validation reference：

```text
AP@0.5:0.95 ≈ 0.788
```

Stage 1 中建议将它作为：

```text
secondary reference baseline
```

而不是一开始就同时大规模调参。

推荐顺序：

```text
Faster R-CNN
    ↓
确认整个工程 pipeline 正确
    ↓
Deformable DETR
    ↓
确认 framework 能无缝切换 model config
```

如果两个模型都可以通过同一套脚本训练、评估和记录实验，说明工程抽象基本合理。

---

# 4. 工程目录设计

## 4.1 设计原则

不要直接在课程提供的：

```text
resource/mm/
```

中不断修改源文件。

更推荐：

```text
课程资源 = immutable upstream
自己的代码 = orchestration + configs + validation + experiment management
```

即：

```text
Course Resource
      ↑
      │ reuse
      │
Project Wrapper
 ├── config overlay
 ├── scripts
 ├── validation
 ├── logging
 └── experiment outputs
```

这样后续升级 baseline 时，不会破坏原始 reference implementation。

---

## 4.2 推荐 repository structure

```text
egoobject-project/
│
├── README.md
├── .gitignore
├── pyproject.toml
├── requirements/
│   ├── course.txt
│   ├── dev.txt
│   └── requirements-lock.txt
│
├── resource/                         # 课程提供内容，尽量保持原样
│   ├── data/
│   ├── mm/
│   ├── eval.py
│   └── README.md
│
├── configs/
│   ├── baseline/
│   │   ├── faster_rcnn_r50_fpn_giou_20e.py
│   │   ├── deformable_detr_r50.py
│   │   ├── yolo26s_20e.yaml / yolo26m_20e.yaml
│   │   ├── yolo26l_20e.yaml / yolo26x_20e.yaml
│   │   └── _base_/
│   │
│   └── experiments/
│       ├── faster_rcnn/
│       ├── deformable_detr/
│       ├── yolo26/
│       └── data_enhance/
│
├── src/
│   └── egoobject/
│       ├── __init__.py
│       │
│       ├── data/
│       │   ├── validate_coco.py
│       │   ├── fingerprint.py
│       │   └── category_map.py
│       │
│       ├── evaluation/
│       │   ├── validate_predictions.py
│       │   └── summarize_metrics.py
│       │
│       ├── experiment/
│       │   ├── manifest.py
│       │   └── collect_env.py
│       │
│       └── utils/
│           ├── paths.py
│           └── reproducibility.py
│
├── scripts/
│   ├── check_data.sh
│   ├── train.sh
│   ├── eval_val.sh
│   ├── infer_test.sh
│   ├── run_baseline.sh
│   └── freeze_env.sh
│
├── tests/
│   ├── test_coco_schema.py
│   ├── test_category_mapping.py
│   ├── test_prediction_schema.py
│   └── test_bbox_conversion.py
│
├── outputs/
│   ├── exp001_frcnn_seed3407/
│   └── ...
│
└── docs/
    ├── experiments.md
    └── troubleshooting.md
```

---

# 5. 配置驱动，而不是代码驱动

实验的主要变化应通过 config 控制：

```text
model
dataset
augmentation
resolution
optimizer
learning rate
batch size
epochs
scheduler
seed
checkpoint
```

而不是在训练脚本里写：

```python
if exp_name == "exp03":
    ...
elif exp_name == "exp04":
    ...
```

应尽量形成：

```text
stable training code
        +
experiment-specific config
```

例如：

```text
configs/
├── baseline/
│   ├── faster_rcnn_r50_fpn_giou_20e.py
│   └── _base_/
│
└── experiments/
    ├── faster_rcnn/
    ├── deformable_detr/
    ├── yolo26/
    └── data_enhance/
```

这对后续 ablation study 非常重要。

---

# 6. Baseline config overlay

不建议直接修改课程原始 config。

可以建立一个 wrapper config：

```python
# configs/baseline/faster_rcnn_r50_fpn_giou_20e.py

_base_ = [
    "../../resource/mm/config/faster-rcnn_r50_fpn_giou_20e.py"
]

# 固定 baseline seed
randomness = dict(
    seed=3407,
    diff_rank_seed=False,
    deterministic=True,
)

# 独立输出目录
work_dir = "./outputs/faster_rcnn_r50_fpn_giou_20e_seed3407"
```

后续实验只需要继续继承：

```python
# configs/experiments/faster_rcnn/exp002_frcnn_highres.py

_base_ = [
    "../../baseline/faster_rcnn_r50_fpn_giou_20e.py"
]

# Only override the component under study.
# 例如 input scale / train pipeline。
```

原则：

> 一个 experiment config 尽量只修改当前实验所研究的变量。

这样才能做 controlled comparison。

---

# 7. Data Layer 设计

Stage 1 应先完成数据检查，再开始训练。

## 7.1 Dataset source of truth

优先级建议：

```text
COCO JSON categories
    >
dataset.yaml
    >
README / webpage textual class list
```

原因是训练和 evaluation 最终依赖 annotation 中的实际 IDs。

---

## 7.2 必须检查的 invariants

### Image

检查：

```text
image id unique
file_name exists
width > 0
height > 0
no accidental duplicate entries
```

### Annotation

检查：

```text
annotation id unique
image_id exists
category_id exists
bbox length == 4
bbox width > 0
bbox height > 0
bbox finite
```

COCO bbox 格式为：

```text
[x_min, y_min, width, height]
```

不是：

```text
[x1, y1, x2, y2]
```

这是最常见的 prediction-format bug 之一。

---

## 7.3 Category mapping

不要假设：

```text
category_id == zero-based model class index
```

COCO 的 `category_id` 不保证是：

```text
0, 1, 2, ..., C-1
```

因此建议显式维护：

```python
dataset_category_id -> model_class_index
model_class_index   -> dataset_category_id
```

例如：

```python
category_ids = sorted(category["id"] for category in coco["categories"])

dataset_to_model = {
    category_id: index
    for index, category_id in enumerate(category_ids)
}

model_to_dataset = {
    index: category_id
    for category_id, index in dataset_to_model.items()
}
```

submission/export 时必须把 internal class index 映射回：

```text
dataset category_id
```

---

## 7.4 Split integrity

至少检查：

```text
train vs val filenames
train vs test filenames
val vs test filenames
```

是否存在异常重叠。

如果存在，需要先确认这是 dataset design 还是 accidental leakage。

---

# 8. Dataset fingerprint

为了保证实验真正可复现，每次 run 应记录数据版本。

最低成本方案：

```text
SHA256(train.json)
SHA256(val.json)
SHA256(test.json)
SHA256(dataset.yaml)
```

例如：

```python
import hashlib
from pathlib import Path


def sha256_file(path: str) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


for file in [
    "resource/data/train.json",
    "resource/data/val.json",
    "resource/data/test.json",
    "resource/data/dataset.yaml",
]:
    print(file, sha256_file(file))
```

将结果写入：

```text
outputs/<run_id>/dataset_fingerprint.json
```

这样未来即使文件被意外修改，也可以发现。

---

# 9. 数据可视化是 mandatory sanity check

课程提供：

```text
mm/browse_dataset.py
```

课程示例：

```bash
cd resource/mm

python browse_dataset.py \
  config/faster-rcnn_r50_fpn_giou_20e.py \
  --output-dir vis
```

Stage 1 至少人工检查：

```text
20–50 张 images
```

重点看：

```text
bbox 是否与物体对齐
category 是否正确
tiny objects 是否合理
是否存在明显 annotation noise
是否存在 bbox 越界
是否存在极端 aspect ratio
```

不要在没有可视化 annotation 的情况下直接开始长时间训练。

---

# 10. 依赖与环境管理

## 10.1 课程明确给出的核心依赖

课程 README 给出的版本为：

```text
mmengine == 0.10.7
mmcv     == 2.1.0
mmdet    == 3.3.0
```

安装工具：

```text
openmim
```

evaluation dependency：

```text
pycocotools
```

课程示例：

```bash
pip install openmim

mim install \
  mmengine==0.10.7 \
  mmcv==2.1.0 \
  mmdet==3.3.0

pip install pycocotools
```

---

## 10.2 建议的 dependency 分层

### `../requirements/course.txt`

```text
openmim
mmengine==0.10.7
mmcv==2.1.0
mmdet==3.3.0
pycocotools
```

### `requirements/dev.txt`

建议仅加入工程工具：

```text
pytest
ruff
tensorboard
psutil
```

可选：

```text
pandas
tabulate
```

用于实验结果汇总。

---

## 10.3 PyTorch / CUDA 的处理

课程 `data.html` 没有指定：

```text
Python
PyTorch
torchvision
CUDA toolkit
NVIDIA driver
```

因此不应凭空把某个版本写成“课程官方版本”。

工程上应该：

1. 根据目标机器的 NVIDIA driver / CUDA compatibility 安装 PyTorch；
2. 确保它与 `mmcv==2.1.0` 的 binary compatibility 正常；
3. 环境验证通过后立即执行：

```bash
pip freeze > requirements/requirements-lock.txt
```

Stage 1 后：

```text
requirements/course.txt
```

用于表达**设计依赖**；

```text
requirements/requirements-lock.txt
```

用于表达**本次实验的确切环境**。

---

# 11. 环境信息必须保存

每次 experiment 都应该自动保存：

```text
Python version
PyTorch version
torchvision version
CUDA runtime
CUDA available
GPU model
GPU count
NVIDIA driver
MMEngine version
MMCV version
MMDetection version
pycocotools version
OS
Git commit
Git status
```

建议输出：

```text
outputs/<run_id>/environment.txt
```

示例脚本：

```python
# src/egoobject/experiment/collect_env.py

import platform
import subprocess

import torch
import mmcv
import mmengine
import mmdet


def shell(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


print(f"OS: {platform.platform()}")
print(f"Python: {platform.python_version()}")

print(f"PyTorch: {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")

for index in range(torch.cuda.device_count()):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")

print(f"MMCV: {mmcv.__version__}")
print(f"MMEngine: {mmengine.__version__}")
print(f"MMDetection: {mmdet.__version__}")

print(f"Git commit: {shell(['git', 'rev-parse', 'HEAD'])}")
print(f"Git status:\n{shell(['git', 'status', '--short'])}")
```

---

# 12. Random seed 与 deterministic setting

至少固定：

```text
Python random
NumPy
PyTorch
MMEngine
DataLoader
```

MMEngine config 建议：

```python
randomness = dict(
    seed=3407,
    diff_rank_seed=False,
    deterministic=True,
)
```

另外：

```bash
export PYTHONHASHSEED=3407
```

需要注意：

> 固定 seed 不等于所有 GPU / CUDA / driver / distributed training 环境都能获得 bitwise-identical output。

因此工程目标应定义为：

```text
configuration reproducibility
+
environment traceability
+
statistically stable result
```

而不是要求不同硬件平台得到完全相同的每一个 floating-point value。

---

# 13. Experiment ID 规范

不要把所有实验都输出到：

```text
work_dirs/latest/
```

推荐：

```text
exp001_frcnn_r50_fpn_giou_seed3407
exp002_frcnn_highres_seed3407
exp003_frcnn_aug_v2_seed3407
exp004_deformable_detr_seed3407
```

格式：

```text
expNNN_<model>_<main-change>_seed<seed>
```

一个实验只表达一个主要变化。

---

# 14. 每个 run 的 artifact layout

推荐：

```text
outputs/
└── exp001_frcnn_r50_fpn_giou_seed3407/
    ├── config.py
    ├── command.txt
    ├── environment.txt
    ├── git.txt
    ├── dataset_fingerprint.json
    ├── manifest.json
    │
    ├── logs/
    │   ├── train.log
    │   └── metrics.json
    │
    ├── checkpoints/
    │   ├── epoch_01.pth
    │   ├── ...
    │   └── epoch_20.pth
    │
    ├── predictions/
    │   ├── val_bbox.json
    │   └── test_bbox.json
    │
    ├── evaluation/
    │   ├── val_metrics.txt
    │   └── per_class_ap.csv
    │
    └── visualizations/
        └── ...
```

至少不能丢失：

```text
effective config
checkpoint
validation prediction
metrics
environment
seed
git commit
```

---

# 15. Experiment Manifest

推荐每次实验保存：

```json
{
  "experiment_id": "exp001_frcnn_r50_fpn_giou_seed3407",
  "stage": "baseline",
  "model": "faster_rcnn_r50_fpn_giou_20e",
  "seed": 3407,
  "config": "configs/baseline/faster_rcnn_r50_fpn_giou_20e.py",
  "dataset": {
    "train": "resource/data/train.json",
    "val": "resource/data/val.json",
    "test": "resource/data/test.json"
  },
  "git_commit": "<commit>",
  "dirty_worktree": false,
  "gpu_count": 4,
  "status": "completed"
}
```

后续可以自动把所有 manifest + metrics 聚合成 experiment table。

---

# 16. Training Pipeline

## 16.1 课程提供的 4-GPU baseline

课程示例：

```bash
cd resource/mm

bash tools/dist_train.sh \
  config/faster-rcnn_r50_fpn_giou_20e.py \
  4
```

这是最接近 reference result 的起点。

---

## 16.2 自己的 wrapper 不应该重写 MMDetection training loop

建议：

```text
scripts/train.sh
```

只承担：

```text
resolve paths
create run directory
save metadata
launch MMDetection
```

不要重新实现 optimizer loop、DDP、checkpoint saving 等 MMDetection 已经完成的功能。

示意：

```bash
#!/usr/bin/env bash
set -euo pipefail

CONFIG="$1"
NUM_GPUS="${2:-1}"
RUN_DIR="$3"

mkdir -p "${RUN_DIR}"

printf '%q ' "$0" "$@" > "${RUN_DIR}/command.txt"
printf '\n' >> "${RUN_DIR}/command.txt"

python -m egoobject.experiment.collect_env \
  > "${RUN_DIR}/environment.txt"

git rev-parse HEAD > "${RUN_DIR}/git_commit.txt"
git status --short > "${RUN_DIR}/git_status.txt"

if [ "${NUM_GPUS}" -eq 1 ]; then
    python resource/mm/tools/train.py \
      "${CONFIG}" \
      --work-dir "${RUN_DIR}"
else
    bash resource/mm/tools/dist_train.sh \
      "${CONFIG}" \
      "${NUM_GPUS}" \
      --work-dir "${RUN_DIR}"
fi
```

关键点：

```text
single-GPU / multi-GPU 共用一个 experiment interface
```

---

# 17. Validation Pipeline

课程提供的 evaluation flow：

```text
checkpoint
    ↓
MMDetection inference
    ↓
COCO prediction JSON
    ↓
resource/eval.py
    ↓
official metrics
```

课程示例 prediction evaluation：

```bash
python resource/eval.py \
  --gt resource/data/val.json \
  --pred <prediction.json> \
  --per-class
```

Stage 1 **必须使用课程 evaluator 作为最终 validation reference**。

即使 MMDetection 自己打印了 bbox mAP，也建议最终额外执行：

```text
resource/eval.py
```

这样：

```text
local validation metric
```

与课程最终 evaluation logic 尽量保持一致。

---

# 18. Prediction schema

课程 evaluator 需要：

```json
[
  {
    "image_id": 12345,
    "category_id": 1,
    "bbox": [100, 150, 200, 250],
    "score": 0.95
  }
]
```

bbox：

```text
[x_min, y_min, width, height]
```

必须验证：

```text
image_id is valid
category_id is valid
bbox has 4 values
width > 0
height > 0
score is finite
0 <= score <= 1
```

建议建立独立：

```text
validate_predictions.py
```

并让所有 validation/test prediction 在 evaluation/submission 前强制通过。

---

# 19. Internal canonical prediction format

无论以后使用：

```text
MMDetection
YOLO
Detectron2
custom PyTorch model
```

建议项目内部统一保存为：

```text
COCO prediction JSON
```

即：

```json
{
  "image_id": "...",
  "category_id": "...",
  "bbox": [x, y, w, h],
  "score": "..."
}
```

模型 framework 的结果只在：

```text
export adapter
```

中转换一次。

架构：

```text
MMDetection ─┐
YOLO ────────┼──> canonical COCO prediction ──> evaluator
Custom ──────┘
```

这样 Stage 3 换模型时，不需要重写 evaluation pipeline。

---

# 20. Kaggle export 层

当前 `data.html` 明确给出了课程 evaluator 所需的 COCO JSON schema，但它没有在这份材料中完整说明 Kaggle upload 文件的全部细节。

因此 Stage 1 代码应该把：

```text
canonical prediction
```

和：

```text
Kaggle submission adapter
```

分开。

例如：

```text
src/egoobject/evaluation/
├── validate_predictions.py
└── export_kaggle.py
```

如果 Kaggle 最终接受的就是 COCO JSON：

```text
export_kaggle.py = validation + copy
```

如果 Kaggle 要求 CSV 或其他包装格式：

```text
COCO JSON
   ↓
export_kaggle.py
   ↓
submission file
```

核心 model/evaluation code 不需要变化。

---

# 21. Evaluation 指标

课程 evaluator 支持：

```text
AP@0.5
AP@0.75
AP@0.5:0.95
per-category AP
```

Stage 1 主指标：

```text
AP@0.5:0.95
```

同时记录：

| Metric | Purpose |
|---|---|
| AP@0.5:0.95 | overall detection quality |
| AP@0.5 | relatively loose localization |
| AP@0.75 | stricter localization |
| per-class AP | class-specific weakness |

不要只保存一个 leaderboard score。

---

# 22. Baseline Result Record

建议每次 validation 生成：

```text
metrics.json
```

示例：

```json
{
  "bbox_mAP_50_95": 0.759,
  "bbox_AP50": null,
  "bbox_AP75": null,
  "per_class": {
    "<class_name>": null
  }
}
```

其中：

```text
0.759
```

只是课程给出的 Faster R-CNN reference result 示例。

实际实验中必须保存 evaluator 的真实输出，不能把 reference value 当成实际结果。

---

# 23. Baseline 是否“复现成功”

不要要求：

```text
your AP == 0.759000 exactly
```

因为：

```text
GPU
CUDA
PyTorch
distributed execution
randomness
package builds
```

都可能产生小差异。

更合理的复现判断：

1. pipeline 无错误；
2. metric 在合理范围；
3. 与 reference 存在明显差距时可以定位原因；
4. 多次运行结果稳定；
5. config、环境和数据完全可追踪。

如果得到：

```text
0.40
```

而 reference 是：

```text
~0.759
```

这一般不是“随机波动”，应首先检查：

```text
category mapping
data path
bbox format
checkpoint
pretrained weights
augmentation
evaluation format
```

---

# 24. 建议的自动化 `run_baseline.sh`

Stage 1 最终最好可以通过一个入口运行：

```bash
bash scripts/run_baseline.sh \
  configs/baseline/faster_rcnn_r50_fpn_giou_20e.py \
  exp001_frcnn_r50_fpn_giou_seed3407 \
  4
```

逻辑：

```text
1. validate environment
2. validate dataset
3. fingerprint dataset
4. snapshot effective config
5. collect environment
6. train
7. locate checkpoint
8. validation inference
9. official evaluation
10. validate prediction schema
11. test inference
12. write manifest
```

这比手动执行十几条命令更可复现。

---

# 25. 推荐的 Stage 1 流程

## Step 0 — Git initialization

```bash
git init
git add .
git commit -m "Initial EgoObject baseline project"
```

建议 `../.gitignore`：

```gitignore
../.venv/
__pycache__/
*.pyc

outputs/
work_dirs/

resource/data/images/
*.pth
*.pt

.DS_Store
```

annotation / config 是否纳入 Git 根据课程 dataset license 和文件大小决定。

至少记录 hash。

---

## Step 1 — Environment

创建独立环境。

例如：

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel

pip install openmim

mim install \
  mmengine==0.10.7 \
  mmcv==2.1.0 \
  mmdet==3.3.0

pip install pycocotools
```

然后检查：

```bash
python -c "
import torch, mmcv, mmengine, mmdet
print('torch:', torch.__version__)
print('cuda:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
print('mmcv:', mmcv.__version__)
print('mmengine:', mmengine.__version__)
print('mmdet:', mmdet.__version__)
"
```

环境成功后：

```bash
pip freeze > requirements/requirements-lock.txt
```

---

## Step 2 — Dataset validation

运行：

```bash
bash scripts/check_data.sh
```

输出类似：

```text
[OK] train images: 10000
[OK] val images:   1000
[OK] test images:  2000

[OK] COCO JSON parsed
[OK] image IDs unique
[OK] category IDs valid
[OK] bbox schema valid
[OK] train/val category mapping identical

[INFO] actual categories:
...
```

注意：

> image 数量检查应以实际下载后的文件和 JSON 为准，网页上的 10,000 / 1,000 / 2,000 是 reference。

---

## Step 3 — Dataset visualization

```bash
cd resource/mm

python browse_dataset.py \
  config/faster-rcnn_r50_fpn_giou_20e.py \
  --output-dir ../../outputs/dataset_preview
```

人工检查。

---

## Step 4 — Smoke test

正式训练 20 epochs 前，先做：

```text
small batch
few iterations
1 epoch / short run
```

目标不是 mAP，而是确认：

```text
forward works
loss decreases / remains finite
backward works
checkpoint saves
validation works
prediction JSON generated
evaluator works
```

只有 smoke test 全部通过，再启动 full baseline。

---

## Step 5 — Full baseline training

优先复现课程 Faster R-CNN：

```text
faster-rcnn_r50_fpn_giou_20e.py
```

如果使用 4 GPU：

```bash
cd resource/mm

bash tools/dist_train.sh \
  config/faster-rcnn_r50_fpn_giou_20e.py \
  4
```

在自己的工程中，推荐由：

```text
scripts/train.sh
```

统一调用。

---

## Step 6 — Validation inference

课程提供的测试流程示例：

```bash
bash resource/mm/tools/dist_test.sh \
  <config> \
  <checkpoint> \
  4
```

最终得到 prediction JSON。

---

## Step 7 — Official evaluation

```bash
python resource/eval.py \
  --gt resource/data/val.json \
  --pred <validation-predictions.json> \
  --per-class
```

保存完整 stdout：

```text
outputs/<run>/evaluation/val_metrics.txt
```

---

## Step 8 — Test inference

对：

```text
resource/data/images/test/
```

生成 prediction。

test set 没有 ground truth，因此不要在 test 上运行 pseudo-evaluation。

---

## Step 9 — Prediction validation

submission 前：

```bash
python -m egoobject.evaluation.validate_predictions \
  --metadata resource/data/test.json \
  --pred outputs/<run>/predictions/test_bbox.json
```

至少检查：

```text
JSON parse
schema
image IDs
category IDs
bbox
score
NaN / Inf
duplicates
```

---

## Step 10 — Final Stage 1 archive

确保：

```text
outputs/<run>/
```

包含：

```text
config
checkpoint
metrics
predictions
environment
dataset fingerprint
git commit
command
logs
```

此时才算 Stage 1 完成。

---

# 26. Test Strategy

至少增加以下 tests。

## `test_coco_schema.py`

检查：

```text
images
annotations
categories
```

三个字段及关键键值。

---

## `test_category_mapping.py`

验证：

```text
train category IDs == val category IDs
```

以及 internal model index ↔ COCO category ID 可逆。

---

## `test_bbox_conversion.py`

如果模型内部使用：

```text
[x1, y1, x2, y2]
```

则测试：

```text
COCO [x, y, w, h]
```

转换。

例如：

```python
def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [
        x1,
        y1,
        x2 - x1,
        y2 - y1,
    ]
```

测试：

```python
def test_xyxy_to_xywh():
    assert xyxy_to_xywh([10, 20, 110, 220]) == [10, 20, 100, 200]
```

---

## `test_prediction_schema.py`

随机抽取 prediction：

```text
image_id
category_id
bbox
score
```

确保全部合法。

---

# 27. Logging Strategy

Stage 1 推荐使用：

```text
MMEngine native logging
+
JSON/JSONL
+
TensorBoard
```

不强制引入云端 experiment tracker。

原因：

```text
minimum dependencies
offline reproducibility
HPC-friendly
```

后续实验数量变多后，可以再接：

```text
Weights & Biases
MLflow
```

但它们不是 baseline pipeline 的必要依赖。

---

# 28. Config Snapshot

训练开始前应把最终解析后的 config 保存到 run directory。

不要只记录：

```text
config filename
```

因为 base config 以后可能被修改。

最终需要保留：

```text
effective / dumped config
```

这样以后才能知道这一 run 的真实训练参数。

---

# 29. Git 状态

理想实验状态：

```text
git status --short
```

为空。

如果不是：

```text
dirty_worktree = true
```

必须写入 manifest。

否则几周后会出现：

> “这个 checkpoint 是哪一版代码训练出来的？”

而无法回答。

---

# 30. Checkpoint 策略

Stage 1 建议至少保留：

```text
final checkpoint
best validation checkpoint
```

如果磁盘足够，可保留：

```text
periodic checkpoints
```

不要只保留一个文件：

```text
latest.pth
```

因为 `latest` 不具备稳定语义。

---

# 31. Absolute Path 与 Data Path

课程 troubleshooting 明确建议跨目录工作时使用 absolute paths。

工程中推荐：

```text
DATA_ROOT
PROJECT_ROOT
OUTPUT_ROOT
```

统一管理。

例如：

```bash
export EGOOBJECT_DATA_ROOT=/absolute/path/to/resource/data
```

配置中再从环境变量解析。

避免：

```text
../../../data
```

在不同 working directory 下失效。

---

# 32. Single-GPU 与 Multi-GPU 一致性

工程 interface 应统一：

```bash
bash scripts/train.sh CONFIG NUM_GPUS RUN_DIR
```

例如：

```bash
# single GPU
bash scripts/train.sh \
  configs/baseline/faster_rcnn_r50_fpn_giou_20e.py \
  1 \
  outputs/exp001

# four GPUs
bash scripts/train.sh \
  configs/baseline/faster_rcnn_r50_fpn_giou_20e.py \
  4 \
  outputs/exp001
```

但需要记录：

```text
world size
per-GPU batch size
global batch size
```

因为：

\[
B_{\text{global}}
=
B_{\text{per-GPU}}
\times N_{\text{GPU}}
\]

GPU 数改变时，如果 global batch size 和 learning-rate scaling 也改变，就不能简单视为相同实验。

---

# 33. 实验变量管理

从 Stage 2 开始，每个实验应一次只改变一组变量。

推荐表：

| Experiment | Model | Resolution | Augmentation | LR | Epoch | Seed |
|---|---|---:|---|---:|---:|---:|
| exp001 | Faster R-CNN | baseline | baseline | baseline | 20 | 3407 |
| exp002 | Faster R-CNN | higher | baseline | same | 20 | 3407 |
| exp003 | Faster R-CNN | baseline | stronger | same | 20 | 3407 |
| exp004 | Deformable DETR | baseline | baseline | model default | default | 3407 |

这样后续 report 的 ablation 可以直接从 experiment registry 生成。

---

# 34. Baseline 不应做的事情

Stage 1 不建议：

### 直接进行 ensemble

因为会掩盖单模型 pipeline 的问题。

### 一开始就做大量 hyperparameter search

先证明 baseline 是正确的。

### 频繁查看 Kaggle test leaderboard 后反向调参

优先使用 validation set 进行 development。

### 手动修改 prediction JSON

所有 prediction transformation 都应通过代码完成。

### 只保存 checkpoint

没有 config / environment / code version 的 checkpoint 几乎不可复现。

### 在官方 `resource/mm` 中大量直接改代码

会导致 upstream baseline 与 experiment modification 混在一起。

---

# 35. Stage 1 推荐最小实验集

最低限度建议跑：

## Experiment 1

```text
Faster R-CNN
ResNet-50 + FPN
GIoU
20 epochs
seed = 3407
```

目的：

```text
reproduce course baseline pipeline
```

---

## Experiment 2

```text
Deformable DETR
ResNet-50
seed = 3407
```

目的：

```text
verify framework-level model extensibility
```

不是为了调参。

---

# 36. Reproducibility Checklist

每次实验前：

- [ ] Git commit 已创建
- [ ] working tree 状态已记录
- [ ] data fingerprint 已生成
- [ ] environment lock 已存在
- [ ] seed 已固定
- [ ] config 已 snapshot
- [ ] output directory 唯一
- [ ] GPU 数量已记录
- [ ] global batch size 已记录

训练完成后：

- [ ] checkpoint 可加载
- [ ] val prediction 可生成
- [ ] official evaluator 可运行
- [ ] metrics 已落盘
- [ ] per-class AP 已保存
- [ ] test prediction schema 已验证
- [ ] experiment manifest 完整

---

# 37. Stage 1 的最终产物

Stage 1 完成后，repository 应至少能够回答以下问题：

### 数据是什么？

```text
dataset fingerprint
category mapping
split statistics
```

### 模型是什么？

```text
effective config
architecture
pretrained initialization
```

### 怎么训练的？

```text
exact command
GPU count
batch size
optimizer
schedule
seed
```

### 在什么环境训练的？

```text
Python
PyTorch
CUDA
MMCV
MMEngine
MMDetection
GPU
driver
```

### 得到了什么结果？

```text
AP@0.5
AP@0.75
AP@0.5:0.95
per-class AP
```

### 能否重现？

```text
git commit
environment lock
dataset hash
config
checkpoint
```

如果这些信息都有，后续的任何 performance improvement 才有可信的 baseline 可比较。

---

# 38. Stage 1 → Stage 2 接口

Stage 1 不应该直接结束在：

```text
mAP = X
```

而应输出 Stage 2 所需要的数据：

```text
validation predictions
ground truth
per-class AP
confidence scores
false positives
false negatives
localization errors
visualized detections
```

因此最终 pipeline 最好保留：

```text
prediction-level outputs
```

而不仅是一个 aggregate metric。

Stage 2 可以进一步分析：

```text
small objects
occlusion
motion blur
class confusion
low-confidence FN
duplicate FP
bbox localization error
```

---

# 39. 推荐的 Stage 1 执行顺序

```text
01. Freeze course resource
        ↓
02. Create reproducible Python environment
        ↓
03. Freeze dependency lock
        ↓
04. Validate COCO dataset
        ↓
05. Resolve actual 10-category mapping
        ↓
06. Generate dataset fingerprint
        ↓
07. Visualize annotations
        ↓
08. Run short smoke test
        ↓
09. Train Faster R-CNN baseline
        ↓
10. Validation inference
        ↓
11. Official eval.py
        ↓
12. Save per-class metrics
        ↓
13. Test inference
        ↓
14. Validate prediction schema
        ↓
15. Archive config + environment + git + outputs
        ↓
16. Optionally reproduce Deformable DETR baseline
        ↓
17. Enter Stage 2 error analysis
```

---

# 40. Stage 1 一句话原则

> **Baseline 的价值不是“先拿到一个分数”，而是建立一个后续所有实验都可以可信比较的 reference system。**

因此这一阶段应优先优化：

\[
\boxed{
\text{Correctness}
\rightarrow
\text{Reproducibility}
\rightarrow
\text{Observability}
\rightarrow
\text{Extensibility}
}
\]

而不是：

\[
\boxed{
\text{Leaderboard Optimization}
}
\]

只有在上述工程基础稳定后，Stage 2 / Stage 3 的 augmentation、resolution、backbone、detector、training strategy、TTA 和 ensemble 等改动才有实验意义。
