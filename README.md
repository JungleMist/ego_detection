# AIAA 4220 Project 2 — Stage 1 baseline

This repository wraps the supplied EgoObjects data, MMDetection configs, and
`resource/eval.py`. The original course files stay under `resource/`.

## Competition and task

This project is the baseline implementation for the Kaggle competition
[AIAA 4220 Embodied AI: Ego Object Detection Homework](https://www.kaggle.com/competitions/aiaa-4220-embodied-ai-ego-object-detection-homework).
In this AIAA 4220 course challenge, a detector must locate and classify 10
everyday object categories in first-person images from EgoObjects. Unusual
viewpoints, motion blur, and large changes in object scale make detection
difficult. The supplied 13,000 images comprise 10,000 training, 1,000
validation, and 2,000 unlabeled test images; train and val annotations are
COCO-style JSON. The categories are pillow, box, book, bottle, chair, mug,
door, shelf, plate, and sofa, as defined in `resource/data/train.json`. The
competition allows different detector families, including
YOLO, Faster R-CNN, and DETR; teams have one student. Its supplied MMDetection
baselines report mAP@0.5:0.95 of 0.759–0.788 as reference results, not results
from this repo.

The primary ranking metric is COCO mAP at IoU thresholds 0.50–0.95. The
competition also reports AP@0.5, AP@0.75, AP by object size, and average recall.
It asks for source code, a technical report, resource-use documentation, and
test predictions; methodology and code quality are part of the coursework.
These details come from the saved [Kaggle overview](docs/overview.html).

Kaggle expects `submission.csv` with 2,000 data rows, one per test image:
the `id` column contains the image ID, and `predictions` contains a JSON array
of that image's detections (or `[]` when none are found). Each detection has
`image_id`, `category_id`, `bbox` in `[x_min, y_min, width, height]` format,
and `score`. The baseline pipeline converts its canonical COCO prediction JSON
to this CSV after test inference. The overview also asks students
to include their name and student ID in the Kaggle submission description.

## Repository layout

```text
ego_detection/
├── .python-version                 # Python version selected by uv
├── .gitignore
├── README.md
├── pyproject.toml                   # Project metadata and core dependencies
├── uv.lock                          # uv dependency lock
├── configs/
│   └── baselines/                  # Faster R-CNN and Deformable DETR overlays
├── docs/
│   ├── AIAA4220_P2_Stage1_Baseline.md   # Stage 1 engineering plan
│   ├── AIAA_4220_Project_2_Grading_Rubric.docx
│   ├── AIAA_4220_Project_2_Report_Template.docx
│   └── overview.html               # Saved Kaggle competition overview
├── requirements/
│   └── course.txt                  # Pinned course MMDetection stack
├── resource/                        # Supplied data, configs, and evaluator; see below
├── scripts/
│   ├── check_data.sh
│   └── run_baseline.sh            # uv Python or EGO_PYTHON CUDA environment
├── src/ego_detection/
│   ├── __main__.py                 # Command line interface
│   ├── data.py                     # COCO checks, category mapping, fingerprints
│   ├── device_smoke.py             # Short CPU/MPS/CUDA data and optimizer check
│   ├── preview.py                  # Bounding-box preview gallery
│   ├── predictions.py              # COCO prediction validation
│   ├── runs.py                     # Dated pipeline output paths and run records
│   ├── submission.py               # Kaggle CSV export and validation
│   └── experiment.py               # Run preparation, training, inference, evaluation
├── tests/test_stage1.py
└── outputs/                         # Dated pipeline runs; ignored by Git
```

## Supplied `resource/` layout

```text
resource/
├── data/
│   ├── images/
│   │   ├── train/                  # 10,000 images
│   │   ├── val/                    # 1,000 images
│   │   └── test/                   # 2,000 images
│   ├── labels/
│   │   ├── train/                  # Supplied YOLO-format labels
│   │   └── val/
│   ├── train.json                  # COCO training annotations
│   ├── val.json                    # COCO validation annotations
│   ├── test.json                   # Test metadata; no ground-truth annotations
│   └── dataset.yaml                # YOLO class names and split paths
├── mm/
│   ├── config/                     # Supplied detector, data, schedule, runtime configs
│   ├── tools/                      # MMDetection train/test and helper scripts
│   ├── browse_dataset.py           # Supplied dataset browser
│   └── data_vis/                   # Supplied example visualizations
└── eval.py                         # Supplied COCO-style evaluator
```

## Environment (uv)

The existing `pyproject.toml` and `uv.lock` describe the core environment:

```bash
uv sync --locked
```

On a training machine with a compatible PyTorch/CUDA and MMCV wheel stack,
install the course-specific packages into the same uv environment:

```bash
uv pip install -r requirements/course.txt
uv run --no-sync python -m ego_detection environment
```

The saved Kaggle guide illustrates a Python 3.9 environment with PyTorch 2.4.1,
torchvision 0.19.1, and CUDA 12.1 wheels; it also specifies MMEngine 0.10.7,
MMCV 2.1.0, and MMDetection 3.3.0. This repository's current uv environment
uses Python 3.13 and a different PyTorch stack, so confirm binary compatibility
on the target training host. `uv run --no-sync` is deliberate: it keeps the
course packages installed with `uv pip` rather than resynchronizing to the
core-only lock. Each run records `uv pip freeze` in `environment-lock.txt`.

For a Linux host that cannot use the repository's Python 3.13 lock, create a
separate environment with uv. The source is loaded via `PYTHONPATH`, so this
environment does not need to install the repository's macOS-oriented
`pyproject.toml` dependencies:

```bash
uv venv --python 3.10 .venv-cuda
uv pip install --python .venv-cuda/bin/python \
  torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv-cuda/bin/python -r requirements/course.txt
PYTHONPATH=src .venv-cuda/bin/python -m ego_detection check-training-env \
  --config configs/baselines/faster_rcnn_r50_fpn_giou_20e.py --gpus 4
PYTHONPATH=src .venv-cuda/bin/python -m ego_detection check-training-env \
  --config configs/baselines/deformable_detr_r50.py --gpus 4
```

Choose the PyTorch wheel index to match the host's CUDA and driver. The pinned
MMCV package may need a compatible binary wheel or a source build; both checks
above import the model-specific compiled ops before any run directory is made.
If these checks fail, resolve the environment first. This setup has not been
executed on a Linux CUDA host.

### Execution targets

On macOS, use the device/data smoke check to exercise image loading, a short
forward/backward pass, and an optimizer step on MPS:

```bash
uv run --no-sync python -m ego_detection device-smoke \
  --device mps --steps 3
```

This deliberately uses a tiny diagnostic network. It does **not** train Faster
R-CNN or Deformable DETR or produce submission predictions. The course models
use MMCV [RoIAlign and multi-scale deformable attention](https://mmcv.readthedocs.io/en/master/understand_mmcv/ops.html),
which are not listed as MPS-supported ops. Full baseline training and inference
therefore require Linux CUDA in this project. `run-baseline` checks the
requested CUDA GPU count and model-specific MMCV op before it creates an
experiment directory.

## Data checks and preview

```bash
uv run --no-sync python -m ego_detection check-data
uv run --no-sync python -m ego_detection preview --count 24
uv run --no-sync python -m unittest discover -s tests -v
```

The source data has one train annotation (`id=482256`) with zero bbox width.
`check-data` reports it as an error. The run preparation step creates a derived
`train.json` without that single annotation inside the run directory, records
its ID and both source and derived SHA256 hashes, and leaves `resource/data`
untouched. Boxes extending beyond image bounds are reported as warnings; these
are present in both train and val and are not silently clipped. Review the
HTML gallery visually before starting a full training run.

## Baseline run

The command creates a unique run directory. It performs data checks, snapshots the
resolved MMEngine config, trains, exports val predictions, calls the official
evaluator, exports test predictions, validates both JSON files, and writes a
manifest and environment record.

```bash
EGO_PYTHON="$PWD/.venv-cuda/bin/python" bash scripts/run_baseline.sh \
  configs/baselines/faster_rcnn_r50_fpn_giou_20e.py 4

EGO_PYTHON="$PWD/.venv-cuda/bin/python" bash scripts/run_baseline.sh \
  configs/baselines/deformable_detr_r50.py 4
```

Omit `EGO_PYTHON` when the repository uv environment has a working
CUDA/MMDetection stack; the script uses `uv run --no-sync` by default.
An explicit run directory is still accepted as the third argument.

### Output and traceability

By default, each command that creates an artifact uses local host time and a
separate pipeline folder:

```text
outputs/
└── 20260923/
    ├── check_data/202609231930/
    │   ├── data_validation.json
    │   └── run_record.json
    ├── device_smoke/202609231930/
    │   ├── device_smoke.json
    │   └── run_record.json
    └── faster_rcnn_r50_fpn_giou_20e/202609231930/
        ├── config.py                 # Effective MMDetection configuration
        ├── parameters.json           # Resolved seed, epochs, GPUs, batch, optimizer, schedule
        ├── command.txt               # Python executable and original CLI arguments
        ├── manifest.json             # Local/UTC timestamps and stage history
        ├── environment.txt
        ├── environment-lock.txt
        ├── dataset_fingerprint.json
        ├── logs/
        ├── checkpoints/
        ├── predictions/
        ├── evaluation/
        └── submission.csv
```

The directory name uses `YYYYMMDDHHMM`; a second run of the same pipeline
within that minute gets `-02`, then `-03`. Existing outputs are never
overwritten by the automatic naming. `--run-dir` and `--out` can set a custom
location. A standalone artifact created with `--out` receives an adjacent
`<name>.run_record.json` containing its actual arguments, timestamps, status,
and output path.

For a staged run, use `prepare`, `train`, `infer --split val`, `evaluate`, and
`infer --split test` via `uv run --no-sync python -m ego_detection --help`.
The supplied Faster R-CNN config has an 80-class head; preparation sets the
head size and class names from `train.json`, then verifies all split mappings.
The same entry point accepts `configs/baselines/deformable_detr_r50.py`; each
overlay declares its class-head path, so the training wrapper stays unchanged.
Training uses the course MMDetection training script. Validation metrics come
from the course `resource/eval.py`, not an estimated value.

Each run writes its own `submission.csv` after validating 2,000 test-image
rows inside its timestamped directory. If test
predictions already exist, convert them without retraining:

```bash
uv run --no-sync python -m ego_detection export-submission \
  --pred outputs/<date>/<pipeline>/<timestamp>/predictions/test.bbox.json \
  --out outputs/<date>/<pipeline>/<timestamp>/submission.csv
```

The `outputs/` directory is ignored by Git. A run stores its effective config,
dataset fingerprints, environment, Git state, logs, checkpoints, canonical COCO
prediction JSON, AP metrics, per-class AP CSV, submission CSV, and manifest.

Before a full experiment, make a reviewed Git commit of the intended source
files. The manifest records that commit and whether the working tree was dirty.
