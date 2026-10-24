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
│   ├── baseline/                   # Basic detectors and shared definitions
│   │   └── _base_/                 # Shared P2 architecture and augmentation
│   └── experiments/                # Model variants, sweeps, data enhancement
├── docs/
│   ├── AIAA4220_P2_Stage1_Baseline.md   # Stage 1 engineering plan
│   ├── AIAA_4220_Project_2_Grading_Rubric.docx
│   ├── AIAA_4220_Project_2_Report_Template.docx
│   └── overview.html               # Saved Kaggle competition overview
├── environments/
│   ├── analysis*/                  # Frozen Linux/macOS analysis dependencies
│   ├── rfdetr*/                    # RF-DETR and inference-analysis overlays
│   └── cu128/                      # Legacy independent CUDA 12.8 uv project
│       ├── pyproject.toml
│       └── uv.lock
├── requirements/
│   └── course.txt                  # Original course MMDetection pins
├── resource/                        # Supplied data, configs, and evaluator; see below
├── scripts/
│   ├── check_data.sh
│   ├── install_cuda_toolkit_cu128.py # Pinned CUDA 12.8 component installer
│   ├── run_baseline.sh             # Root uv environment / EGO_PYTHON override
│   ├── setup_cuda_root.sh         # Root Linux cu128 setup and GPU preflight
│   └── setup_cuda_cu128.sh         # Legacy CUDA 12.8 setup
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
├── research/                       # RF-DETR inference workflow and source archive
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

The root `pyproject.toml` and `uv.lock` provide the Linux x86-64 multi-GPU
training environment with the supplied validated package combination:
Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, NumPy 1.26.4,
MMEngine 0.10.7, MMCV 2.1.0, and MMDetection 3.3.0. Linux resolves PyTorch and
torchvision from the explicit
[official cu128 index](https://download.pytorch.org/whl/cu128/).
The PyTorch runtime and local compiler are CUDA **12.8**. A compatible NVIDIA
driver is still required; the driver API version reported as `12020` by the
previous server log is CUDA 12.2, and actual operation on that node needs
verification under NVIDIA's
[CUDA 12.x compatibility rules](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
`nvidia-smi` reports the driver's supported CUDA version, while
`torch.version.cuda` reports the PyTorch runtime version.

On the Linux x86-64 training server, install into the root `.venv`:

```bash
NUM_GPUS=4 bash scripts/setup_cuda_root.sh
```

The script syncs the locked dependencies before building MMCV, installs the
CUDA 12.8.1 compiler, runtime headers/libraries, and CCCL into `.venv/cuda-cu128`, and
verifies the archives against NVIDIA's
[CUDA 12.8.1 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json).
The separate `cuda-cu128` directory allows migration from the previous cu130
installation without overwriting its toolkit. It exports `CUDA_HOME`, includes
the NVIDIA wheel headers, rebuilds MMCV from source against the pinned PyTorch with
`MMCV_WITH_OPS=1`, and runs both baseline environment preflights against
`NUM_GPUS` visible GPUs (default: 1). The server needs a compatible NVIDIA
driver and CUDA-supported GCC/G++; `MAX_JOBS` defaults to 2 for compilation.
A plain Linux `uv sync --locked` does not configure the compiler or include
paths; use the setup script for the first install and subsequent MMCV rebuilds.
Downloads default to a 300-second timeout and five retries, configurable with
`UV_HTTP_TIMEOUT` and `UV_HTTP_RETRIES`.

The lock is resolved on macOS for Linux x86-64 as well as macOS ARM64.
MMCV 2.1.0 / MMDetection 3.3.0 follow the detector's
[dependency constraints](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/docs/en/notes/faq.md),
and match the supplied version combination.
MMCV compilation and actual multi-GPU training must be checked on the Linux
server; they have not been validated on this macOS workstation.
Each experiment records `uv pip freeze` in `environment-lock.txt`.

### Reproduction code, auxiliary environments and artifact sync

Maintained training, inference and postprocessing code lives outside `outputs/`.
See [research workflows](research/README.md) for RF-DETR training, frozen
inference search and the deduplicated historical source archive, and
[environment definitions](environments/README.md) for exact runtime pins.
Install auxiliary environments under `.venvs/`; preserve `.venv` as the root
CUDA/development environment. Saved `outputs/**/config.*`, manifests and
fingerprints remain the evidence for historical experiments.

Manually preview or perform the server-to-local artifact sync:

```bash
uv run --no-sync python scripts/sync_outputs.py --lightweight --include-external
uv run --no-sync python scripts/sync_outputs.py --apply --lightweight --include-external
```

Every transfer excludes `*.pt*` by default. The lightweight mode also skips
`.ckpt` and other model binaries, installed environments and derived image data;
it copies configurations, logs, metrics, predictions and reports. Local-only
files are preserved and overwritten files are backed up under
`outputs/maintenance/`. Incomplete transfers stay in `.rsync-partial/`.
External RF-DETR stores are mirrored into `outputs/external/`.
`outputs/` stays ignored by Git. Use `--checksum` to compare file contents.
Full `.pt*` transfers require the explicit `--include-weights` option.

Compare local CSV predictions with
`uv run --no-sync python scripts/compare_submissions.py A.csv B.csv`.
Diagnostic metrics require explicit `--metrics --labels PATH`; competition test
metadata contains no ground-truth labels. `scripts/organize.py` now exports
validated CSV headers and metadata image order through the canonical exporter.

### Train the course ten classes on the full original EgoObjects source

`run-egoobjects-yolo26` reads the original dataset layout directly:

```text
EgoObject_Root/
  images/*.jpg
  data/EgoObjectsV1_unified_train.json
  data/EgoObjectsV1_unified_eval.json
  data/EgoObjectsV1_unified_metadata.json
```

It preserves original train membership and the eval file's `subset: val|test`.
Only annotations for `pillow, box, book, bottle, chair, mug, door, shelf,
plate, sofa` are retained, in that model-index order (0–9). Their original
category IDs are `413, 72, 64, 67, 118, 359, 184, 493, 419, 516`.
`category_id` takes precedence, with `_category_id` used when it is absent.
The adapter clips boxes to image bounds and drops nonpositive, fully outside,
and duplicate boxes. Images with no remaining target boxes are excluded.
For the supplied v1 data, the resulting train/val/test counts are
**49,037 / 3,434 / 17,596 images**, with **104,398 / 7,573 / 38,579 boxes**.
Counts are recorded from the actual source rather than enforced for other
dataset versions. Group overlap is reported separately; original val/test
subsets can share capture groups even though their images differ.

Derived files stay inside the run: `derived_data/images/` contains image
symlinks, `derived_data/labels/` contains generated YOLO labels, and
`derived_data/{train,val,test}.json` retain cleaned COCO ground truth,
including test labels. Source JSON and images are preserved. Missing files,
unsafe paths, overlapping images, invalid metadata, image dimensions, and
corrupt image headers/JPEG end markers are checked before training.
SHA-256 fingerprints, class mappings, cleanup statistics and affected
annotation IDs are saved beside the config and architecture snapshots.

Data preparation does not require CUDA. For example, on the development Mac:

```bash
uv run --locked --no-sync python -m ego_detection prepare-yolo26 \
  --dataset-format egoobjects-course10 \
  --data-root /Users/jsu/Downloads/EgoObject_Root \
  --config configs/experiments/yolo26/yolo26x_80e_960p_p2_musgd.yaml \
  --run-dir outputs/egoobjects_course10_prepared --gpus 4
```

On the Linux CUDA server, use the server's dataset path. The new training
command defaults to `yolo26x_80e_960p_p2_musgd.yaml`: YOLO26X with P2/4,
80 epochs, 960 input, MuSGD (`lr0=0.01`, `momentum=0.9`), and batch 4 per
GPU. All other options come from that config and the locked
`ultralytics==8.4.165`; no optimizer or augmentation overrides are introduced.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection \
  check-yolo26-env --gpus 4

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection \
  run-egoobjects-yolo26 --data-root /path/to/EgoObject_Root --gpus 4
```

`CUDA_VISIBLE_DEVICES` selects physical GPU IDs; `--gpus` is their count.
Four GPUs give global batch 16. Use a separate config to change batch size
if the available hardware requires it. `--config` and `--run-dir` can override
the defaults. Existing run directories are rejected, and automatic resume
is unsupported.

The command prepares data and trains, using val to select best weights. Test
images never participate in gradient updates or checkpoint selection, and
the command does not run test inference or produce a course submission CSV.
Default run directories are:

```text
outputs/<YYYYMMDD>/egoobjects_course10_<config-stem>/<run-id>/
  ultralytics/weights/best.pt         # actual best-validation weights
  ultralytics/weights/last.pt         # actual final weights
  checkpoints/best.pt                # relative link to actual weights
  checkpoints/last.pt
  ultralytics/results.csv
  ultralytics/args.yaml
  logs/train.log
  training_summary.json              # optimizer log and weight hashes
  checkpoint_validation.json         # reload, class order and strides check
  source_dataset_fingerprint.json
  data_validation.json
  label_preparation.json
  category_mapping.json
  image_map.json
  manifest.json
```

Both checkpoints are reloaded on the training host to verify their class
names/order and expected `[4, 8, 16, 32]` detection strides before success
is reported. Local preparation and unit tests do not generate trained weights.
Prepared runs use absolute image-source paths: prepare again on the server
with its dataset path. To train a run already prepared on that server, use
`train-yolo26 --run-dir "<prepared-run>" --gpus 4` with the same GPU count used
at preparation.

### Generate a competition submission with YOLO26 best.pt

Use `submit-yolo26` to run inference and export a validated `submission.csv`
in one command. By default it reads **all 2,000 competition test images** from
`resource/data/test.json` and `resource/data/images/`, including images with
no detections. It does not select the original EgoObjects eval/test split
stored in an `egoobjects-course10` training run.

From the repository root on the CUDA host:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection \
  submit-yolo26 --run-dir "outputs/<date>/<pipeline>/<run-id>"
```

The command selects `ultralytics/weights/best.pt` from that training run,
falling back to `checkpoints/best.pt`. It inherits saved prediction settings
from `parameters.json` (960px, batch 4, `conf=0.001`, `max_det=100` for the
MuSGD configuration above). Only one visible GPU is used. Course-format
training runs and the full-source course10 training runs are both supported;
competition class IDs/names must match the run's recorded class mapping.

To select another competition data location or repeat inference with different
settings, provide a fresh output directory and per-invocation overrides:

```bash
CUDA_VISIBLE_DEVICES=2 uv run --locked --no-sync python -m ego_detection \
  submit-yolo26 --run-dir "outputs/<date>/<pipeline>/<run-id>" \
  --data-root /path/to/competition/data \
  --out-dir outputs/competition_submission_1280 \
  --predict.imgsz=1280 --predict.conf=0.01
```

The default output directory is `<run-dir>/competition_submission/`:

```text
competition_submission/
  submission.csv
  predictions/test.bbox.json
  evaluation/test_inference_summary.json
  evaluation/test_prediction_validation.json
  evaluation/submission_validation.json
  logs/infer_test.log
  predict.json
  summary.json
```

CSV columns are `id,predictions`, with one row for each test image in the exact
`test.json` order. A row without detections contains `[]`. Image IDs remain
integers, boxes use original-image `[x, y, width, height]`, and class IDs use
the competition mapping. Before publishing the CSV, the exporter validates
prediction fields, category IDs, row coverage and order. An entirely empty
prediction set is rejected. `summary.json` records the actual best.pt path
and SHA-256, test metadata SHA-256, effective prediction settings, command,
runtime, submission counts and completion/failure status. Input fingerprints
are checked again after inference; a changed checkpoint or test metadata
prevents CSV publication. Output directories are created exclusively, so
concurrent commands cannot overwrite one another. Training records and original
test predictions remain unchanged.

### YOLO26 alongside the MMDetection baseline

The root lock also includes `ultralytics==8.4.165`. YOLO26 has independent
entry points and does not use MMDetection configs or compiled MMCV ops.
On an already provisioned Linux root environment, install the added packages
with `uv sync --locked`; first-time shared CUDA setup still uses the script
above. The older `environments/cu128` lock does not include Ultralytics.

The default `configs/baseline/yolo26s_20e.yaml` uses COCO-pretrained YOLO26s,
20 epochs, input size 640, seed 3407, and **16 images per GPU**. The global
batch is `16 * --gpus`. Training uses Ultralytics' optimizer selection,
augmentation and scheduling, with three warmup epochs and mosaic disabled
for the final five epochs. Equal epoch counts do not imply equal training
compute or identical preprocessing between detectors.

YOLO26m, YOLO26l, and YOLO26x have parallel configs with the same training
and inference settings; only the pretrained model changes. Each config
creates its own timestamped pipeline output directory:

```bash
# Select one model per run; --gpus controls the GPU count.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_yolo26.sh \
  --config configs/baseline/yolo26m_20e.yaml --gpus 4
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_yolo26.sh \
  --config configs/baseline/yolo26l_20e.yaml --gpus 4
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_yolo26.sh \
  --config configs/baseline/yolo26x_20e.yaml --gpus 4
```

The default entry point still selects YOLO26s. For a different batch size,
edit `per_gpu_batch_size` in a separate experiment config; the global batch
remains the per-GPU batch times `--gpus`.

Official pretrained weights are downloaded once into
`outputs/cache/yolo26/8.4.165/` and reused across runs. Set
`EGO_YOLO_WEIGHTS_DIR=/absolute/shared/weights` to choose another cache
directory, including a shared directory for multiple checkouts. Downloads
use a per-model lock and are published only after completion. Each run's
`pretrained_checkpoint.json` records the reused path and SHA256. Custom
checkpoint paths in model configs continue to be used directly.

```bash
# Check the root environment without requiring MMCV operations.
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection \
  check-yolo26-env --gpus 4

# Full workflow: prepare, train, val inference, official evaluation,
# test inference, and validated competition CSV.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_yolo26.sh --gpus 4

# Alternative model/training settings belong in a separate YAML config.
bash scripts/run_yolo26.sh --config configs/baseline/yolo26s_20e.yaml \
  --gpus 1 --data-root resource/data
```

The preparation stage reuses the supplied `labels/train` and `labels/val`
files and verifies every box against COCO with a normalized tolerance of
`1e-6`. It writes cleaned label copies and individual image symlinks under
the experiment's `derived_data/`, preserving source files. Boxes crossing
image boundaries are clipped; boxes with nonpositive size or no intersection
are dropped. `label_preparation.json` records source and derived label
hashes, counts, and affected files/annotation IDs. An absolute dataset root
in the generated YAML avoids the supplied `path: ../data` ambiguity and
keeps Ultralytics label caches inside the experiment.
Preparation verifies source image dimensions and integrity without repairing
images; a JPEG missing its end marker is rejected before Ultralytics can
write through the image symlink.

`preprocess-images` now copies normalized YOLO text labels together with
resized images. Existing processed datasets without labels can use their
`preprocessing_record.json` source directory; labels are still checked
against the processed COCO geometry before use. Dataset preprocessing
metadata is retained in parameters, manifest, and official metrics.

For separate stages, choose a fresh run directory:

```bash
RUN_DIR=outputs/yolo26_manual_run
uv run --locked --no-sync python -m ego_detection prepare-yolo26 \
  --run-dir "$RUN_DIR" --gpus 4 --data-root resource/data
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection \
  train-yolo26 --run-dir "$RUN_DIR" --gpus 4
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection \
  infer-yolo26 --run-dir "$RUN_DIR" --split val
uv run --locked --no-sync python -m ego_detection evaluate --run-dir "$RUN_DIR"
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection \
  infer-yolo26 --run-dir "$RUN_DIR" --split test
uv run --locked --no-sync python -m ego_detection export-submission \
  --metadata resource/data/test.json --pred "$RUN_DIR/predictions/test.bbox.json" \
  --out "$RUN_DIR/submission.csv"
```

`train-yolo26` saves native outputs in `ultralytics/` and exposes
`checkpoints/best.pt` and `checkpoints/last.pt`. Inference selects **best.pt**
by default; `--checkpoint` can override it. Checkpoint class names and their
order must match the prepared dataset. Best selection uses Ultralytics
validation fitness on cleaned YOLO labels, not the course evaluator.
`infer-yolo26` also accepts repeated `--predict.KEY=VALUE` options, for example:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection \
  infer-yolo26 --run-dir "$RUN_DIR" --split test \
  --predict.imgsz=1280 --predict.conf=0.01
```

These values override only the saved `predict` settings for this invocation;
`parameters.json` remains unchanged. The effective settings are recorded in
`manifest.json`, the split's inference summary, and a content-named JSON file
under `evaluation/`. As with ordinary inference, this command replaces the
split's existing prediction file and log in the run directory.
Predictions are converted to original COCO category IDs and pixel `xywh`.
The provided configs default to `conf=0.001` and `max_det=100`. Final reported AP uses the supplied
`resource/eval.py` and the original validation COCO annotations, including
their original boundary boxes. `training_summary.json` points to native
metrics and resolved training arguments and records optimizer log lines.
Degenerate boxes and completely identical detections are removed during
conversion, without adding NMS. Each split's inference summary records these
counts and verifies that every metadata image was processed, including
images with no detections.

To compare validation inference settings on the existing 202609291350 YOLO26x
checkpoint, run this on a Linux CUDA host with the same repository data and
saved run artifacts:

```bash
RUN_DIR=outputs/20260929/yolo26x_50e/202609291350
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection \
  sweep-yolo26 --run-dir "$RUN_DIR" \
  --sweep-config configs/experiments/yolo26/yolo26x_inference_scales_640_800_960.yaml \
  --data-root resource/data \
  --out-dir "$RUN_DIR/inference_sweeps/scale_640_800_960"
```

The sweep YAML lists named `predict` overrides. Each variant inherits all other
prediction settings from the run's saved `parameters.json`, uses the same
`best.pt`, and writes its own prediction, course validation score, per-class AP,
and inference duration under the new output directory. `summary.csv` compares
mAP, AP50, AP75, and small/medium/large AP. The command checks the saved
validation metadata fingerprint, image coverage, and category order; it does
not write to the original run's predictions, evaluation, manifest, or submission.
It uses only the validation split, not test data. Choose a new `--out-dir` for
each sweep; an existing output directory is rejected.

Both pipelines use date/pipeline/timestamp output directories, configuration
snapshots, environment freezing, dataset fingerprints, manifest history,
prediction validation, official metrics, and competition submission checks.
Training and inference commands require CUDA and fail explicitly on macOS;
preparation and unit tests can run on macOS. A Linux one-epoch subset test
is still required before a full run. No automatic resume is provided in
this initial YOLO26 entry point.
Existing training outputs are not overwritten; prepare a fresh run instead.

On macOS ARM64, the same root project installs native PyTorch for development
and excludes the Linux-only MMDetection dependencies:

```bash
uv sync --locked
```

`environments/cu128/` and `scripts/setup_cuda_cu128.sh` retain the independent
separately locked CUDA 12.8 environment. Select it explicitly with `uv run --project
environments/cu128 --locked ...` or `EGO_PYTHON`; the baseline helper now uses
the root project by default.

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

To smoke-check the baseline orchestration contract without launching CUDA
training, run the focused pipeline test:

```bash
uv run --no-sync python -m unittest tests.test_stage1.Stage1Tests.test_baseline_pipeline_smoke -v
```

It exercises preflight, preparation, train, validation inference, evaluation,
test inference, submission export, and completion recording in order, with the
expensive stages stubbed. Use `device-smoke` separately to check an actual
short forward/backward/optimizer pass on a supported device.

The source data has one train annotation (`id=482256`) with zero bbox width.
`check-data` reports it as an error. The run preparation step creates a derived
`train.json` without that single annotation inside the run directory, records
its ID and both source and derived SHA256 hashes, and leaves `resource/data`
untouched. Boxes extending beyond image bounds are reported as warnings; these
are present in both train and val and are not silently clipped. Review the
HTML gallery visually before starting a full training run.

## Shared MMDetection training augmentation

Both Python baseline configs and their experiment variants inherit
`configs/baseline/_base_/yolo26_augmentation.py` through the Faster R-CNN R50 or
Deformable DETR R50 config. This replaces their training pipeline with
640 x 640 inputs, cached Mosaic (probability 1.0), centered scale changes
(0.5–1.5), translation (0.1), HSV gains (0.015/0.7/0.4), and horizontal
flipping (0.5). MixUp, CutMix, rotation, shear, and vertical flipping stay
disabled, matching the current YOLO26 defaults.

`CloseMosaicHook` switches to single-image training for the final five epochs
of the resolved training budget, including the 50-epoch DETR variants and
resumed runs. It retains geometric, HSV, and flip augmentation and restarts
persistent DataLoader workers when switching. `YOLO26RandomAffine` handles
both the Mosaic cache warmup and the final single-image stage;
`YOLO26HSVRandomAug` matches the locked Ultralytics HSV implementation.

Cached Mosaic samples from a worker-local cache (20 images, with four warmup
samples), so this is a corresponding augmentation recipe rather than an
identical Ultralytics pipeline. Deformable DETR validation/test use the same
deterministic resize and padding as training: keep the aspect ratio, resize
within 640 x 640, then pad to a 640 x 640 canvas with pixel value 114.
`img_shape` describes the full square canvas; `ori_shape` and `scale_factor`
preserve original-image coordinate restoration. Validation loads annotations;
unlabeled test inference does not. Random training augmentation is excluded.
All Deformable DETR variants inherit this evaluation pipeline from the R50
baseline. Faster R-CNN validation/test resizing remains (1333, 800).
Each detector retains its own pixel normalization, optimizer, and schedule.
Run configs snapshot the inherited pipeline and hook. Existing run snapshots
keep their saved preprocessing; changing source configs does not update them.
Source data and YOLO26 YAML configs are unchanged. This changes the training recipe
of existing MMDetection configs; compare with prior runs using their saved
`config.py`, and assess any accuracy gain with the course validation AP.

## Offline image preprocessing

The preprocessing command is separate from detector training. It writes a new
COCO dataset under an output directory that must not exist yet:

```bash
uv run --no-sync python -m ego_detection preprocess-images \
  --data-root resource/data --out-root outputs/processed_images \
  --brightness 1.0 --contrast 1.0 --saturation 1.0

uv run --no-sync python -m ego_detection run-baseline \
  --config configs/baseline/faster_rcnn_r50_fpn_giou_20e.py \
  --data-root outputs/processed_images --gpus 4
```

Only images with a short side below 800 pixels are enlarged, using Lanczos
interpolation and at most 2× magnification. Brightness, contrast, and saturation
factors default to `1.0`, which leaves colors unchanged; an unchanged image is
copied without recompression. The command adjusts COCO image dimensions, bbox
coordinates, and areas using the dimensions of the saved image. It processes
train, val, and test with the same settings and records them in
`preprocessing_record.json` and each COCO file's `info.preprocessing`. The
dataset checker allows all splits to omit preprocessing metadata, and rejects
invalid metadata or differences between splits. Input files are never changed.
The original invalid
train annotation remains in the derived dataset and is handled by the baseline's
existing preparation step. `check-data --data-root outputs/processed_images`
will therefore still report that one known error.

At preparation time, the baseline snapshots the dataset preprocessing settings
in `data_validation.json`, `parameters.json`, and `manifest.json`. Validation
adds the same settings to `logs/metrics.json`; the `run-baseline` command also
includes them in its final JSON result. For an original dataset with no
preprocessing metadata, these fields are `null`.

The detector's own resize pipeline still controls its input resolution. Compare
validation metrics with the original dataset before attributing any detection
gain to preprocessing.

## Baseline run

The command creates a unique run directory. It performs data checks, snapshots the
resolved MMEngine config, trains, exports val predictions, calls the official
evaluator, exports test predictions, validates both JSON files, and writes a
manifest and environment record.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection run-baseline \
  --config configs/baseline/faster_rcnn_r50_fpn_giou_20e.py --gpus 4

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection run-baseline \
  --config configs/baseline/deformable_detr_r50.py --gpus 4
```

The root project installs `src/ego_detection` in editable mode. The runner uses
`torch.distributed.run --nproc_per_node 4` with the NCCL backend for four GPUs.
`CUDA_VISIBLE_DEVICES` selects physical GPUs; `--gpus` specifies their count.

For Deformable DETR with an effective global batch of 64, use the accumulation
overlay (four images per GPU):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection run-baseline \
  --config configs/experiments/deformable_detr/deformable_detr_r50_tune_adamw_accum64.py --gpus 4
```

Preparation sets `optim_wrapper.accumulative_counts` to
`64 / (per_gpu_batch_size * GPU count)`: four steps on four GPUs, two on eight,
or sixteen on one. A global microbatch that does not divide 64 is rejected.
MMEngine's `OptimWrapper` handles loss normalization, gradient synchronization,
clipping and optimizer updates. Its final incomplete accumulation window is
flushed at the end of training and can have fewer than 64 images; accumulation
can cross epoch boundaries. The epoch-based LR schedule remains unchanged.

The overlay retains the inherited linear LR policy: AdamW starts at
`2e-4 * 64 / 32 = 4e-4`, with the existing parameter-wise multipliers.
[MMEngine 0.10.7's automatic LR scaling](https://github.com/open-mmlab/mmengine/blob/v0.10.7/mmengine/runner/runner.py#L864-L915)
only considers the microbatch, so preparation resolves scaling once and disables
it in the generated config. Use `run-baseline` or `prepare` followed by `train`;
the source overlay requires preparation before invoking MMDetection directly.
`config.py` saves the resolved accumulation and optimizer settings;
`parameters.json` and `manifest.json` record `global_batch_size` (per iteration),
`accumulative_counts`, and `effective_batch_size` (per full optimizer update).
`parameters.json` also retains `resolved_auto_scale_lr` for the applied factor.

After environment setup, the helper uses the root `.venv` by default:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_baseline.sh \
  configs/baseline/faster_rcnn_r50_fpn_giou_20e.py 4
```

An explicit run directory is accepted as the third argument. `EGO_PYTHON`
can override the interpreter.
Both baseline configs enable deterministic PyTorch algorithms. The runner sets
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA training, or preserves an explicit
`:16:8` setting, and records the actual value in `environment.txt`,
`parameters.json`, and `manifest.json`. When invoking the supplied
`resource/mm/tools/train.py` directly, set this variable before starting Python.
The runner also sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for MMEngine checkpoint
loading because MMEngine 0.10.x checkpoints contain `HistoryBuffer` objects;
use this only with checkpoints from trusted sources.

### Fixed 80-epoch AdamW and MuSGD comparison

Run the four matched MMDetection experiments sequentially on the Linux training host:

```bash
uv run --no-sync python scripts/run_mmdet_optimizer_comparison.py \
  --output-root outputs/20261020/fixed80_adamw_musgd_comparison \
  --gpus 8 --devices 0,1,2,3,4,5,6,7
```

For the same four experiments with ImageNet-pretrained ResNet-101 backbones,
add `--backbone-depth 101` and use a fresh output root. These configurations
change only backbone depth and `torchvision://resnet101` initialization relative
to their ResNet-50 counterparts; all training and inference settings are inherited.

The order is Deformable DETR AdamW, Faster R-CNN AdamW, Deformable DETR MuSGD,
and Faster R-CNN MuSGD. Each experiment starts from its ImageNet backbone,
uses effective batch 64 (8 GPUs x 4 images x 2 accumulation), and runs 80 epochs
without early stopping. LR decays at epoch 64 and Mosaic closes for epochs 76-80.
The historical `_es5_aug.py` configurations retain their original behavior.

AdamW resolves to LR `4e-4`; MuSGD resolves to LR `0.01`, momentum `0.9`,
Nesterov enabled, and blend `muon=0.2, sgd=1.0`. The MuSGD adapter uses the
pinned Ultralytics implementation, enables Muon for 2D/4D tensors, and keeps
other tensors on SGD while preserving MMEngine LR multipliers. Weight decay,
gradient clipping, augmentation, seeds, and data are shared. Different optimizer
learning rates make this a comparison of explicit optimizer recipes.

The runner freezes resolved configs, validates all four datasets before launch,
and records code hashes, run paths, commands, PIDs, and results in `status.json`.
It waits for idle GPUs, runs one experiment at a time, and stops the sequence on
failure, an incomplete 80-epoch run, or mismatched validation/submission weights.
`01_runner.log` through `04_runner.log` capture each complete pipeline.

### Output and traceability

`run-baseline` explicitly uses `checkpoints/best.pth` for both validation and
test inference, so `logs/metrics.json`, the returned metrics, and `submission.csv`
correspond to the same weights. `manifest.json` records the actual checkpoint
for each inference split. For older runs, check `infer_val_checkpoint` and
`infer_test_checkpoint` before associating validation metrics with a submission.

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
The same entry point accepts `configs/baseline/deformable_detr_r50.py`; each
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

For offline WBF search, inference fingerprint requirements, and explicit legacy
replay, see [the WBF guide](docs/WBF.md).
