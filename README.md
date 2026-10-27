# AIAA 4220 Project 2 — Egocentric Object Detection

This repository implements the experiments in the
[Project 2 report](docs/AIAA_4220_Project_2_Report.docx): controlled detector
training, RF-DETR inference studies, and a final ensemble of three RF-DETR 2XL
checkpoints and one YOLO26X P2 checkpoint. The final system reaches **0.908683
COCO validation AP**, with a recorded Kaggle public score of **0.91478**.

Complementary predictions and consistent preprocessing contributed more than
small training-parameter changes. This README describes the final method first,
then provides commands for its source models and the report's training
comparisons. Run all commands from the repository root.

## Contents

- [Results and evaluation scope](#results-and-evaluation-scope)
- [Final inference method](#final-inference-method)
- [Data and environments](#data-and-environments)
- [Reproduce the inference study and final submission](#reproduce-the-inference-study-and-final-submission)
- [Train the four final source models](#train-the-four-final-source-models)
- [Reproduce the training comparisons](#reproduce-the-training-comparisons)
- [Validate outputs and inspect evidence](#validate-outputs-and-inspect-evidence)
- [Repository map and historical material](#repository-map-and-historical-material)

## Results and evaluation scope

The primary metric is COCO bounding-box AP over IoU 0.50:0.05:0.95, ten classes,
and `maxDets=100`. Final comparisons evaluate original-image pixel `xywh`
predictions against the original course validation annotations. Native framework
metrics select checkpoints and are recorded separately from common-evaluator AP.

| System | Validation AP | AP50 | AP75 | Report location |
| --- | ---: | ---: | ---: | --- |
| Faster R-CNN R50 historical reference | 0.773 | 0.943 | 0.885 | Table 2; Appendix H E2 |
| Deformable DETR R50 historical reference | 0.768 | 0.963 | 0.885 | Table 2; Appendix H E2 |
| YOLO26X P2 seed 2077, fresh FP32 view | 0.884027 | 0.980781 | 0.943996 | Table 2 |
| RF-DETR seed 666, 880 pixels | 0.891887 | 0.984691 | 0.956107 | Table 2 |
| RF-DETR seed 666, 960 pixels | 0.892375 | 0.982893 | 0.955396 | Table 2 |
| Final RF-DETR + YOLO ensemble | **0.908683** | **0.985742** | **0.969057** | Tables 2, 3; Appendix F |

The frozen study's family representatives show where the gain came from:

| Search-selected family representative | Views | Confirmation AP | Full validation AP |
| --- | ---: | ---: | ---: |
| RF666 at 960, single view | 1 | 0.882423 | 0.892375 |
| RF666 multi-scale and horizontal flip | 8 | 0.888035 | 0.898312 |
| Three RF checkpoints with multi-scale and flip | 24 | 0.892298 | 0.901933 |
| Add the complementary YOLO view | 25 | 0.896916 | 0.908337 |
| Add geometry score adjustment | 25 | **0.897569** | **0.908683** |

Each row is a searched family recipe, so this sequence does not independently
isolate every component. The final gain over the search-selected RF960 baseline
is 0.016308 AP, or 1.6308 AP points; geometry adds only 0.000346 full AP.

**Evaluation limits.** Search uses 563 validation images and confirmation uses
437, with a frozen `group_id` partition. All 1,000 images previously served
training validation or development. Train and validation also share 244 capture
groups and 1,343 instance IDs. Confirmation is an internal acceptance check;
these results do not establish performance on a group-disjoint split. Only 51
validation boxes are COCO-small, so small-object AP has limited support.

**Leaderboard records.** Public `0.91478` is user-reported and recorded in the
[test reproduction report](outputs/analysis/rfdetr_090868_test_reproduction_20261024_221536/TEST_REPRODUCTION_REPORT.md).
The Project 2 report's cover table and Table 2 list private `0.91342`, while its
Section 9 still says private scoring is pending. Treat that private value as a
report entry with an unresolved status inconsistency. Neither leaderboard value
is a locally computed validation metric or a parameter-selection input.

## Final inference method

The final four checkpoints are RF-DETR 2XL seeds **42, 666, 888** and YOLO26X P2
seed **2077**. RF-DETR uses a windowed DINOv2 base encoder, P4 projection,
hidden dimension 512 and five decoder layers, initialized from official
`rf-detr-xxlarge.pth`. YOLO adds a stride-4 P2 head and initializes compatible
layers from `yolo26x.pt`.

| Stage | Frozen setting |
| --- | --- |
| RF views | Each seed at 800, 880, 960, 1040 pixels, original and horizontal flip: 24 views |
| Within each RF seed | Equal-weight WBF, IoU 0.75, `conf_type=max` |
| Across RF seeds | Weights `666:42:888 = 2:1:1`, WBF IoU 0.90, `box_and_model_avg` |
| YOLO view | Seed 2077, 960 pixels, batch 4, square inference, `augment=False`: one view |
| Across architectures | RF:YOLO weights `2:1`, WBF IoU 0.90, `box_and_model_avg` |
| Geometry adjustment | `score * sqrt((2 * u_RF + u_YOLO) / 3)` on the complete final WBF candidate pool |
| Final selection | Highest-scoring 100 detections per image after geometry adjustment |

Here `u_RF` and `u_YOLO` are maximum same-class IoU support from each component.
The adjustment changes scores and ranking while preserving coordinates. It is a
geometric heuristic, not a calibrated correctness probability.

Raw inference uses confidence `0.0001` and at most 300 detections per image;
each view is reduced to top 100 before fusion. WBF skips scores below `0.001`.
RF preprocessing uses RGB uint8 images, the official floating-point conversion,
antialiased square resizing and ImageNet normalization. Official views use FP32;
TF32 is disabled **after** model loading. Flipped coordinates are restored once,
and boxes are clipped to image bounds. YOLO retains its own preprocessing.

The executable study plan is
[`inference_optimization_20261024.json`](configs/experiments/rfdetr/inference_optimization_20261024.json).
The selected graph and intermediate recipes are preserved in the historical
[`selection.json`](outputs/analysis/20261024_130509_rfdetr_inference_optimization/selection.json).

## Data and environments

### Course data

Supply the course subset in this layout; datasets and weights are not distributed
through Git:

```text
resource/data/
├── images/{train,val,test}/       # 10,000 / 1,000 / 2,000 images
├── labels/{train,val}/           # Supplied YOLO labels
├── train.json                    # 42,493 source annotations
├── val.json                      # 4,195 original validation annotations
├── test.json                     # Image metadata without test labels
└── dataset.yaml
```

Class IDs follow the supplied mapping: pillow, box, book, bottle, chair, mug,
door, shelf, plate and sofa. Image filenames in metadata resolve under
`resource/data/images/`.

After environment setup below, inspect data and generate a preview:

```bash
uv run --locked --no-sync python -m ego_detection check-data
uv run --locked --no-sync python -m ego_detection preview --count 24
```

On the original data, `check-data` reports annotation `482256` with zero width
and returns a nonzero exit status. Inspect its generated report rather than
editing the supplied annotation. RF preparation clips training boxes and removes
that box plus 12 clipped-empty boxes, retaining 42,480 annotations. YOLO prepares
cleaned derived labels; MMDetection removes the zero-width annotation in its own
derived JSON. All validation evaluation retains the original annotations,
including out-of-image boxes. Cleaning policies differ by adapter.

### Linux CUDA host

The report's training hardware is RTX 3090 with 24 GB per GPU. The locked root
environment uses Python 3.10, PyTorch `2.7.1+cu128`, torchvision `0.22.1+cu128`,
NumPy `1.26.4`, MMEngine `0.10.7`, MMCV `2.1.0`, MMDetection `3.3.0` and
Ultralytics `8.4.165`. Use a compatible NVIDIA driver and CUDA-supported C/C++
compiler. Setup installs pinned CUDA 12.8.1 toolkit components, builds MMCV
operations and checks the requested visible GPUs:

```bash
NUM_GPUS=8 bash scripts/setup_cuda_root.sh
bash scripts/setup_reproduction_env.sh analysis
bash scripts/setup_reproduction_env.sh rfdetr
bash scripts/setup_reproduction_env.sh rfdetr-analysis
```

RF-DETR uses `rfdetr==1.11.2` and `rfdetr-plus==1.1.0`. The analysis overlay
includes `ensemble-boxes==1.0.9`, `pycocotools==2.0.11` and
`faster-coco-eval==1.8.0`. Auxiliary environments reuse base packages through
explicit `.pth` files and verify the complete frozen version list. Keep them
under `.venvs/`; do not run `uv sync` inside them. See
[environment definitions](environments/README.md) for the role-specific locks.
Setup does not download RF weights or launch training. RF-DETR+ use requires
the applicable PML-1.0 acceptance and a valid Roboflow account.

`CUDA_VISIBLE_DEVICES` selects physical devices; `--gpus` is their count for
MMDetection/YOLO. RF distributed ranks must equal the saved configuration's
`train.devices * train.num_nodes`. Changing the GPU count can change batch size,
LR scaling or trajectories and is a new experimental setting.

### macOS development

```bash
uv sync --locked
uv run --locked --no-sync python -m unittest discover -s tests -v
```

macOS supports development, data checks and preparation. Detector training and
the report's inference procedures require Linux CUDA. `device-smoke` exercises
a small diagnostic network; it does not validate detector training. The root
CUDA environment is `.venv`; `environments/cu128/` is a retained legacy project.

## Reproduce the inference study and final submission

There are three distinct tasks:

| Task | Required inputs | What it establishes |
| --- | --- | --- |
| Retrain source models | Course data and official pretrained weights | New training runs under the reported recipes; no guarantee of identical checkpoints |
| Replay original-checkpoint inference | Original trained checkpoints, source metadata, frozen partition and environments | Reproduction of historical views, selected predictions and submission |
| Recombine saved predictions | Audited historical per-view predictions and frozen selection records | Postprocessing replay; no fresh model inference |

The maintained sequence below reruns the **139-candidate study**, freezes its
proposal, confirms it, and exports test predictions. It uses **29 validation
views from five checkpoints**, including YOLO26L seed 42 as a search alternative.
The accepted final recipe uses only 25 views from four checkpoints. Repeating
the study therefore needs more inputs than running only the accepted graph.

### 1. Restore the required historical artifacts

The frozen plan identifies every checkpoint, metadata file and SHA256. Required
sources are:

| Source | Historical run under `outputs/` | Checkpoint relative to that run |
| --- | --- | --- |
| R42 | `rfdetr2xl_20261023_deploy/jobs/20261023_165816_seed42_8gpu_b4_80e_es5/run` | `checkpoint_best_ema.pth` |
| R666 | `rfdetr2xl_20261023_deploy/jobs/20261023_194208_seeds666_888_4gpu_b8_80e_es5/seed666/run` | `checkpoint_best_ema.pth` |
| R888 | `rfdetr2xl_20261023_deploy/jobs/20261023_194208_seeds666_888_4gpu_b8_80e_es5/seed888/run` | `checkpoint_best_ema.pth` |
| YX | `20261022/yolo26x_2077/202610221337` | `ultralytics/weights/best.pt` |
| YL, search only | `20261022/yolo26l_42/202610221147` | `ultralytics/weights/best.pt` |

Also restore RF `training_config.json` files, YOLO `parameters.json` and
`category_mapping.json`, and
`outputs/analysis/20261024_130509_rfdetr_inference_optimization/partition.json`.
This partition must match the plan's SHA256. These ignored artifacts must be
obtained from original experiment storage; a fresh clone is insufficient.

For users with access to the original training host, preview manual sync before
applying it. Defaults target `sujunhang@3090-server`; override `--remote` and
`--remote-project` for another accessible copy:

```bash
uv run --locked --no-sync python scripts/sync_outputs.py \
  --lightweight --include-external --include-weights
uv run --locked --no-sync python scripts/sync_outputs.py \
  --apply --lightweight --include-external --include-weights
```

`--include-weights` is necessary for `.pt` and `.pth` files; default lightweight
sync omits them. This option can transfer weights beyond the final four models.
Supply source images separately. Sync preserves local-only runs and backs up
conflicts under `outputs/maintenance/`. Historical path prefixes are relocated
by `src/ego_detection/paths.py` without rewriting saved metadata bytes.

Before GPU work, check the plan's required files and fingerprints:

```bash
PYTHONPATH=src .venvs/rfdetr-analysis/bin/python - <<'PY'
import json
from pathlib import Path
from ego_detection.artifacts import file_sha256
from ego_detection.paths import relocate

plan = relocate(json.loads(Path(
    "configs/experiments/rfdetr/inference_optimization_20261024.json"
).read_text()))
checks = [("partition", plan["validation_partition"]["path"],
           plan["validation_partition"]["sha256"])]
for split, record in plan["metadata"].items():
    checks.append((split, record["path"], record["sha256"]))
for name, source in plan["sources"].items():
    for path_key, hash_key in (
        ("checkpoint", "checkpoint_sha256"),
        ("metadata", "source_metadata_sha256"),
        ("category_mapping", "category_mapping_sha256"),
    ):
        if path_key in source:
            checks.append((f"{name}/{path_key}", source[path_key], source[hash_key]))
for label, path, expected in checks:
    if file_sha256(Path(path)) != expected:
        raise SystemExit(f"Fingerprint mismatch: {label}: {path}")
    print(f"OK {label}")
PY
```

Do not replace expected hashes with those from newly trained models and claim
historical identity. New sources require a separately recorded experiment plan.

### 2. Run validation inference, search and confirmation

The current inference supervisor requires **exactly eight GPUs**, each reporting
less than 512 MiB used memory. It dispatches workers to physical indices 0–7 and
uses a deployment lock. Its scheduling is not configurable by a `--gpus`
argument. Fewer-GPU scheduling would require a code change and separate validation.

Use a new work directory. In a Bash shell, run stages in order and stop if any
stage fails:

```bash
set -euo pipefail
export PYTHONPATH=src
export EGO_RFDETR_ANALYSIS_DIR="$PWD/outputs/analysis/rfdetr_report_replay"

.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/initialize.py \
  --config configs/experiments/rfdetr/inference_optimization_20261024.json \
  --work-dir "$EGO_RFDETR_ANALYSIS_DIR"
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/run_inference.py --split val
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py search
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py confirm
```

Initialization checks and copies the original partition. Search writes
`search_registry.json` and `frozen_shortlist.json` before confirmation.
Confirmation accepts the proposal only if search and confirmation AP both beat
the search-selected single view. It checks standard versus fast COCO AP/AP50/AP75
within `1e-6`. Do not retune after inspecting confirmation results.

### 3. Infer selected test views and export

Continue in the same shell after confirmation succeeds:

```bash
VIEWS=$(.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py test_views)
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/run_inference.py \
  --split test --views "$VIEWS"
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py export
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/report.py
```

The output directory contains `plan.json`, `partition.json`, frozen search and
selection records, `summary.json`, `REPORT.md`, per-view predictions under
`artifacts/fresh/`, and these final files:

```text
artifacts/selected/
├── val.bbox.json
├── test.bbox.json
├── submission.csv
└── source_provenance.json
```

Export checks source identity and matching val/test inference settings, validates
COCO predictions and compares CSV detections against the test JSON. It performs
no Kaggle upload. `uploaded: false` records the export operation, not subsequent
user submissions.

### 4. Compare with the recorded result

The historical selection is `geometry_power_0.5`, with 139 candidates, 25 selected
views, full AP `0.9086829120551695`, AP50 `0.985741901511914`, AP75
`0.9690572583820871`, search AP `0.9184706450354423` and confirmation AP
`0.8975689742334387`. The submission has **2,000 rows and 199,903 detections**.

| Artifact | Historical SHA256 |
| --- | --- |
| `val.bbox.json` | `825b25f897cd0e893ade361cee4cae66c0f0f2b0bcc07b19ff5935899c212a70` |
| `test.bbox.json` | `354494ee06d348700128610dec43a1a766142461cf42da9d4e61dbe5d6b347d7` |
| `submission.csv` | `b4ef8f271ef41067e1b047f0180cd6a8f22f051d1e3428401c5b696311152faf` |

On the original server and checkpoints, separate fresh replays matched all
25 selected validation views, all 25 selected test views and final output bytes.
See the [validation replay record](outputs/analysis/rfdetr_090868_reproduction_20261024_211707/REPRODUCTION_REPORT.md)
and [test replay record](outputs/analysis/rfdetr_090868_test_reproduction_20261024_221536/TEST_REPRODUCTION_REPORT.md).
These were inference reproductions, not repeated training experiments. The
486.92-second validation replay measured a concurrent GPU workload rather than
single-image deployment latency. Check byte identity on another hardware/software
stack rather than assuming it.

## Train the four final source models

These commands create new runs. Preserve original source directories and use
fresh output paths. Reported epochs and scores describe historical completed
runs; they are reference observations, not promised retraining scores.

### RF-DETR 2XL seeds 42, 666 and 888

Use `.venvs/rfdetr`. Obtain the official pretrained weight from the URL in the
promoted RF configuration and place it at
`outputs/rfdetr2xl_20261023_deploy/weights/rf-detr-xxlarge.pth`.
The trainer verifies official MD5 `e3204689c1f0280427e4c33e6a2ac6cd`, records
SHA256 provenance, checks package versions and audits the actual AdamW optimizer.

Prepare the derived training/validation layout once:

```bash
PYTHONPATH=src .venvs/rfdetr/bin/python scripts/prepare_rfdetr_data.py \
  --data-root resource/data --output outputs/report_retrain/rfdetr_dataset
```

| Seed | Config filename under `configs/experiments/rfdetr/` | GPUs × batch per GPU | Actual epochs | Best EMA epoch, one-based | Fresh 880 AP |
| --- | --- | --- | ---: | ---: | ---: |
| 42 | `20261023_165816_seed42_8gpu_b4_80e_es5.json` | 8 × 4 | 32 | 28 | 0.884344 |
| 666 | `20261023_194208_seeds666_888_4gpu_b8_80e_es5_seed666.json` | 4 × 8 | 49 | 49 | 0.891887 |
| 888 | `20261023_194208_seeds666_888_4gpu_b8_80e_es5_seed888.json` | 4 × 8 | 29 | 29 | 0.883030 |

All three use global batch 32 without accumulation, 880-pixel training with
per-batch multi-scale, AdamW head LR `1e-4`, encoder LR `5e-5`, weight decay
`1e-4`, BF16, EMA decay `0.993`, gradient checkpointing and clipping at `0.1`.
The epoch cap is 80, early-stop patience is 5 and `min_delta=0.001`. The stopping
monitor and best-EMA selection differ, so a smaller numerical best-EMA improvement
can occur in the final stopped epoch.

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  .venvs/rfdetr/bin/python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29501 \
  --nnodes=1 --nproc_per_node=8 scripts/train_rfdetr.py \
  --config configs/experiments/rfdetr/20261023_165816_seed42_8gpu_b4_80e_es5.json \
  --dataset-dir outputs/report_retrain/rfdetr_dataset \
  --run-dir outputs/report_retrain/rfdetr_seed42 --accept-platform-model-license

PYTHONPATH=src CUDA_VISIBLE_DEVICES=0,1,2,3 \
  .venvs/rfdetr/bin/python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29501 \
  --nnodes=1 --nproc_per_node=4 scripts/train_rfdetr.py \
  --config configs/experiments/rfdetr/20261023_194208_seeds666_888_4gpu_b8_80e_es5_seed666.json \
  --dataset-dir outputs/report_retrain/rfdetr_dataset \
  --run-dir outputs/report_retrain/rfdetr_seed666 --accept-platform-model-license

PYTHONPATH=src CUDA_VISIBLE_DEVICES=4,5,6,7 \
  .venvs/rfdetr/bin/python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29502 \
  --nnodes=1 --nproc_per_node=4 scripts/train_rfdetr.py \
  --config configs/experiments/rfdetr/20261023_194208_seeds666_888_4gpu_b8_80e_es5_seed888.json \
  --dataset-dir outputs/report_retrain/rfdetr_dataset \
  --run-dir outputs/report_retrain/rfdetr_seed888 --accept-platform-model-license
```

These blocks run sequentially when pasted together. Historically seeds 666/888
ran concurrently on disjoint GPU sets; they may run in separate shells after
seed 42 finishes. Different GPU/batch allocations make this a collection of
useful sources rather than a controlled seed-only comparison. Check normal exit,
training logs, `optimizer_runtime_verification.json` and `checkpoint_best_ema.pth`;
old status files alone may be stale.

### YOLO26X P2 seed 2077

The maintained final-source configuration is
[`configs/experiments/seed/yolo26x_2077.yaml`](configs/experiments/seed/yolo26x_2077.yaml).
It inherits the tuned P2 recipe and sets seed 2077, a 100-epoch cap and patience
10. The saved run finished 94 epochs and selected epoch 84. Training uses 960
pixels, 8 GPUs × 4 images, MuSGD LR `0.005`, momentum `0.937`, weight decay
`0.0005`, three warmup epochs and a linear schedule with final factor `0.01`.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_yolo26.sh \
  --config configs/experiments/seed/yolo26x_2077.yaml --gpus 8 \
  --run-dir outputs/report_retrain/yolo26x_seed2077
```

The pipeline prepares derived labels, trains, infers validation, runs the course
evaluator, infers test and exports a validated CSV. It selects native
`ultralytics/weights/best.pt`, also exposed as `checkpoints/best.pt`. Native
fitness is separate from course AP. The ordinary YAML prediction defaults are
`conf=0.001`, `max_det=100`; the RF study generates a separate fresh FP32 view
with the final inference contract above. Earlier pipeline AP `0.882938` and
fresh study AP `0.884027` describe different inference settings.

Official YOLO initialization weights are cached under
`outputs/cache/yolo26/8.4.165/`; `EGO_YOLO_WEIGHTS_DIR` can select another cache.
The four selected training intervals total 65.189 GPU hours in the report.
This excludes wider development search and is not a complete project compute budget.

## Reproduce the training comparisons

Use each experiment's configuration, GPU allocation and common evaluator.
Commands below launch full runs into fresh `outputs/report_controls/`
directories. Run shell loops in Bash with `set -euo pipefail` so failures stop
the sequence. Small single-seed differences and three-decimal ties do not
establish statistically reliable rankings.

### Appendix B — YOLO learning rate and momentum

Five completed runs share YOLO26X P2, 960 pixels, 80 epochs, seed 3407, MuSGD
and 8 GPUs × 4 images. Configurations inherit the tuned recipe:

| Filename under `configs/experiments/learning_rate/` | `lr0` | Momentum | Course AP |
| --- | ---: | ---: | ---: |
| `yolo26x_80e_960p_p2_002_937.yaml` | 0.002 | 0.937 | 0.877 |
| `yolo26x_80e_960p_p2_002_95.yaml` | 0.002 | 0.950 | 0.878 |
| `yolo26x_80e_960p_p2_002_98.yaml` | 0.002 | 0.980 | 0.878 |
| `yolo26x_80e_960p_p2_005_95.yaml` | 0.005 | 0.950 | 0.876 |
| `yolo26x_80e_960p_p2_005_98.yaml` | 0.005 | 0.980 | 0.875 |

```bash
for config in configs/experiments/learning_rate/*.yaml; do
  name=$(basename "$config" .yaml)
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_yolo26.sh \
    --config "$config" --gpus 8 --run-dir "outputs/report_controls/lr_momentum/$name"
done
```

This is an incomplete 2 × 3 design: the matched study has no `0.005/0.937` cell.
The later final seed-2077 source does not fill that cell because its seed and
stopping budget differ. Native peaks and course AP can rank these runs differently.
Historical evidence: `outputs/analysis/20261018_20261019_lr0_momentum/`.

### Appendix C — Optimizer, backbone and stopping schedule

Run four R50 and four R101 experiments sequentially. Each uses 960-pixel
training, seed 3407, 8 GPUs × 4 images × 2 accumulation, nominal effective batch
64 and a fixed 80 epochs without early stopping:

```bash
uv run --locked --no-sync python scripts/run_mmdet_optimizer_comparison.py \
  --output-root outputs/report_controls/fixed80_r50 \
  --backbone-depth 50 --gpus 8 --devices 0,1,2,3,4,5,6,7
uv run --locked --no-sync python scripts/run_mmdet_optimizer_comparison.py \
  --output-root outputs/report_controls/fixed80_r101 \
  --backbone-depth 101 --gpus 8 --devices 0,1,2,3,4,5,6,7
```

| Detector | R50 AdamW | R50 MuSGD | R101 AdamW | R101 MuSGD |
| --- | ---: | ---: | ---: | ---: |
| Deformable DETR | 0.755 | 0.754 | 0.753 | 0.755 |
| Faster R-CNN | 0.734 | 0.729 | 0.745 | 0.737 |

AdamW resolves to main LR `4e-4`; MuSGD uses `0.01`, momentum `0.9`, Nesterov
and Muon/SGD weights `0.2/1.0`. These compare explicit optimizer recipes with
different learning rates. LR drops after epoch 64 and Mosaic closes for epochs
76–80. Keep the fixed-budget `*_aug.py` configurations selected by the runner;
historical `*_es5_aug.py` configurations stop early and answer a different question.
Patience replays in Appendix C are diagnostics on saved curves, not additional
completed detector runs.

The runner freezes configurations, verifies matching data, records source hashes
and stops on failure, fewer than 80 validation epochs or mismatched val/test
checkpoints. Review `status.json`, `01_runner.log` through `04_runner.log` and
each run's metrics. Historical evidence is under
`outputs/analysis/fixed80_adamw_musgd_20261021/` and
`outputs/analysis/fixed80_r101_vs_r50_20261022/`.

### Appendix D — Augmentation and nominal batch size

These recipes share MuSGD LR `0.01`, momentum `0.9`, P2, 960 pixels, 80 epochs,
seed 3407 and physical global batch 32:

| Configuration under `configs/experiments/` | Change from control | Course AP |
| --- | --- | ---: |
| `yolo26/yolo26x_80e_960p_p2_musgd.yaml` | Control | 0.877 |
| `data_enhance/yolo26x_80e_960p_p2_mosaic_05.yaml` | Mosaic probability 0.5 | 0.879 |
| `data_enhance/yolo26x_80e_960p_p2_scale_03.yaml` | Scale jitter 0.3 | 0.878 |
| `batch_size/yolo26x_80e_960p_p2_musgd_nbs128.yaml` | `nbs=128` | 0.877 |
| `batch_size/yolo26x_80e_960p_p2_musgd_nbs256.yaml` | `nbs=256` | 0.875 |

```bash
for relative in \
  yolo26/yolo26x_80e_960p_p2_musgd.yaml \
  data_enhance/yolo26x_80e_960p_p2_mosaic_05.yaml \
  data_enhance/yolo26x_80e_960p_p2_scale_03.yaml \
  batch_size/yolo26x_80e_960p_p2_musgd_nbs128.yaml \
  batch_size/yolo26x_80e_960p_p2_musgd_nbs256.yaml; do
  name=$(basename "$relative" .yaml)
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_yolo26.sh \
    --config "configs/experiments/$relative" --gpus 8 \
    --run-dir "outputs/report_controls/augmentation_batch/$name"
done
```

`nbs` changes accumulation and weight-decay scaling; it is not the per-GPU image
batch. With physical batch 32, nominal steady accumulation is approximately
2/4/8 for `nbs=64/128/256`, subject to warmup and rounding.

The joint scale-0.3/Mosaic-0.5 experiment uses the **different tuned control**
with LR `0.005`, momentum `0.937`. Reproduce that pair separately:

```bash
for name in yolo26/yolo26x_80e_960p_p2_musgd_tuned \
            data_enhance/yolo26x_80e_960p_p2_scale_mosaic; do
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run_yolo26.sh \
    --config "configs/experiments/$name.yaml" --gpus 8 \
    --run-dir "outputs/report_controls/joint_augmentation/$(basename "$name")"
done
```

That pair reports AP `0.877 → 0.879` but small-object AP `0.783 → 0.761`.
It does not isolate the two augmentation effects. Historical scale/P2 rows in
Table D1 also differ in batch size, schedule or executed optimizer; they are
development references rather than clean P2 ablations. Saved run snapshots govern
their settings. Not every file in historical `configs/baselines/` remains runnable.

For the fixed-checkpoint confidence/max-detection study, use the original
checkpoint run and a new sweep directory:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync python -m ego_detection sweep-yolo26 \
  --run-dir outputs/20261012/yolo26x_80e_960p_p2_musgd_param_1/202610121220 \
  --sweep-config configs/experiments/inference_sweep/yolo26x_inference_conf_max_det.yaml \
  --out-dir outputs/report_controls/conf_max_det
```

The sweep inherits the saved run's other settings without modifying its
predictions. Appendix D reports AP `0.873/0.875/0.877` for confidence
`0.1/0.01/0.001`; increasing `max_det` from 100 to 200/300 leaves stored AP
unchanged. Historical evidence: saved runs and sweeps under `outputs/20261012/`
and `outputs/20261013/`.

### Appendix E — RF-DETR high learning rate and beta 1

Four promoted configurations matching
`20261023_215659_seed42_adam_8gpu_b8_lr_beta1_*.json` test head LR
`0.005/0.01` × AdamW beta 1 `0.95/0.98`, with encoder LR fixed at `5e-5`.
The directory's historical `adam` label is retained; the executed optimizer is
**AdamW**. Beta 1 is the first-moment coefficient, not SGD momentum.

Use the RF dataset prepared above and eight distributed ranks per run:

```bash
for config in configs/experiments/rfdetr/20261023_215659_seed42_adam_8gpu_b8_lr_beta1_*.json; do
  name=$(basename "$config" .json)
  PYTHONPATH=src CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    .venvs/rfdetr/bin/python -m torch.distributed.run \
    --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29501 \
    --nnodes=1 --nproc_per_node=8 scripts/train_rfdetr.py \
    --config "$config" --dataset-dir outputs/report_retrain/rfdetr_dataset \
    --run-dir "outputs/report_controls/rfdetr_high_lr/$name" \
    --accept-platform-model-license
done
```

| Head LR | Beta 1 | Actual epochs | Native best validation mAP |
| --- | --- | ---: | ---: |
| 0.005 | 0.95 | 21 | 0.814832 |
| 0.005 | 0.98 | 16 | 0.806223 |
| 0.010 | 0.95 | 13 | 0.712595 |
| 0.010 | 0.98 | 13 | 0.706329 |

All four were rejected and none supplies the final ensemble. Their global batch
64 differs from the selected RF sources' 32, and no low-LR/batch-64 control was
run. The gap cannot be assigned solely to LR. Evidence is under
`outputs/rfdetr2xl_20261023_deploy/queues/20261023_215659_seed42_adam_8gpu_b8_lr_beta1/`.

### Other development studies and baselines

Appendix F's earlier four-YOLO/expanded fusion and continuation experiments
precede the final RF study. Use the [WBF guide](docs/WBF.md) and
[strategy exploration record](docs/strategy_exploration_20261023.md) for historical
inputs and entry points. Rejected TTA, candidate-pool, suppression and continuation
branches are not part of the final system. Annotation changes and hard-sample
resampling in Appendix G remain hypotheses without matched training evidence;
see [annotation governance](docs/analysis/annotation_governance_20261020.md).

For a new basic MMDetection run, the maintained entry point remains:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection run-baseline \
  --config configs/baseline/faster_rcnn_r50_fpn_giou_20e.py --gpus 4
CUDA_VISIBLE_DEVICES=0,1,2,3 uv run --locked --no-sync python -m ego_detection run-baseline \
  --config configs/baseline/deformable_detr_r50.py --gpus 4
```

These use current maintained configurations. The report's `0.773/0.768`
historical references come from
`outputs/20260925/faster_rcnn_r50_fpn_giou_20e/202609251327/` and
`outputs/20260929/deformable_detr_r50_tune_adamw_4x8/202609290743/`.
Their saved preprocessing and inference-checkpoint choices take precedence over
current config names. In particular, Appendix A's DETR geometry diagnostic used
the same weights with different resizing/padding; its `0.028` score must not be
treated as a comparable trained-model result.

## Validate outputs and inspect evidence

### Prediction and submission contract

Canonical detections contain `image_id`, `category_id`, `bbox=[x,y,width,height]`
in original-image pixels and a finite confidence score. Kaggle CSV columns are
`id,predictions`, with exactly one row per test image in metadata order. Images
without detections have `[]`; entirely empty submissions are rejected.

```bash
uv run --locked --no-sync python -m ego_detection validate-predictions \
  --metadata resource/data/test.json \
  --pred outputs/analysis/rfdetr_report_replay/artifacts/selected/test.bbox.json
uv run --locked --no-sync python -m ego_detection validate-submission \
  --metadata resource/data/test.json \
  --csv outputs/analysis/rfdetr_report_replay/artifacts/selected/submission.csv
```

Export existing canonical test predictions without training or inference:

```bash
uv run --locked --no-sync python -m ego_detection export-submission \
  --metadata resource/data/test.json \
  --pred outputs/analysis/rfdetr_report_replay/artifacts/selected/test.bbox.json \
  --out outputs/report_exports/submission.csv
```

This checks format and coverage. Test metadata has no ground truth and cannot
produce a local test AP. Use `scripts/compare_submissions.py` to compare two
CSVs; diagnostic reference-label metrics require explicit `--metrics --labels`.

### Run records and checks

MMDetection/YOLO runs preserve effective config snapshots, `parameters.json`,
`environment-lock.txt`, dataset fingerprints, manifests, logs, predictions,
course evaluation and submission artifacts. Course metrics are in
`logs/metrics.json` and `evaluation/val_metrics.txt`; YOLO native curves are in
`ultralytics/results.csv`. Inspect actual optimizer logs and checkpoint identity
before associating metrics with a submission.

RF retraining writes `launch_manifest.json` and
`optimizer_runtime_verification.json` alongside framework outputs. Historical
RF records additionally include `training_config.json`, `metrics.csv`,
`train.log` and `process_exit.json`; a new launch does not recreate every old
orchestration filename. The final study records source/checkpoint/metadata/
prediction hashes in each view's `inference_summary.json` and exported
`source_provenance.json`.

Run the standard suite after implementation changes:

```bash
uv run --locked --no-sync python -m unittest discover -s tests -v
```

Optional dependency tests can skip in the development environment. Exercise
real WBF/COCO paths with the analysis environment:

```bash
PYTHONPATH=src:tests .venvs/analysis/bin/python -m unittest \
  test_stage1.EnsembleTests test_stage1.EnsemblePipelineTests -v
```

Unit tests and config checks do not establish GPU experiment reproduction.
For trusted MMEngine checkpoints, the runner sets
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; it records deterministic settings and
`CUBLAS_WORKSPACE_CONFIG`. Do not edit source annotations, historical configs or
archived source bytes to make a check pass. New experiments belong in fresh
output directories. Ordinary inference overrides on an existing run may replace
its predictions; use isolated output directories for comparisons.

## Repository map and historical material

| Location | Role |
| --- | --- |
| `src/ego_detection/` | Maintained data adapters, detector orchestration, prediction validation, WBF and postprocessing |
| `scripts/` | Environment setup, RF training, optimizer comparison, artifact sync and analysis entry points |
| `configs/baseline/` | Maintained basic detectors and shared architecture/augmentation definitions |
| `configs/experiments/` | Controlled variants, final source seeds and frozen RF study plan |
| `configs/baselines/` | Historical configurations; some retain obsolete relative paths |
| `research/rfdetr_inference/` | Explicit views, staged search, freeze, confirmation and final export |
| `research/legacy/` | Immutable historical source evidence and path-to-SHA256 catalogs |
| `environments/` | Frozen auxiliary runtime definitions and retained legacy CUDA project |
| `resource/` | Supplied course data, MMDetection material and `eval.py`; preserve source files |
| `outputs/` | Ignored derived datasets, weights, logs, metrics, predictions and reports |
| `docs/` | Project report, rubric, course overview and development analyses |

The report's Appendix H maps evidence E1–E9 to dated runs. The final study lives
under `outputs/analysis/20261024_130509_rfdetr_inference_optimization/`; fresh
validation and test reproductions have separate directories linked above.
Links into `outputs/` resolve only after restoring those artifacts. Saved run
configs, actual logs and fingerprints govern historical results; a source
filename or stale status entry alone does not.

The older [Stage 1 engineering plan](docs/AIAA4220_P2_Stage1_Baseline.md),
[research workflow notes](research/README.md) and earlier analyses provide
development context. Use this README's report-aligned paths for the final method.
Check the historical source archive with
`uv run --locked --no-sync python scripts/archive_reproduction_code.py --check`.
