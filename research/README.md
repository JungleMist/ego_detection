# Reproduction code

Maintained detector operations live in `src/ego_detection/` and `scripts/`.
This directory holds the specialized RF-DETR inference study and immutable
historical source evidence extracted from both machines' ignored outputs.
Weights, predictions, logs and historical run configurations stay in `outputs/`.

## RF-DETR training

Eight saved training configurations were promoted to
`configs/experiments/rfdetr/`. Their training parameters are preserved;
project paths are portable and new runs require an explicit output directory.
The names retain the historical experiment labels, including the Adam-labelled
queue whose effective optimizer was corrected to AdamW.

```bash
PYTHONPATH=src .venvs/rfdetr/bin/python scripts/prepare_rfdetr_data.py \
  --output outputs/rfdetr_reproduction/dataset

# Match nproc_per_node to the saved configuration's train.devices. This is a new run:
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0,1,2,3 \
  .venvs/rfdetr/bin/python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29501 \
  --nnodes=1 --nproc_per_node=4 scripts/train_rfdetr.py \
  --config configs/experiments/rfdetr/20261023_194208_seeds666_888_4gpu_b8_80e_es5_seed666.json \
  --dataset-dir outputs/rfdetr_reproduction/dataset \
  --run-dir outputs/rfdetr_reproduction/seed666 \
  --accept-platform-model-license
```

The data preparation command refuses existing output directories, verifies
source images, clips and removes invalid training boxes, and preserves validation
annotations. Training checks package versions and official weight MD5, records
SHA256 provenance, and checks the actual optimizer before training. Existing
official weights and deployment metadata must be present in the synced outputs.
No training is performed by setup or imports.

## RF-DETR inference search

The maintained code is in `rfdetr_inference/`; the frozen plan is
`configs/experiments/rfdetr/inference_optimization_20261024.json`.
The original completed study remains in
`outputs/analysis/20261024_130509_rfdetr_inference_optimization/`.
Create a separate replay directory to avoid overwriting it:

```bash
export PYTHONPATH=src
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/initialize.py \
  --config configs/experiments/rfdetr/inference_optimization_20261024.json \
  --work-dir outputs/analysis/rfdetr_replay
export EGO_RFDETR_ANALYSIS_DIR="$PWD/outputs/analysis/rfdetr_replay"
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/run_inference.py --split val
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py search
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py confirm
VIEWS=$(.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py test_views)
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/run_inference.py --split test --views "$VIEWS"
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/search.py export
.venvs/rfdetr-analysis/bin/python research/rfdetr_inference/report.py
```

The runner checks free GPUs and source fingerprints; it preserves the existing
search/confirmation split, frozen selection procedure and FP32/TF32 behavior.
Internal validation gains are not competition-test scores. The refactor's unit
and environment checks are separate from a new full GPU inference reproduction.

## Historical source archive

`legacy/local-before.json` and `legacy/server-before.json` map each original
output-local source path to a SHA256-named object in `legacy/sources/`.
Identical files share one object. This includes old orchestration, configuration
snapshots, diagnostic scripts and frozen project modules, without installed
third-party packages. Original bytes are retained; archived scripts are evidence,
not the maintained entry points.
`legacy/server-worktree.json` also preserves the original uncommitted server
strategy scripts and test file before consolidation. The three catalogs contain
804 source records backed by 290 unique source objects.

```bash
uv run --no-sync python scripts/archive_reproduction_code.py --check
```

The small notebook in `legacy/` preserves the original local CSV row-editing
example with its large displayed output removed. For maintained comparison use
`scripts/compare_submissions.py`; metrics against local reference labels require
explicit `--metrics --labels`, because competition test metadata has no labels.
