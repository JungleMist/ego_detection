# Repository Guidelines

## Project Structure

Application code is in `src/ego_detection/`: `experiment.py` orchestrates training and evaluation; `data.py`, `predictions.py`, and `submission.py` handle validation and output formats. The six basic model configs are in `configs/baseline/`, with shared definitions in `configs/baseline/_base_/`; model variants and sweeps are grouped under `configs/experiments/`. Helpers are in `scripts/`, and tests are in `tests/test_stage1.py`. `research/` contains specialized inference studies and immutable historical source archives. `resource/` contains supplied course data, MMDetection files, and evaluator; treat these as source material. Keep generated artifacts under ignored `outputs/`. Environment definitions belong in `environments/`, auxiliary installations in ignored `.venvs/`, and the root CUDA environment in `.venv`. The root uv project targets Linux cu128 training with PyTorch 2.7.1+cu128 and macOS ARM64 development; `environments/cu128/` retains the older independent environment.

## Build, Test, and Development

- `uv sync --locked` installs the root development environment.
- `uv run --no-sync python -m ego_detection check-data` validates the dataset.
- `uv run --no-sync python -m ego_detection preview --count 24` builds a small image preview.
- `uv run --no-sync python -m unittest discover -s tests -v` runs the unit suite.
- `NUM_GPUS=4 bash scripts/setup_cuda_root.sh` provisions the root Linux CUDA 12.8 environment; run it only on the compatible Linux training host.
- `uv run --locked --no-sync python -m ego_detection run-baseline --config configs/baseline/faster_rcnn_r50_fpn_giou_20e.py --gpus 4` runs the end-to-end baseline. Select physical GPUs with `CUDA_VISIBLE_DEVICES` (for example, `CUDA_VISIBLE_DEVICES=2`); `--gpus` is the requested GPU count.

## Coding Style

Follow four-space indentation, `snake_case` for modules, functions, and variables, and descriptive `test_...` methods. Keep CLI behavior in `__main__.py` and orchestration in `experiment.py`; place format validation near its owning module. No formatter or linter is configured; match neighboring code and keep functions focused.

## Testing Guidelines

Use the standard-library `unittest` framework. Add or update tests in `tests/test_stage1.py` for dataset validation, prediction conversion, run records, and submission behavior. Run the full command above after code changes. The macOS `device-smoke` command checks a small diagnostic network only; full detector training and inference require Linux CUDA and the model-specific MMCV operations.

## Commits and Pull Requests

Recent commit subjects are concise imperative statements (for example, “Support MMEngine checkpoints with PyTorch 2.7”). Keep each commit focused and describe the user-visible or reproducibility change. Pull requests should explain the motivation, summarize affected pipeline stages, list validation commands and results, and link the related issue or coursework requirement when applicable. Include sample output or screenshots for changes to generated reports or previews; never commit datasets, checkpoints, or run outputs.

## Configuration and Data Safety

Keep basic model definitions in `configs/baseline/` and experiment variants in `configs/experiments/`; preserve reproducibility metadata. The runner creates a cleaned derived training annotation inside each run; do not edit source annotations to work around validation findings. Only use `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` with trusted checkpoints, as the baseline runner does for its MMEngine checkpoint format.

Sync artifacts manually with `scripts/sync_outputs.py`; `.pt*` files are excluded by default. Use `--lightweight --include-external` for configurations, logs, metrics and predictions, including external RF-DETR stores. Preserve local-only runs and conflict backups. Keep archived source bytes and saved run configurations unchanged; optimize the maintained modules instead.
