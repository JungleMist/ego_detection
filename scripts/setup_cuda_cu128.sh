#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "$(uname -s)" != Linux ]; then
    echo "CUDA 12.8 environment setup requires Linux." >&2
    exit 2
fi
if [ "$(uname -m)" != x86_64 ]; then
    echo "The cu128 uv.lock targets Linux x86_64; found $(uname -m)." >&2
    exit 2
fi
if ! command -v nvcc >/dev/null 2>&1; then
    echo "CUDA Toolkit 12.8 with nvcc is required to compile MMCV 2.1.0." >&2
    exit 2
fi
if [[ "$(nvcc --version)" != *"release 12.8"* ]]; then
    echo "nvcc must report CUDA Toolkit 12.8 for this cu128 PyTorch environment." >&2
    exit 2
fi

nvcc_path="$(readlink -f "$(command -v nvcc)")"
cuda_home_default="$(dirname "$(dirname "$nvcc_path")")"
export CUDA_HOME="${CUDA_HOME:-$cuda_home_default}"
export MMCV_WITH_OPS=1
export MAX_JOBS="${MAX_JOBS:-2}"

uv sync --project environments/cu128 --locked
python_bin="$(pwd)/environments/cu128/.venv/bin/python"
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -c \
  'import torch; assert torch.version.cuda == "12.8", torch.version.cuda; print(torch.__version__, torch.version.cuda)'
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -m ego_detection check-training-env \
  --config configs/baselines/faster_rcnn_r50_fpn_giou_20e.py --gpus 1
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -m ego_detection check-training-env \
  --config configs/baselines/deformable_detr_r50.py --gpus 1
