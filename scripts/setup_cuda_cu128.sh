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
# The caller may have activated the root Python 3.13 environment. Both uv
# commands below explicitly target the independent Python 3.10 CUDA project.
unset VIRTUAL_ENV
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
venv_path="$(pwd)/environments/cu128/.venv"
if [ ! -f "$venv_path/pyvenv.cfg" ]; then
    uv venv --project environments/cu128 --python 3.10 "$venv_path"
fi
"$venv_path/bin/python" scripts/install_cuda_toolkit_cu128.py "$venv_path"
export CUDA_HOME="$venv_path/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "$("$CUDA_HOME/bin/nvcc" --version)" != *"release 12.8"* ]]; then
    echo "The uv-local nvcc must report CUDA Toolkit 12.8." >&2
    exit 2
fi
export MMCV_WITH_OPS=1
export MAX_JOBS="${MAX_JOBS:-2}"

# PyTorch's CUDA headers include cuSPARSE, cuBLAS, and cuSOLVER headers. The
# matching NVIDIA wheels contain them outside CUDA_HOME/include, so install
# those wheels before MMCV and expose their include directories to both nvcc
# and the host C++ compiler.
get_nvidia_include_dirs() {
    "$venv_path/bin/python" - <<'PY'
from pathlib import Path
import sysconfig

root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
headers = {
    "cusparse": "cusparse.h",
    "cublas": "cublas_v2.h",
    "cusolver": "cusolverDn.h",
}
paths = [root / package / "include" for package in headers]
missing = [str(path / header) for (package, header), path in zip(headers.items(), paths)
           if not (path / header).is_file()]
if missing:
    raise SystemExit("Missing NVIDIA wheel headers: " + ", ".join(missing))
print(":".join(map(str, paths)))
PY
}

if ! cuda_include_path="$(get_nvidia_include_dirs 2>/dev/null)"; then
    uv sync --project environments/cu128 --locked --no-install-package mmcv
    cuda_include_path="$(get_nvidia_include_dirs)"
fi
export CPATH="$cuda_include_path${CPATH:+:$CPATH}"
IFS=: read -r -a cuda_include_dirs <<< "$cuda_include_path"
for include_dir in "${cuda_include_dirs[@]}"; do
    export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:+$NVCC_PREPEND_FLAGS }-I$include_dir"
done

uv sync --project environments/cu128 --locked
python_bin="$venv_path/bin/python"
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -c \
  'import torch; assert torch.version.cuda == "12.8", torch.version.cuda; print(torch.__version__, torch.version.cuda)'
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -m ego_detection check-training-env \
  --config configs/baselines/faster_rcnn_r50_fpn_giou_20e.py --gpus 1
PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -m ego_detection check-training-env \
  --config configs/baselines/deformable_detr_r50.py --gpus 1
