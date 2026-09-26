#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 CONFIG [NUM_GPUS] [RUN_DIR]" >&2
    exit 2
fi
config="$1"
gpus=1
run_dir=""
if [ "$#" -ge 2 ]; then
    if [[ "$2" =~ ^[0-9]+$ ]]; then
        gpus="$2"
        if [ "$#" -eq 3 ]; then run_dir="$3"; fi
    else
        run_dir="$2"
        if [ "$#" -eq 3 ]; then gpus="$3"; fi
    fi
fi
args=(run-baseline --config "$config" --gpus "$gpus")
if [ -n "$run_dir" ]; then args+=(--run-dir "$run_dir"); fi
if [ -n "${EGO_PYTHON:-}" ]; then
    PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" \
      "$EGO_PYTHON" -m ego_detection "${args[@]}"
elif [ -x "environments/cu128/.venv/bin/python" ]; then
    uv run --project environments/cu128 --locked --no-sync python -m ego_detection "${args[@]}"
else
    uv run --no-sync python -m ego_detection "${args[@]}"
fi
