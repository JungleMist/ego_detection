#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 CONFIG RUN_DIR [NUM_GPUS]" >&2
    exit 2
fi
if [ -n "${EGO_PYTHON:-}" ]; then
    PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" \
      "$EGO_PYTHON" -m ego_detection run-baseline --config "$1" --run-dir "$2" --gpus "${3:-1}"
else
    uv run --no-sync python -m ego_detection run-baseline --config "$1" --run-dir "$2" --gpus "${3:-1}"
fi
