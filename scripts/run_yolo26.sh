#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
args=(run-yolo26)
if [ -n "${EGO_PYTHON:-}" ]; then
    PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}" \
      "$EGO_PYTHON" -m ego_detection "${args[@]}" "$@"
else
    uv run --locked --no-sync python -m ego_detection "${args[@]}" "$@"
fi
