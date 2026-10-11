#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

for config in \
    configs/baselines/yolo26x_80e_960p_p2.yaml \
    configs/baselines/yolo26x_80e_960p_p2_close_mosaic_0.yaml \
    configs/baselines/yolo26x_80e_960p_p2_close_mosaic_10.yaml; do
    echo "Running $config with 4 GPUs"
    bash scripts/run_yolo26.sh --config "$config" --gpus 4
done
