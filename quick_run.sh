#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash quick_run.sh --config-dir DIR --gpus N [--dry-run]" >&2
}

config_dir=""
gpus=""
dry_run=false
while (($#)); do
    case "$1" in
        --config-dir)
            (($# >= 2)) || { usage; exit 2; }
            config_dir="$2"
            shift 2
            ;;
        --gpus)
            (($# >= 2)) || { usage; exit 2; }
            gpus="$2"
            shift 2
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

if [[ -z "$config_dir" || ! -d "$config_dir" || ! "$gpus" =~ ^[1-9][0-9]*$ ]]; then
    usage
    exit 2
fi

config_dir="$(cd "$config_dir" && pwd -P)"
cd "$(dirname "$0")"

count=0
while IFS= read -r -d '' config; do
    ((count += 1))
    if "$dry_run"; then
        printf 'bash scripts/run_yolo26.sh --config %q --gpus %q\n' "$config" "$gpus"
    else
        printf 'Running %s with %s GPU(s)\n' "$config" "$gpus"
        bash scripts/run_yolo26.sh --config "$config" --gpus "$gpus"
    fi
done < <(find "$config_dir" -type f \( -name '*.yaml' -o -name '*.yml' \) -print0 | LC_ALL=C sort -z)

if ((count == 0)); then
    echo "No YAML configs found in $config_dir" >&2
    exit 1
fi
