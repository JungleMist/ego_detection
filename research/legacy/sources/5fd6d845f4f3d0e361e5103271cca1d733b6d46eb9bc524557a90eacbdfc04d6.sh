#!/usr/bin/env bash
set -euo pipefail
DEPLOY=/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy
if [ "${1:-}" != "--accept-platform-model-license" ]; then
    echo "Not started: requires a valid Roboflow account and explicit acceptance of PML-1.0." >&2
    echo "Usage after authorization: bash $DEPLOY/launch_8gpu.sh --accept-platform-model-license [42|123]" >&2
    exit 2
fi
SEED="${2:-42}"
case "$SEED" in 42|123) ;; *) echo "Seed must be 42 or 123" >&2; exit 2 ;; esac
SESSION="rfdetr2xl-seed$SEED-8gpu"
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session already exists: $SESSION" >&2; exit 2
fi
if [ -e "$DEPLOY/runs/seed$SEED" ]; then
    echo "Run already exists; preserving it: $DEPLOY/runs/seed$SEED" >&2; exit 2
fi
"$DEPLOY/.venv/bin/python" - "$DEPLOY" <<'PY'
import json,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1])
assert json.loads((root/'preflight.json').read_text())['status']=='passed'
assert json.loads((root/'comm_check.json').read_text())['world_size']==8
rows=subprocess.check_output([
    'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'
],text=True).strip().splitlines()
assert len(rows)==8
assert all(int(row.split(',')[1].strip())<512 for row in rows), 'GPUs are currently in use; no existing job is stopped.'
PY
"$DEPLOY/.venv/bin/python" "$DEPLOY/prepare_weights.py" --accept-platform-model-license
tmux new-session -d -s "$SESSION" "exec bash '$DEPLOY/run_worker.sh' '$SEED' --accept-platform-model-license"
echo "Started $SESSION; log: $DEPLOY/runs/seed$SEED/train.log"
