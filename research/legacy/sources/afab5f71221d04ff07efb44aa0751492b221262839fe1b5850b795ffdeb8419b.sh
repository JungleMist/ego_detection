#!/usr/bin/env bash
set -u
DEPLOY=/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/jobs/20261023_194208_seeds666_888_4gpu_b8_80e_es5/seed666
SEED="$1"
shift
if [ "${1:-}" != "--accept-platform-model-license" ]; then
    echo "License acceptance flag missing." >&2
    exit 2
fi
RUN_DIR="$DEPLOY/run"
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export ROBOFLOW_HOME="/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/weights"
cd "$DEPLOY"
MASTER_PORT=42261
"/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/.venv/bin/python" -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port="$MASTER_PORT" --nnodes=1 --nproc_per_node=4 "$DEPLOY/train.py" --seed "$SEED" --accept-platform-model-license > "$RUN_DIR/train.log" 2>&1
TRAIN_EXIT=$?
"/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/.venv/bin/python" - "$RUN_DIR" "$TRAIN_EXIT" <<'PY'
import datetime,json,sys
from pathlib import Path
out=Path(sys.argv[1])
code=int(sys.argv[2])
(out/'process_exit.json').write_text(json.dumps({
    'exit_code':code,'process_status':'completed' if code==0 else 'failed',
    'ended_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()
},indent=2))
PY
exit "$TRAIN_EXIT"
