#!/usr/bin/env bash
set -u
DEPLOY=/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/queues/20261023_215659_seed42_adam_8gpu_b8_lr_beta1/02_lr0.005_beta1_0.98
SEED="$1"
shift
if [ "${1:-}" != "--accept-platform-model-license" ]; then
    echo "License acceptance flag missing." >&2
    exit 2
fi
RUN_DIR="$DEPLOY/run"
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export ROBOFLOW_HOME="/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/weights"
cd "$DEPLOY"
MASTER_PORT=$("/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/.venv/bin/python" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1]); s.close()")
"/home/sujunhang/ego_detection/outputs/rfdetr2xl_20261023_deploy/.venv/bin/python" -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port="$MASTER_PORT" --nnodes=1 --nproc_per_node=8 "$DEPLOY/train.py" --seed "$SEED" --accept-platform-model-license > "$RUN_DIR/train.log" 2>&1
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
