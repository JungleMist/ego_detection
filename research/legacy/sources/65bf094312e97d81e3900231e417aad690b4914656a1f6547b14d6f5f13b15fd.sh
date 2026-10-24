#!/usr/bin/env bash
set -euo pipefail
WORK="$(cd "$(dirname "$0")" && pwd)"
PY="$WORK/.venv/bin/python"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export PYTHONUNBUFFERED=1
trap 'CODE=$?; "$PY" - "$WORK" "$CODE" <<'"'"'PY'"'"'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1])
if int(sys.argv[2])!=0:
    (root/"status.json").write_text(json.dumps({"status":"failed","exit_code":int(sys.argv[2]),"at":time.time(),"log":str(root/"pipeline.log")},indent=2))
PY
exit "$CODE"' EXIT
"$PY" - "$WORK" <<'PY'
import json,subprocess,sys,time
from pathlib import Path
root=Path(sys.argv[1])
plan=json.loads((root/"plan.json").read_text())
while True:
    completed=sum((root/"artifacts/fresh"/v["id"]/"val/inference_summary.json").exists() for v in plan["views"])
    (root/"status.json").write_text(json.dumps({"status":"running","phase":"validation_inference","completed_views":completed,"total_views":len(plan["views"])},indent=2))
    if completed==len(plan["views"]):break
    if subprocess.run(["tmux","has-session","-t","rfdetr-inference-val-v3"],capture_output=True).returncode!=0:
        raise RuntimeError("Validation inference ended before all views completed; inspect worker logs.")
    time.sleep(20)
PY
"$PY" -c 'from common import *; write(ROOT/"status.json",{"status":"running","phase":"search"})'
"$PY" -u "$WORK/search.py" search
"$PY" -c 'from common import *; write(ROOT/"status.json",{"status":"running","phase":"confirmation"})'
"$PY" -u "$WORK/search.py" confirm
VIEWS=$("$PY" "$WORK/search.py" test_views)
"$PY" -c 'from common import *; write(ROOT/"status.json",{"status":"running","phase":"selected_test_inference"})'
"$PY" -u "$WORK/run_inference.py" --split test --views "$VIEWS"
"$PY" -c 'from common import *; write(ROOT/"status.json",{"status":"running","phase":"export_and_audit"})'
"$PY" -u "$WORK/search.py" export
"$PY" -u "$WORK/report.py"
