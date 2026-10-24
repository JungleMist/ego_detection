import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT=Path('/home/sujunhang/ego_detection')
OUT=ROOT/'outputs/analysis/20261023_expanded_wbf'
old_pid=2235052
while True:
    state=json.loads((OUT/'inference_status.json').read_text())
    if state['status']=='failed':
        raise RuntimeError(state.get('error'))
    if state['status']=='waiting_for_frozen_recipe':
        break
    if state['status'] not in ['running']:
        raise RuntimeError(f'unexpected state {state["status"]}')
    time.sleep(10)
assert not (OUT/'frozen.json').exists()
assert all(job['status']=='completed' for job in state['jobs'])
command=Path(f'/proc/{old_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
assert 'outputs/analysis/20261023_expanded_wbf/run_inference.py' in command
os.kill(old_pid,signal.SIGTERM)
state['idle_orchestrator_restart']={'reason':'run required T2/R1 tests while CPU strict search is active','old_pid':old_pid,'gpu_processes_touched':False}
(OUT/'inference_status.json').write_text(json.dumps(state,indent=2)+'\n')
with (OUT/'inference_runner_resumed.log').open('w') as stream:
    process=subprocess.Popen([str(ROOT/'.venv/bin/python'),str(OUT/'run_inference.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'resumed_pid':process.pid,'only_idle_orchestrator_restarted':True}),flush=True)
