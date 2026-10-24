import json
import os
import signal
import subprocess
import time
from pathlib import Path

OUT = Path('/home/sujunhang/ego_detection/outputs/analysis/20261023_expanded_wbf')
pid = 2235460
command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
assert 'outputs/analysis/20261023_expanded_wbf/search_remote.py' in command
rows = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True).splitlines()
children = [int(row.split()[0]) for row in rows if int(row.split()[1]) == pid]
assert not (OUT / 'frozen.json').exists(), 'Cannot supersede after confirmation started'
for child in children:
    os.kill(child, signal.SIGTERM)
os.kill(pid, signal.SIGTERM)
time.sleep(1)
archive = OUT / 'historical_preliminary'
archive.mkdir(exist_ok=False)
for name in ['search', 'search.log', 'coarse_plan.json', 'coarse_results.json', 'refinement_seeds.json', 'refined_plan.json', 'refined_results.json', 'search_remote.py', 'single_results.json']:
    path = OUT / name
    if path.exists():
        if path.is_dir():
            path.rename(archive / name)
        else:
            (archive / name).write_bytes(path.read_bytes())
            if name in ['search.log', 'coarse_results.json', 'refined_results.json']:
                path.unlink()
record = {'status': 'superseded_before_freeze', 'reason': 'restored checkpoint fresh predictions differ measurably from historical predictions; restart search on fresh validation inputs',
          'stopped_own_cpu_processes': [pid] + children, 'training_processes_touched': False}
(archive / 'status.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
