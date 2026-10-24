import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
STATE = json.loads((OUT / 'inference_status.json').read_text()) if (OUT / 'inference_status.json').exists() else {'status': 'running', 'jobs': [], 'started_at': time.time()}

def save():
    (OUT / 'inference_status.json').write_text(json.dumps(STATE, indent=2) + '\n')

def run(name, split):
    manifest = OUT / 'fresh' / name / split / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['status'] == 'completed':
        return
    job = {'source': name, 'split': split, 'status': 'running'}
    STATE['jobs'].append(job)
    save()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', PYTHONPATH=str(OUT / 'code/src'), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    command = [sys.executable, str(OUT / 'infer_source.py'), '--source', name, '--split', split]
    with (OUT / f'infer_{name}_{split}.log').open('w') as stream:
        process = subprocess.run(command, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    job.update(status='completed' if process.returncode == 0 else 'failed', returncode=process.returncode)
    save()
    if process.returncode:
        raise RuntimeError(f'{name}/{split} failed; see its log')

def main():
    save()
    try:
        new = json.loads((OUT / 'new_sources.json').read_text())
        # Restore the exact previous best first, then validate all new sizes/seeds.
        order = ['T2', 'R1'] + [name for name in new if name[0] in 'MS']
        for name in order:
            run(name, 'val')
        STATE['status'] = 'running_common_test_inference'
        save()
        for name in ['T2', 'R1']:
            run(name, 'test')
        STATE['status'] = 'waiting_for_frozen_recipe'
        save()
        while not (OUT / 'frozen.json').exists():
            time.sleep(20)
        frozen = json.loads((OUT / 'frozen.json').read_text())
        names = set(frozen['selected']['spec']['sources']) | {'T2', 'R1'}
        previous = ROOT / 'outputs/analysis/20261022_top3_wbf/fresh'
        STATE['status'] = 'running_test_inference'
        save()
        for name in sorted(names):
            if (previous / name / 'val/manifest.json').exists() and (previous / name / 'test/manifest.json').exists():
                continue
            run(name, 'val')
            run(name, 'test')
        STATE.update(status='completed', finished_at=time.time())
    except BaseException as error:
        STATE.update(status='failed', error=repr(error))
        raise
    finally:
        save()

if __name__ == '__main__':
    main()
