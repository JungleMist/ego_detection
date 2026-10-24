import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'

def sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    state = {'status': 'waiting_for_fresh_validation'}
    save = lambda: (OUT/'search_status.json').write_text(json.dumps(state, indent=2)+'\n')
    save()
    try:
        new = json.loads((OUT/'new_sources.json').read_text())
        while True:
            inference = json.loads((OUT/'inference_status.json').read_text())
            if inference['status']=='failed':
                raise RuntimeError(inference.get('error'))
            ready = all((OUT/'fresh'/name/'val/manifest.json').exists() and json.loads((OUT/'fresh'/name/'val/manifest.json').read_text())['status']=='completed' for name in new)
            if ready:
                break
            time.sleep(15)
        sources = json.loads((OUT/'sources.json').read_text())
        comparisons = {}
        for name in new:
            historical = Path(sources[name]['predictions']['val'])
            fresh = OUT/'fresh'/name/'val/predictions/val.bbox.json'
            summary = json.loads((fresh.parent.parent/'evaluation/val_inference_summary.json').read_text())
            assert sha(fresh)==summary['prediction_sha256']
            assert sha(ROOT/'resource/data/val.json')==summary['metadata_sha256']
            comparisons[name] = {'historical_sha256':sha(historical),'fresh_sha256':sha(fresh),'value_identical':json.loads(historical.read_text())==json.loads(fresh.read_text())}
            sources[name]['predictions']['val']=str(fresh)
            sources[name]['prediction_sha256']['val']=sha(fresh)
        (OUT/'search_sources.json').write_text(json.dumps(sources, indent=2)+'\n')
        (OUT/'validation_input_comparison.json').write_text(json.dumps(comparisons, indent=2)+'\n')
        # Reuse only candidates whose every input hash is unchanged.
        historical_results = OUT/'historical_preliminary/search'
        reused = 0
        for path in historical_results.glob('*/result.json'):
            result = json.loads(path.read_text())
            if any(name in comparisons and comparisons[name]['historical_sha256']!=comparisons[name]['fresh_sha256'] for name in result['spec']['sources']):
                continue
            target = OUT/'search'/path.parent.name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(path.parent,target)
                reused += 1
        state.update(status='running',reused_input_identical_candidates=reused)
        save()
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
        for script,log in [('rank_remote.py','ranking_fresh.log'),('search_remote.py','search.log')]:
            with (OUT/log).open('w') as stream:
                result=subprocess.run([sys.executable,str(OUT/script)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{script} failed')
        state['status']='completed'
    except BaseException as error:
        state.update(status='failed',error=repr(error))
        raise
    finally:
        save()

if __name__=='__main__':
    main()
