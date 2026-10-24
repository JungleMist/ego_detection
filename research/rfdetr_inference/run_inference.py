import argparse
import concurrent.futures
import fcntl
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from common import PLAN, ROOT, audit_view, view_dir
def run(split,view_ids=None):
    views=[v for v in PLAN['views'] if view_ids is None or v['id'] in view_ids]
    known = {v['id'] for v in PLAN['views']}
    if view_ids is not None and (not view_ids or set(view_ids) - known):
        raise ValueError('unknown or empty view selection')
    pending=[]
    for v in views:
        if (view_dir(v['id'],split)/'inference_summary.json').exists(): audit_view(v['id'],split)
        else: pending.append(v)
    if not pending: return
    devices=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    assert len(devices)==8 and all(int(row.split(',')[1])<512 for row in devices),devices
    q=queue.Queue()
    for view in pending:q.put(view)
    def worker(gpu):
        while True:
            try: view=q.get_nowait()
            except queue.Empty:return
            logs=ROOT/'logs'/split; logs.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONUNBUFFERED='1')
            with (logs/(view['id']+'.log')).open('w') as log:
                result=subprocess.run([sys.executable,str(Path(__file__).with_name('infer_worker.py')),'--view',view['id'],'--split',split],env=env,stdout=log,stderr=subprocess.STDOUT)
            assert result.returncode==0,(view['id'],result.returncode,str(logs/(view['id']+'.log')))
            audit_view(view['id'],split)
            print('VIEW_COMPLETED',split,view['id'],'gpu',gpu,flush=True)
    with (Path(PLAN['deployment'])/'gpu8_training_queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(worker,gpu) for gpu in range(8)]
            for f in concurrent.futures.as_completed(futures):f.result()
    print('ALL_VIEWS_COMPLETED',split,len(views),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['val','test'],required=True);p.add_argument('--views')
    args=p.parse_args()
    run(args.split,args.views.split(',') if args.views else None)
