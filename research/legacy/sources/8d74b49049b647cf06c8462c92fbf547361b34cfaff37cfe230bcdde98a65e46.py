import json,os,subprocess,sys,time
from pathlib import Path
root=Path('/home/sujunhang/ego_detection');out=root/'outputs/analysis/20261022_top3_wbf'
sources=json.loads((out/'sources.json').read_text())
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(out/'code/src'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
state={'status':'running','started_at':time.time(),'jobs':[]}
def save():(out/'fresh_status.json').write_text(json.dumps(state,indent=2)+'\n')
save()
try:
 for name,row in sources.items():
  if name[0] not in 'XL':continue
  for split in ['val','test']:
   dest=out/'fresh'/name/split
   if (dest/'manifest.json').exists() and json.loads((dest/'manifest.json').read_text())['status']=='completed':continue
   job={'source':name,'run':row['run'],'split':split,'status':'running'};state['jobs'].append(job);save()
   cmd=[sys.executable,str(out/'infer_fresh.py'),'--run-dir',str(root/row['run']),'--out-dir',str(dest),'--split',split]
   job['command']=cmd;save()
   with (out/f'fresh_{name}_{split}.log').open('w') as f:r=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
   job.update(status='completed' if r.returncode==0 else 'failed',returncode=r.returncode);save()
   if r.returncode:raise RuntimeError(f'{name}/{split} failed')
 state.update(status='completed',finished_at=time.time())
except BaseException as e:state.update(status='failed',error=repr(e));raise
finally:save()
