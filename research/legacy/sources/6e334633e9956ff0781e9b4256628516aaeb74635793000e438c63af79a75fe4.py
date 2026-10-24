import json,os,subprocess,sys,time
from pathlib import Path
root=Path('/home/sujunhang/ego_detection');o=root/'outputs/analysis/20261022_top3_wbf'
state={'status':'waiting_for_yolo'};save=lambda:(o/'rcnn_status.json').write_text(json.dumps(state,indent=2)+'\n');save()
try:
 while True:
  s=json.loads((o/'fresh_status.json').read_text())
  if s['status']=='failed':raise RuntimeError('YOLO inference failed')
  if s['status']=='completed':break
  time.sleep(30)
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(o/'code/src'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 state['status']='running';save()
 for split in ['val','test']:
  state['split']=split;save()
  with (o/f'fresh_R3_{split}.log').open('w') as f:p=subprocess.run([sys.executable,str(o/'infer_fresh_rcnn.py'),'--split',split],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
  if p.returncode:raise RuntimeError(f'R3/{split} failed')
 state['status']='completed'
except BaseException as e:state.update(status='failed',error=repr(e));raise
finally:save()
