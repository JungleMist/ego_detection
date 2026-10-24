from pathlib import Path
import json, os, subprocess, sys, time
root=Path('/home/sujunhang/ego_detection')
out=root/'outputs/analysis/20261022_yolo26x_yolo26l_wbf_c65d6eb0_rerun'
sources=json.loads((out/'original_experiment_config.json').read_text())['sources']
env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(out/'code/src'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
state={'status':'running','jobs':[],'started_at':time.time()}
def save(): (out/'inference_status.json').write_text(json.dumps(state,indent=2)+'\n')
save()
try:
    for model,source in sources.items():
        for split in ['val','test']:
            job={'model':model,'split':split,'status':'running'}; state['jobs'].append(job); save()
            target=out/'inference'/model/split
            command=[sys.executable,str(out/'infer_fresh.py'),'--run-dir',str(root/source),'--out-dir',str(target),'--split',split]
            job['command']=command; save()
            with (out/f'infer_{model}_{split}.log').open('w') as f:
                p=subprocess.run(command,env=env,cwd=root,stdout=f,stderr=subprocess.STDOUT)
            job.update(status='completed' if p.returncode==0 else 'failed',returncode=p.returncode); save()
            if p.returncode: raise RuntimeError(f'inference failed: {model}/{split}; see its log')
    state.update(status='completed',finished_at=time.time())
except BaseException as e:
    state.update(status='failed',error=repr(e),finished_at=time.time())
    raise
finally: save()
