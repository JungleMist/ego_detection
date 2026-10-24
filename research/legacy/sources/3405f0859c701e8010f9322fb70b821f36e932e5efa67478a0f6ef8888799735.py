import json,os,subprocess,sys
from pathlib import Path
from ego_detection.experiment import evaluate_prediction_file
base=Path(__file__).resolve().parent
root=Path.cwd()
jobs=[]
for v in json.loads((base/'variants.json').read_text()):
 out=Path(v['out']); env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=v['gpu']; env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'; env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
 log=(out/'inference.log').open('w')
 cmd=[sys.executable,str(root/'resource/mm/tools/test.py'),str(out/'config.py'),str(base.parent.parent/'checkpoints/final.pth'),'--work-dir',str(out)]
 proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 jobs.append((v,proc,log))
for v,proc,log in jobs:
 code=proc.wait(); log.close(); out=Path(v['out'])
 result={'variant':v['name'],'returncode':code}
 if code==0:
  result['metrics']=evaluate_prediction_file(root/'resource/data/val.json',out/'val.bbox.json',out)
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result),flush=True)
