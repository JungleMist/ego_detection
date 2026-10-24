import argparse, hashlib, json, os, time, traceback
from pathlib import Path
import torch
from ego_detection.yolo26 import _predict_worker, check_yolo_environment

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

a=argparse.ArgumentParser()
a.add_argument('--run-dir',type=Path,required=True)
a.add_argument('--out-dir',type=Path,required=True)
a.add_argument('--split',choices=['val','test'],required=True)
a=a.parse_args()
r=a.run_dir.resolve(); o=a.out_dir.resolve()
o.mkdir(parents=True,exist_ok=False)
for n in ['logs','predictions','evaluation']: (o/n).mkdir()
for name,key in [('ultralytics_settings','YOLO_CONFIG_DIR'),('matplotlib_cache','MPLCONFIGDIR')]:
    (o/name).mkdir(); os.environ[key]=str(o/name)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
params=json.loads((r/'parameters.json').read_text())
fingerprints=json.loads((r/'dataset_fingerprint.json').read_text())
metadata=Path(params['data_root'])/(a.split+'.json')
assert sha(metadata)==fingerprints[a.split+'.json']
checkpoint=(r/'checkpoints/best.pt').resolve(strict=True)
files={str(r/n):sha(r/n) for n in ['manifest.json','parameters.json','dataset_fingerprint.json','image_map.json','category_mapping.json']}
record={'status':'running','source_run':str(r),'split':a.split,'predict':params['predict'],'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'metadata_sha256':sha(metadata),'source_files':files,'git_commit':'c65d6eb04fe3322d75e353a0ff3741873d8f2d07','cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'memory_fraction':0.12,'started_at':time.time()}
def save(): (o/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
save()
try:
    check_yolo_environment(1)
    torch.cuda.set_per_process_memory_fraction(0.12,0)
    _predict_worker(r,params,a.split,checkpoint,output_dir=o)
    assert all(sha(Path(k))==v for k,v in files.items())
    summary=json.loads((o/f'evaluation/{a.split}_inference_summary.json').read_text())
    assert summary['checkpoint_sha256']==record['checkpoint_sha256']
    assert summary['metadata_sha256']==record['metadata_sha256']
    assert summary['prediction_sha256']==sha(o/f'predictions/{a.split}.bbox.json')
    assert summary['predict']==params['predict']
    record.update(status='completed',finished_at=time.time(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),summary=summary)
except BaseException as e:
    record.update(status='failed',error=repr(e),finished_at=time.time())
    raise
finally: save()
