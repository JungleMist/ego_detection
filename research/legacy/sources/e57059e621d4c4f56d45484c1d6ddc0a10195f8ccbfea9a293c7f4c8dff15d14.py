"""Re-infer the selected historical Faster R-CNN in isolated outputs."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules
from ego_detection.predictions import validate_prediction_items
root=Path('/home/sujunhang/ego_detection');out=root/'outputs/analysis/20261022_top3_wbf';run=root/'outputs/20260927/faster_rcnn_r50_fpn_giou_20e/202609270808'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
a=argparse.ArgumentParser();a.add_argument('--split',choices=['val','test'],required=True);a=a.parse_args();split=a.split
r=out/'fresh/R3'/split;r.mkdir(parents=True,exist_ok=False)
checkpoint=(run/'checkpoints/final.pth').resolve(strict=True)
original=root/f'resource/data/{split}.json';processed=root/f'outputs/processed_images/{split}.json'
fp=json.loads((run/'dataset_fingerprint.json').read_text());assert fp[split+'.json']==sha(processed)
source_files={str(run/n):sha(run/n) for n in ['config.py','parameters.json','manifest.json','dataset_fingerprint.json']}
record={'status':'running','source_run':str(run),'split':split,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'metadata_sha256':sha(original),'input_metadata_sha256':sha(processed),'source_files':source_files,'started_at':time.time(),'memory_fraction':.12}
write(r/'manifest.json',record)
try:
 torch.cuda.set_per_process_memory_fraction(.12,0);register_all_modules()
 cfg=Config.fromfile(str(run/'config.py'))
 cfg.test_dataloader=copy.deepcopy(cfg[f'{split}_dataloader'])
 cfg.test_dataloader.dataset.data_root=str(processed.parent)+'/'
 cfg.test_dataloader.dataset.ann_file=processed.name
 cfg.test_dataloader.num_workers=2;cfg.test_dataloader.persistent_workers=False
 cfg.test_evaluator=dict(type='CocoMetric',metric='bbox',format_only=True,ann_file=str(processed),outfile_prefix=str(r/'raw'/split))
 cfg.work_dir=str(r/'work');cfg.load_from=str(checkpoint);cfg.launcher='none';cfg.resume=False
 cfg.model.backbone.init_cfg=None
 cfg.dump(str(r/'effective_config.py'))
 runner=Runner.from_cfg(cfg);runner.test()
 raw=r/f'raw/{split}.bbox.json';pred=json.loads(raw.read_text())
 om={i['id']:i for i in json.loads(original.read_text())['images']};sm={i['id']:i for i in json.loads(processed.read_text())['images']};assert om.keys()==sm.keys()
 for p in pred:
  i=p['image_id'];ratios=[om[i]['width']/sm[i]['width'],om[i]['height']/sm[i]['height']]*2
  p['bbox']=[v*f for v,f in zip(p['bbox'],ratios)]
 validation=validate_prediction_items(original,pred);assert validation['ok'],validation['errors'][:3]
 dest=r/f'predictions/{split}.bbox.json';dest.parent.mkdir();dest.write_text(json.dumps(pred,separators=(',',':'))+'\n')
 predict={'framework':'mmdetection','source_config_sha256':source_files[str(run/'config.py')],'batch_size':cfg.test_dataloader.batch_size,'test_cfg':cfg.model.test_cfg.to_dict(),'input_image_preprocessing':json.loads((run/'parameters.json').read_text())['dataset_preprocessing'],'coordinate_conversion':'per-image processed-image xywh to original-image xywh using saved image dimensions'}
 summary={'checkpoint':str(checkpoint),'checkpoint_sha256':record['checkpoint_sha256'],'metadata_sha256':record['metadata_sha256'],'prediction_sha256':sha(dest),'input_metadata_sha256':record['input_metadata_sha256'],'raw_prediction_sha256':sha(raw),'predict':predict}
 assert sha(checkpoint)==record['checkpoint_sha256'] and sha(original)==record['metadata_sha256'] and sha(processed)==record['input_metadata_sha256']
 assert all(sha(Path(k))==v for k,v in source_files.items())
 write(r/f'evaluation/{split}_inference_summary.json',summary);write(r/f'evaluation/{split}_prediction_validation.json',validation)
 record.update(status='completed',finished_at=time.time(),summary=summary,peak_allocated_bytes=torch.cuda.max_memory_allocated())
except BaseException as e:record.update(status='failed',error=repr(e));raise
finally:write(r/'manifest.json',record)
