import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

ROOT=Path(__file__).resolve().parent
PLAN=json.loads((ROOT/'plan.json').read_text())
ART=ROOT/'artifacts'
sys.path.insert(0,str(ROOT/'code'))
from ego_detection.ensemble import fuse_predictions
from ego_detection.predictions import validate_prediction_items
from ego_detection.submission import export_submission,validate_submission

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def write(path,value,compact=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':') if compact else None,indent=None if compact else 2)+'\n')
    tmp.replace(path)
def topk(pred,k=100):
    grouped=defaultdict(list)
    for p in pred: grouped[p['image_id']].append(p)
    return [p for image in sorted(grouped) for p in sorted(grouped[image],key=lambda x:-x['score'])[:k]]
def view_by_id(view_id):
    return next(v for v in PLAN['views'] if v['id']==view_id)
def view_dir(view_id,split): return ART/'fresh'/view_id/split
def audit_view(view_id,split):
    directory=view_dir(view_id,split)
    s=read(directory/'inference_summary.json')
    view=view_by_id(view_id); source=PLAN['sources'][view['source']]
    assert s['status']=='completed'
    assert s['actual_torch_matmul_allow_tf32'] is False
    assert s['actual_torch_cudnn_allow_tf32'] is False
    assert s['checkpoint_sha256']==source['checkpoint_sha256']==sha(source['checkpoint'])
    assert s['source_metadata_sha256']==source['source_metadata_sha256']==sha(source['metadata'])
    assert s['metadata_sha256']==PLAN['metadata'][split]['sha256']==sha(PLAN['metadata'][split]['path'])
    assert s['prediction_sha256']==sha(directory/'predictions.bbox.json')
    assert s['predict']=={k:v for k,v in view.items() if k not in ['id','source']}
    return s
def evaluate(pred,ids,output=None,standard=False):
    import numpy as np
    metadata=PLAN['metadata']['val']['path']
    with contextlib.redirect_stdout(io.StringIO()):
        if standard:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        else:
            from faster_coco_eval import COCO,COCOeval_faster as COCOeval
        gt=COCO(metadata)
        chosen=set(ids)
        pred=[dict(p) for p in pred if p['image_id'] in chosen]
        if pred:
            dt=gt.loadRes(pred)
        else:
            dt=COCO()
            dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]}
            dt.createIndex()
        ev=COCOeval(gt,dt,'bbox')
        ev.params.imgIds=sorted(ids)
        ev.params.maxDets=[1,10,100]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        metrics=dict(zip(['AP','AP50','AP75','AP_small','AP_medium','AP_large','AR1','AR10','AR100','AR_small','AR_medium','AR_large'],map(float,ev.stats)))
        metrics['per_class']={}
        for idx,cat in enumerate(ev.params.catIds):
            vals=ev.eval['precision'][:,:,idx,0,-1]
            vals=vals[vals>-1]
            metrics['per_class'][gt.cats[cat]['name']]=float(vals.mean()) if vals.size else None
    if output: write(output,metrics)
    return metrics
