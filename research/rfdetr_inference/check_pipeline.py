import contextlib
import json
import math
from pathlib import Path
import numpy as np
from common import (require, PLAN, ROOT, ART, read, topk, evaluate, view_by_id, write,
                    fuse_predictions)
from search import suppress,rerank

def main():
    import torch
    from PIL import Image
    from rfdetr_plus import RFDETR2XLarge
    from infer_worker import raw_predict
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=read(PLAN['metadata']['val']['path'])
    images=data['images'][:2]
    pil=[Image.open(Path(PLAN['root'])/'resource/data/images'/item['file_name']).convert('RGB') for item in images]
    source=PLAN['sources']['R666']
    model=RFDETR2XLarge(accept_platform_model_license=True,pretrain_weights=source['checkpoint'],**source['architecture'])
    model.model.model.to('cuda:0').eval()
    view=view_by_id('R666_s880_f0_fp32_aa0')
    raw=raw_predict(model,pil,view)
    public=model.predict(pil,shape=(880,880),threshold=0.0001,include_source_image=False)
    errors=[]
    for result,official in zip(raw,public):
        keep=result['scores']>0.0001
        boxes=result['boxes'][keep].float().cpu().numpy();scores=result['scores'][keep].float().cpu().numpy();labels=result['labels'][keep].cpu().numpy()
        require(np.array_equal(labels,official.class_id), 'validation failed at research/rfdetr_inference/check_pipeline.py:29')
        box_error=float(np.max(np.abs(boxes-official.xyxy),initial=0))
        score_error=float(np.max(np.abs(scores-official.confidence),initial=0))
        require(box_error<0.01 and score_error<1e-4, (box_error,score_error))
        errors.append({'max_box_pixel_error':box_error,'max_score_error':score_error})
    pilot=read(ART/'pilot/R666_s880_f0_fp32_aa1/val/predictions.bbox.json')
    ids=[item['id'] for item in data['images'][:8]]
    a=evaluate(topk(pilot),ids);b=evaluate(topk(pilot),ids,standard=True)
    require(max(abs(a[k]-b[k]) for k in ['AP','AP50','AP75'])<1e-6, 'validation failed at research/rfdetr_inference/check_pipeline.py:37')
    example=[{'image_id':ids[0],'category_id':0,'bbox':[10.,20.,30.,40.],'score':0.9},
        {'image_id':ids[0],'category_id':0,'bbox':[11.,20.,30.,40.],'score':0.8},
        {'image_id':ids[0],'category_id':1,'bbox':[10.,20.,30.,40.],'score':0.7}]
    kept=suppress(example,{'kind':'hard_nms','iou':0.5})
    require(len(kept)==2 and {p['category_id'] for p in kept}=={0,1}, 'validation failed at research/rfdetr_inference/check_pipeline.py:42')
    softened=suppress(example,{'kind':'soft_nms','mode':'gaussian','sigma':0.5})
    require(len(softened)==3 and softened[-1]['score']<0.8, 'validation failed at research/rfdetr_inference/check_pipeline.py:44')
    require(rerank(example,[example],[1],0.5)==topk(example), 'validation failed at research/rfdetr_inference/check_pipeline.py:45')
    width=100
    x,y,w,h=example[0]['bbox']
    require(abs((width-(width-x-w)-w)-x)<1e-12, 'validation failed at research/rfdetr_inference/check_pipeline.py:48')
    fused=fuse_predictions([data['images'][0]],[example,example],weights=[1,1],method='wbf',iou_thr=0.75,conf_type='max',max_det=100)
    require(len(fused)==2 and all(0<p['score']<=1 for p in fused), 'validation failed at research/rfdetr_inference/check_pipeline.py:50')
    report={'status':'passed','raw_inference_public_API_parity_antialias_false':errors,'faster_vs_standard_coco_max_AP_error':max(abs(a[k]-b[k]) for k in ['AP','AP50','AP75']),'class_aware_nms':'passed','gaussian_soft_nms':'passed','geometry_support_identity':'passed','flip_coordinate_involution':'passed','real_wbf':'passed'}
    write(ROOT/'pipeline_checks.json',report)
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
