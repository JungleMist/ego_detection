import argparse
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageOps
from common import (require, PLAN, ROOT, ART, audit_view, read, sha, view_by_id, view_dir,
                    write, validate_prediction_items)

def raw_predict(model,images,view):
    import torch
    from torchvision.transforms import functional as F
    from rfdetr.detr import _uint8_chw_to_float
    device=torch.device('cuda:0')
    arrays=[np.asarray(image,dtype=np.uint8).copy() for image in images]
    scale=torch.tensor(255.,device=device,dtype=torch.float32)
    tensors=[_uint8_chw_to_float(torch.from_numpy(a).permute(2,0,1).to(device),scale) for a in arrays]
    tensor=torch.stack([F.resize(t,[view['size'],view['size']],antialias=view['antialias']) for t in tensors])
    tensor=F.normalize(tensor,model.means,model.stds)
    if view['precision']=='fp32': amp=contextlib.nullcontext()
    else: amp=torch.autocast('cuda',dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[view['precision']])
    with torch.inference_mode(),amp:
        out=model.model.model(tensor)
    if isinstance(out,tuple): out={'pred_logits':out[1],'pred_boxes':out[0]}
    sizes=torch.tensor([[image.height,image.width] for image in images],device=device)
    result=model.model.postprocess(out,target_sizes=sizes,score_threshold=view['threshold'])
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--view',required=True); p.add_argument('--split',choices=['val','test'],required=True); p.add_argument('--limit',type=int,default=0); args=p.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    view=view_by_id(args.view); source=PLAN['sources'][view['source']]
    output=view_dir(args.view,args.split)
    if args.limit: output=ART/'pilot'/args.view/args.split
    done=output/'inference_summary.json'
    if done.exists():
        if not args.limit: audit_view(args.view,args.split)
        print('already_completed',args.view,args.split,flush=True); return
    output.mkdir(parents=True,exist_ok=True)
    require(sha(source['checkpoint'])==source['checkpoint_sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:46')
    require(sha(source['metadata'])==source['source_metadata_sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:47')
    metadata=PLAN['metadata'][args.split]
    require(sha(metadata['path'])==metadata['sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:49')
    data=read(metadata['path'])
    images=data['images'][:args.limit or None]
    expected=[c['name'] for c in sorted(data['categories'],key=lambda c:c['id'])]
    settings={k:v for k,v in view.items() if k not in ['id','source']}
    write(output/'status.json',{'status':'initializing','source':view['source'],'split':args.split,'predict':settings,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')})
    if source['framework']=='rfdetr':
        from rfdetr_plus import RFDETR2XLarge
        model=RFDETR2XLarge(accept_platform_model_license=True,pretrain_weights=source['checkpoint'],**source['architecture'])
        require(model.model_config.num_classes==10, 'validation failed at research/rfdetr_inference/infer_worker.py:58')
        require(list(model.class_names)==expected, (model.class_names,expected))
        model.model.model.to('cuda:0').eval()
    else:
        from ultralytics import YOLO
        model=YOLO(source['checkpoint'],task='detect')
        actual=list(model.names.values()) if isinstance(model.names,dict) else list(model.names)
        require(actual==expected, 'validation failed at research/rfdetr_inference/infer_worker.py:65')
    # rfdetr import sets matmul precision to high: enforce the declared flags AFTER model loading.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, 'validation failed at research/rfdetr_inference/infer_worker.py:69')
    predictions=[]; dropped_background=0; dropped_zero=0
    started=time.perf_counter()
    for start in range(0,len(images),view['batch']):
        chunk=images[start:start+view['batch']]
        paths=[str(Path(PLAN['root'])/'resource/data/images'/image['file_name']) for image in chunk]
        if source['framework']=='rfdetr':
            batch=[]
            for path,info in zip(paths,chunk):
                with Image.open(path) as image:
                    image=image.convert('RGB')
                    require(image.size==(info['width'],info['height']), 'validation failed at research/rfdetr_inference/infer_worker.py:80')
                    batch.append(ImageOps.mirror(image) if view['flip'] else image.copy())
            results=raw_predict(model,batch,view)
            array_results=[(r['boxes'].detach().float().cpu().numpy(),r['scores'].detach().float().cpu().numpy(),r['labels'].detach().cpu().numpy()) for r in results]
        else:
            inputs = paths
            if view['flip']:
                import cv2
                inputs = []
                for path, info in zip(paths, chunk):
                    array = cv2.imread(path)
                    require(array is not None and tuple(array.shape[:2]) == (info['height'], info['width']),
                            f'image dimensions differ from metadata: {path}')
                    inputs.append(cv2.flip(array, 1))
            results=model.predict(inputs,imgsz=view['size'],batch=view['batch'],conf=view['threshold'],max_det=view['max_det'],half=False,rect=False,augment=False,device=0,verbose=False,save=False)
            array_results=[(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy()) for r in results]
        require(len(array_results)==len(chunk), 'validation failed at research/rfdetr_inference/infer_worker.py:87')
        for info,(boxes,scores,labels) in zip(chunk,array_results):
            items=[]
            order=np.argsort(-scores,kind='stable')[:view['max_det']]
            for index in order:
                score=float(scores[index]); label=int(labels[index])
                require(np.isfinite(score) and 0<=score<=1, 'validation failed at research/rfdetr_inference/infer_worker.py:93')
                if label not in range(10): dropped_background+=1; continue
                if score<=view['threshold']: continue
                x1,y1,x2,y2=map(float,boxes[index])
                if view['flip']: x1,x2=info['width']-x2,info['width']-x1
                x1,x2=np.clip([x1,x2],0,info['width']); y1,y2=np.clip([y1,y2],0,info['height'])
                if x2<=x1 or y2<=y1: dropped_zero+=1; continue
                items.append({'image_id':info['id'],'category_id':label,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':score})
            predictions.extend(items)
        if start%100==0:
            write(output/'status.json',{'status':'running','completed_images':min(start+view['batch'],len(images)),'total_images':len(images),'elapsed_seconds':time.perf_counter()-started,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES')})
            print(args.view,args.split,start,'/',len(images),flush=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    validation=validate_prediction_items(Path(metadata['path']),predictions)
    require(validation['ok'], validation['errors'][:5])
    pred_path=output/'predictions.bbox.json'
    write(pred_path,predictions,compact=True)
    require(sha(source['checkpoint'])==source['checkpoint_sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:111')
    require(sha(source['metadata'])==source['source_metadata_sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:112')
    require(sha(metadata['path'])==metadata['sha256'], 'validation failed at research/rfdetr_inference/infer_worker.py:113')
    summary={'actual_torch_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'actual_torch_cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'status':'completed','view_id':args.view,'split':args.split,'source':view['source'],'checkpoint':source['checkpoint'],'checkpoint_sha256':source['checkpoint_sha256'],'source_metadata':source['metadata'],'source_metadata_sha256':source['source_metadata_sha256'],'metadata_sha256':metadata['sha256'],'prediction_sha256':sha(pred_path),'predict':settings,'images':len(images),'detections':len(predictions),'inference_seconds_including_decode':elapsed,'images_per_second':len(images)/elapsed,'dropped_background':dropped_background,'dropped_zero_area':dropped_zero,'prediction_format':'COCO original image pixel xywh; flip inverted once','code_sha256':sha(__file__),'versions':{p:importlib.metadata.version(p) for p in ['torch','torchvision','rfdetr','rfdetr-plus','ultralytics']}}
    write(done,summary); write(output/'prediction_validation.json',validation); write(output/'status.json',summary)
    print('completed',json.dumps(summary),flush=True)

if __name__=='__main__': main()
