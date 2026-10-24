import concurrent.futures,contextlib,hashlib,io,itertools,json,multiprocessing,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions,split_image_groups
S={}
def initialize():
 from pycocotools.coco import COCO
 S['data']=json.loads((ROOT/'resource/data/val.json').read_text())
 S['partition']=json.loads((OUT/'partition.json').read_text())
 ids=set(S['partition']['search']['image_ids']);S['images']=[i for i in S['data']['images'] if i['id'] in ids]
 S['sources']=json.loads((OUT/'sources.json').read_text())
 S['pred']={k:[p for p in json.loads((Path(v['local_source'])/'predictions/val.bbox.json').read_text()) if p['image_id'] in ids] for k,v in S['sources'].items()}
 E.STATE['metadata']=ROOT/'resource/data/val.json'
 with contextlib.redirect_stdout(io.StringIO()):E.STATE['coco']=COCO(str(E.STATE['metadata']))
def spec(sources,weights=None,iou=.85,conf='box_and_model_avg',skip=.001):
 return dict(sources=list(sources),weights=weights or [1.]*len(sources),method='wbf',iou_thr=iou,skip_box_thr=skip,conf_type=conf,max_det=100)
def key(s):return hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:20]
def run(s):
 p=OUT/'search'/key(s)/'result.json'
 if p.exists():return json.loads(p.read_text())
 start=time.monotonic()
 pred=fuse_predictions(S['images'],[S['pred'][k] for k in s['sources']],**{k:v for k,v in s.items() if k!='sources'})
 m=E.evaluate(pred,S['partition']['search']['image_ids'],p.parent/'metrics.json')
 row={'spec':s,'search':m,'seconds':time.monotonic()-start,'detections':len(pred),'id':key(s)};E.write_json(p,row);return row
def batch(specs,stage):
 unique={key(s):s for s in specs};E.write_json(OUT/f'{stage}_plan.json',list(unique.values()))
 results=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
  fs=[pool.submit(run,s) for s in unique.values()]
  for f in concurrent.futures.as_completed(fs):
   r=f.result();results.append(r)
   if len(results)%10==0 or len(results)==len(fs):print(stage,len(results),'/',len(fs),'best',max(v['search']['AP'] for v in results),flush=True)
 results.sort(key=lambda r:-r['search']['AP']);E.write_json(OUT/f'{stage}_results.json',results);return results
def main():
 top=json.loads((OUT/'top3_sources.json').read_text());sources={}
 for family,prefix in [('yolo26x','X'),('yolo26l','L'),('deformable_detr','T'),('faster_rcnn','R')]:
  for i,row in enumerate(top[family],1):sources[f'{prefix}{i}']=row
 E.write_json(OUT/'sources.json',sources)
 data=json.loads((ROOT/'resource/data/val.json').read_text());E.write_json(OUT/'partition.json',split_image_groups(data['images'],.6,3407))
 y=[k for k in sources if k[0] in 'XL'];other=[k for k in sources if k[0] in 'TR']
 specs=[]
 for n in range(2,7):
  for subset in itertools.combinations(y,n):
   for iou,conf in itertools.product([.75,.85,.90],['box_and_model_avg','max']):specs.append(spec(subset,iou=iou,conf=conf))
 for a,b,w,iou in itertools.product(y,other,[.1,.3],[.8,.9]):specs.append(spec([a,b],[1,w],iou))
 for prefix in ['X','L','T','R']:
  ks=[k for k in sources if k.startswith(prefix)];specs.append(spec(ks))
 for w in [.05,.1,.25,.5,1.]:
  specs.extend([spec(y+other,[1.]*6+[w]*6),spec(y+['T1','R1'],[1.]*6+[w,w])])
 coarse=batch(specs,'coarse')
 # Search-only refinement: retain 8 distinct source subsets.
 seeds=[];seen=set()
 for r in coarse:
  identity=tuple(r['spec']['sources'])
  if identity not in seen:seeds.append(r['spec']);seen.add(identity)
  if len(seeds)==8:break
 E.write_json(OUT/'refinement_seeds.json',seeds)
 fine=[]
 for s in seeds:
  for iou,conf,skip in itertools.product([.8,.825,.85,.875,.9,.925],['box_and_model_avg','max','absent_model_aware_avg'],[.001,.01]):
   fine.append({**s,'iou_thr':iou,'conf_type':conf,'skip_box_thr':skip})
 # Add each distinct non-YOLO to best YOLO backbone, and remove one YOLO at a time.
 backbone=next(r['spec'] for r in coarse if all(k[0] in 'XL' for k in r['spec']['sources']))
 for non,w,iou in itertools.product(other,[.025,.05,.1,.2,.4],[.825,.875,.925]):
  fine.append(spec(backbone['sources']+[non],backbone['weights']+[w],iou))
 for ratio in [.5,.75,1.,1.5,2.]:
  for iou in [.825,.85,.875,.9]:fine.append(spec(backbone['sources'],[ratio if k[0]=='X' else 1. for k in backbone['sources']],iou))
 refined=batch(fine,'refined')
 allrows=sorted({r['id']:r for r in coarse+refined}.values(),key=lambda r:-r['search']['AP'])
 best=allrows[0]['spec'];weights=[]
 for i in range(len(best['sources'])):
  for factor in [.5,.75,1.25,1.5]:
   w=best['weights'].copy();w[i]*=factor;weights.append({**best,'weights':w})
 final=batch(weights,'weights')
 allrows=sorted({r['id']:r for r in allrows+final}.values(),key=lambda r:-r['search']['AP'])
 E.write_json(OUT/'search_results.json',allrows)
 # Freeze before examining confirmation data; freeze per architectural family too.
 shortlist={}
 for r in allrows:
  ks=r['spec']['sources'];family='cross_architecture' if any(k[0] in 'TR' for k in ks) else 'yolo'
  if family not in shortlist:shortlist[family]=r
 E.write_json(OUT/'frozen.json',{'selected':allrows[0],'shortlist':shortlist,'candidates':len(allrows),'selection':'search AP only; confirmation not used for parameter changes'})
 print('FROZEN',json.dumps(allrows[0]),flush=True)
if __name__=='__main__':main()
