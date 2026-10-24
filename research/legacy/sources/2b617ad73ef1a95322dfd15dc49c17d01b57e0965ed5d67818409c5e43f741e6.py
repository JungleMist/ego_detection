"""Descriptive leave-one-out analysis only; do not reselect frozen recipes."""
import contextlib,copy,io,json,sys
from pathlib import Path
O=Path(__file__).resolve().parent;ROOT=O.parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions
from pycocotools.coco import COCO
if __name__=='__main__':
 sources=json.loads((O/'sources.json').read_text());frozen=json.loads((O/'frozen.json').read_text());data=json.loads((ROOT/'resource/data/val.json').read_text());E.STATE['metadata']=ROOT/'resource/data/val.json'
 with contextlib.redirect_stdout(io.StringIO()):E.STATE['coco']=COCO(str(E.STATE['metadata']))
 preds={k:json.loads((Path(r['local_source'])/'predictions/val.bbox.json').read_text()) for k,r in sources.items()}
 result={}
 for family in ['cross_architecture','available_weights']:
  spec=frozen['shortlist'][family]['spec'];rows=[]
  for i,removed in enumerate(spec['sources']):
   s=copy.deepcopy(spec);s['sources'].pop(i);s['weights'].pop(i)
   pred=fuse_predictions(data['images'],[preds[k] for k in s['sources']],**{k:v for k,v in s.items() if k!='sources'})
   m=E.evaluate(pred,sorted(E.STATE['coco'].imgs),O/'ablation'/family/f'remove_{removed}.json');rows.append({'removed':removed,'spec':s,'full':m})
   print(family,'remove',removed,m['AP'],flush=True)
  result[family]=rows
 E.write_json(O/'ablation.json',{'purpose':'post-selection descriptive ablation; no changes to frozen recipes','results':result})
