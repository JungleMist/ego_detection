import itertools,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import search as S
E=S.E;O=S.OUT
if __name__=='__main__':
 rows=json.loads((O/'search_results.json').read_text());best=rows[0]['spec']
 ybest=next(r['spec'] for r in rows if all(k[0] in 'XL' for k in r['spec']['sources']))
 other=[f'{p}{i}' for p in 'TR' for i in range(1,4)]
 plan=[]
 for pair,w,iou in itertools.product(itertools.combinations(other,2),[.025,.1,.3],[.85,.9,.925]):
  plan.append(S.spec(ybest['sources']+list(pair),ybest['weights']+[w,w],iou))
 for iou,skip in itertools.product([.91,.92,.93,.94,.95,.96,.975],[.0001,.001,.005,.01,.03]):
  plan.append({**best,'iou_thr':iou,'skip_box_thr':skip})
 extra=S.batch(plan,'joint_and_boundary')
 rows=sorted({r['id']:r for r in rows+extra}.values(),key=lambda r:-r['search']['AP'])
 # One last coordinate-weight scan using the best candidate found above.
 b=rows[0]['spec'];plan=[]
 for i,w in itertools.product(range(len(b['sources'])),[.5,.75,1.25,1.5,2.]):
  weights=b['weights'].copy();weights[i]*=w;plan.append({**b,'weights':weights})
 extra=S.batch(plan,'final_weights');rows=sorted({r['id']:r for r in rows+extra}.values(),key=lambda r:-r['search']['AP'])
 shortlist={}
 for r in rows:
  fam='cross_architecture' if any(k[0] in 'TR' for k in r['spec']['sources']) else 'yolo'
  if fam not in shortlist:shortlist[fam]=r
 E.write_json(O/'search_results.json',rows)
 E.write_json(O/'frozen.json',{'selected':rows[0],'shortlist':shortlist,'candidates':len(rows),'selection':'search AP only; no confirmation examined during coarse/refined/weight/joint/boundary searches'})
 print('FINAL FROZEN',json.dumps(rows[0]),flush=True)
