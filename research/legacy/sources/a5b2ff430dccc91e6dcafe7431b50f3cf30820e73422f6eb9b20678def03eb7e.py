import contextlib,io,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions
from pycocotools.coco import COCO

def main():
 frozen=json.loads((O/'frozen.json').read_text());sources=json.loads((O/'sources.json').read_text());partition=json.loads((O/'partition.json').read_text())
 data=json.loads((ROOT/'resource/data/val.json').read_text());E.STATE['metadata']=ROOT/'resource/data/val.json'
 with contextlib.redirect_stdout(io.StringIO()):E.STATE['coco']=COCO(str(E.STATE['metadata']))
 preds={k:json.loads((Path(v['local_source'])/'predictions/val.bbox.json').read_text()) for k,v in sources.items()}
 records={}
 cases={f'single_{k}':{'sources':[k],'method':'single'} for k in sources}
 cases.update({family:row['spec'] for family,row in frozen['shortlist'].items()});cases['selected']=frozen['selected']['spec']
 for name,spec in cases.items():
  target=O/'confirmation'/name
  pred=preds[spec['sources'][0]] if spec['method']=='single' else fuse_predictions(data['images'],[preds[k] for k in spec['sources']],**{k:v for k,v in spec.items() if k!='sources'})
  validation=E.validate_prediction_items(E.STATE['metadata'],pred);assert validation['ok'],validation['errors'][:3]
  E.write_json(target/'validation.json',validation);E.write_json(target/'spec.json',spec)
  path=target/'val.bbox.json';path.write_text(json.dumps(pred,separators=(',',':'))+'\n')
  result={'spec':spec,'prediction_sha256':E.sha256(path),'metrics':{}}
  for split,ids in [('search',partition['search']['image_ids']),('confirm',partition['confirm']['image_ids']),('full',sorted(E.STATE['coco'].imgs))]:
   result['metrics'][split]=E.evaluate(pred,ids,target/f'{split}_metrics.json')
  if name in ['selected','yolo','cross_architecture','single_X1']:
   process=subprocess.run([sys.executable,str(ROOT/'resource/eval.py'),'--gt',str(E.STATE['metadata']),'--pred',str(path),'--per-class'],capture_output=True,text=True,check=True)
   (target/'course_evaluator.txt').write_text(process.stdout)
   parsed=E.re.findall(r'Average Precision.*?=\s+(-?[0-9.]+)',process.stdout)
   assert len(parsed)==6 and all(abs(float(v)-result['metrics']['full'][k])<.000501 for k,v in zip(E.METRICS[:6],parsed))
  records[name]=result;E.write_json(target/'result.json',result)
  print(name,{s:round(v['AP'],6) for s,v in result['metrics'].items()},flush=True)
 bestsingle=max([k for k in records if k.startswith('single_')],key=lambda k:records[k]['metrics']['search']['AP'])
 accepted=all(records['selected']['metrics'][s]['AP']>records[bestsingle]['metrics'][s]['AP'] for s in ['search','confirm'])
 E.write_json(O/'confirmation_summary.json',{'status':'completed','frozen':frozen,'records':records,'baseline':bestsingle,'accepted':accepted,'warning':'internal reused validation; historical non-YOLO inference is unverified until re-inferred; final selected YOLO will be independently re-inferred'})
 print('ACCEPTED',accepted,flush=True)
if __name__=='__main__':main()
