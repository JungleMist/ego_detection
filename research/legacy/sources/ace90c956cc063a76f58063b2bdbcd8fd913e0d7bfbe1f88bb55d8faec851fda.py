"""Audit fresh inference, evaluate unchanged frozen recipes, export locally only."""
import contextlib,csv,io,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions
from ego_detection.submission import export_submission
from pycocotools.coco import COCO

def main():
 sources=json.loads((O/'sources.json').read_text());frozen=json.loads((O/'frozen.json').read_text());partition=json.loads((O/'partition.json').read_text());history=json.loads((O/'confirmation_summary.json').read_text())
 audit={};bundles={}
 for name in ['X1','X2','X3','L1','L2','L3','R3']:
  dest=O/'verified_sources'/name;dest.mkdir(parents=True,exist_ok=True)
  for sub in ['predictions','evaluation']:(dest/sub).mkdir(exist_ok=True)
  manifests={}
  for split in ['val','test']:
   source=O/'remote/fresh'/name/split
   manifest=json.loads((source/'manifest.json').read_text());assert manifest['status']=='completed',(name,split,manifest)
   summary=json.loads((source/f'evaluation/{split}_inference_summary.json').read_text())
   assert summary['checkpoint_sha256']==manifest['checkpoint_sha256']
   original=Path(sources[name]['local_source'])/f'predictions/{split}.bbox.json'
   actual=source/f'predictions/{split}.bbox.json'
   assert E.sha256(actual)==summary['prediction_sha256']
   assert E.sha256(ROOT/f'resource/data/{split}.json')==summary['metadata_sha256']
   source_params=Path(sources[name]['local_source'])/'parameters.json'
   remote_param='/home/sujunhang/ego_detection/'+sources[name]['run']+'/parameters.json'
   assert manifest['source_files'][remote_param]==E.sha256(source_params)
   manifests[split]={'manifest':manifest,'historical_prediction_sha256':E.sha256(original),'fresh_prediction_sha256':E.sha256(actual),'byte_identical_to_historical':E.sha256(original)==E.sha256(actual),'value_identical_to_historical':json.loads(original.read_text())==json.loads(actual.read_text())}
   shutil.copyfile(actual,dest/f'predictions/{split}.bbox.json')
   shutil.copyfile(source/f'evaluation/{split}_inference_summary.json',dest/f'evaluation/{split}_inference_summary.json')
  record=E.audit_inference(dest,{'val':ROOT/'resource/data/val.json','test':ROOT/'resource/data/test.json'})
  assert record['status']=='verified'
  E.write_json(dest/'provenance.json',{'source_run':sources[name]['run'],'inference_audit':record,'historical_comparison':manifests})
  audit[name]={'status':'verified','historical_comparison':manifests,'inference_audit':record};bundles[name]=dest
 data=json.loads((ROOT/'resource/data/val.json').read_text());E.STATE['metadata']=ROOT/'resource/data/val.json'
 with contextlib.redirect_stdout(io.StringIO()):E.STATE['coco']=COCO(str(E.STATE['metadata']))
 results={};valpred={name:json.loads((dest/'predictions/val.bbox.json').read_text()) for name,dest in bundles.items()}
 cases={'single_X1':{'sources':['X1'],'method':'single'},'yolo':frozen['shortlist']['yolo']['spec'],'available_weights':frozen['shortlist']['available_weights']['spec']}
 for name,spec in cases.items():
  target=O/'fresh_results'/name
  pred=valpred['X1'] if spec['method']=='single' else fuse_predictions(data['images'],[valpred[k] for k in spec['sources']],**{k:v for k,v in spec.items() if k!='sources'})
  validation=E.validate_prediction_items(E.STATE['metadata'],pred);assert validation['ok'],validation['errors'][:3]
  target.mkdir(parents=True,exist_ok=True);path=target/'val.bbox.json';path.write_text(json.dumps(pred,separators=(',',':'))+'\n')
  result={'spec':spec,'prediction_sha256':E.sha256(path),'validation':validation,'metrics':{}}
  for split,ids in [('search',partition['search']['image_ids']),('confirm',partition['confirm']['image_ids']),('full',sorted(E.STATE['coco'].imgs))]:result['metrics'][split]=E.evaluate(pred,ids,target/f'{split}_metrics.json')
  p=subprocess.run([sys.executable,str(ROOT/'resource/eval.py'),'--gt',str(E.STATE['metadata']),'--pred',str(path),'--per-class'],capture_output=True,text=True,check=True)
  (target/'course_evaluator.txt').write_text(p.stdout)
  printed=E.re.findall(r'Average Precision.*?=\s+(-?[0-9.]+)',p.stdout)
  assert len(printed)==6 and all(abs(float(v)-result['metrics']['full'][k])<.000501 for k,v in zip(E.METRICS[:6],printed))
  result['AP_delta_from_historical']=result['metrics']['full']['AP']-history['records'][name]['metrics']['full']['AP']
  results[name]=result;E.write_json(target/'result.json',result)
 selected='available_weights';accepted=all(results[selected]['metrics'][s]['AP']>results['single_X1']['metrics'][s]['AP'] for s in ['search','confirm'])
 if not accepted:raise RuntimeError('Fresh frozen candidate failed go/no-go; no submission exported')
 spec=cases[selected];test=json.loads((ROOT/'resource/data/test.json').read_text());testpred=[json.loads((bundles[k]/'predictions/test.bbox.json').read_text()) for k in spec['sources']]
 fused=fuse_predictions(test['images'],testpred,**{k:v for k,v in spec.items() if k!='sources'})
 target=O/'verified_selected';target.mkdir(exist_ok=True);path=target/'test.bbox.json';path.write_text(json.dumps(fused,separators=(',',':'))+'\n')
 csvpath=target/'submission.csv';validation=export_submission(ROOT/'resource/data/test.json',path,csvpath)
 with csvpath.open(newline='') as f:decoded=[p for row in csv.DictReader(f) for p in json.loads(row['predictions'])]
 assert decoded==fused,'CSV and fused JSON differ'
 shutil.copyfile(O/'fresh_results'/selected/'val.bbox.json',target/'val.bbox.json')
 E.write_json(target/'fusion.json',spec);E.write_json(target/'submission_validation.json',validation)
 E.write_json(target/'val_metrics.json',results[selected]['metrics']['full'])
 verification={'status':'completed','inference_verified':True,'source_audits':audit,'frozen_recipe_used_unchanged':True,'results':results,'selected':selected,'accepted':accepted,'export':{'submission':str(csvpath),'validation':validation,'csv_matches_json':True,'csv_sha256':E.sha256(csvpath),'test_prediction_sha256':E.sha256(path),'uploaded':False}}
 E.write_json(O/'fresh_verification.json',verification)
 print(json.dumps({'status':'completed','results':{k:v['metrics']['full']['AP'] for k,v in results.items()},'export':verification['export']},indent=2),flush=True)
if __name__=='__main__':main()
