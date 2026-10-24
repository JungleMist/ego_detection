import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
records=[]
for rel in ['outputs/20260927/faster_rcnn_r50_fpn_giou_20e/202609270808','outputs/20260929/yolo26x_20e/202609291156']:
 d=ROOT/rel; target=OUT/'normalized'/d.name/d.parent.name
 (target/'predictions').mkdir(parents=True,exist_ok=True)
 record={'source_run':rel,'kind':'historical coordinate conversion, not fresh inference','splits':{}}
 for split in ['val','test']:
  origpath=ROOT/f'resource/data/{split}.json';scaledpath=ROOT/f'outputs/processed_images/{split}.json'
  orig=json.loads(origpath.read_text());scaled=json.loads(scaledpath.read_text())
  fp=json.loads((d/'dataset_fingerprint.json').read_text());assert fp[split+'.json']==sha(scaledpath)
  om={i['id']:i for i in orig['images']};sm={i['id']:i for i in scaled['images']}
  assert om.keys()==sm.keys() and orig['categories']==scaled['categories']
  oa={a['id']:a for a in orig.get('annotations',[])};sa={a['id']:a for a in scaled.get('annotations',[])}
  assert oa.keys()==sa.keys()
  for aid,a in oa.items():
   b=sa[aid];i=a['image_id'];assert i==b['image_id'] and a['category_id']==b['category_id']
   ratios=[om[i]['width']/sm[i]['width'],om[i]['height']/sm[i]['height']]*2
   assert all(abs(v-w*r)<1e-5 for v,w,r in zip(a['bbox'],b['bbox'],ratios))
  predpath=d/f'predictions/{split}.bbox.json';pred=json.loads(predpath.read_text())
  for p in pred:
   i=p['image_id'];ratios=[om[i]['width']/sm[i]['width'],om[i]['height']/sm[i]['height']]*2
   p['bbox']=[v*r for v,r in zip(p['bbox'],ratios)]
  dest=target/f'predictions/{split}.bbox.json';dest.write_text(json.dumps(pred,separators=(',',':')))
  record['splits'][split]={'original_metadata_sha256':sha(origpath),'scaled_metadata_sha256':sha(scaledpath),'source_prediction_sha256':sha(predpath),'normalized_prediction_sha256':sha(dest),'verified_all_gt_boxes':True}
 (target/'parameters.json').write_text((d/'parameters.json').read_text())
 (target/'coordinate_conversion.json').write_text(json.dumps(record,indent=2))
 record['local_source']=str(target);records.append(record)
(OUT/'coordinate_conversions.json').write_text(json.dumps(records,indent=2))
