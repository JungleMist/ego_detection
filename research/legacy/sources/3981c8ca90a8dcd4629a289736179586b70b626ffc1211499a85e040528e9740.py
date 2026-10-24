import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from ego_detection.annotation_governance import label_digest
from ego_detection.data import dataset_fingerprint
from ego_detection.yolo26 import load_config

root=Path.cwd();out=root/'outputs/analysis/20261020_annotation_governance';source=root/'resource/data'
audit=json.loads((out/'audit.json').read_text());manifest=json.loads((out/'review_manifest.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert dataset_fingerprint(source)==audit['fingerprints']==manifest['source_fingerprints']
assert label_digest(source)==audit['source_labels_digest']
originals={s:json.loads((source/f'{s}.json').read_text()) for s in ['train','val','test']}
train_images={i['id']:i for i in originals['train']['images']};evaluation_ids={i['id'] for s in ['val','test'] for i in originals[s]['images']}
assert not set(train_images)&evaluation_ids
result={'source_metadata_unchanged':True,'source_labels_unchanged':True,'source_fingerprints':dataset_fingerprint(source),'source_labels_digest':label_digest(source),'datasets':{},'training_started':False,'AP_improvement_validated':False}
records={}
for mode in ['baseline','labels','hard','random']:
 data=out/'datasets'/mode; d=json.loads((data/'train.json').read_text());record=json.loads((data/'governance_record.json').read_text());records[mode]=record
 prepared=json.loads((out/'preparation_checks'/f'{mode}.json').read_text())
 ids={i['id'] for i in d['images']};assert not ids&evaluation_ids;assert len(ids)==len(d['images'])
 assert all(type(i['id']) is int for i in d['images'])
 assert all(type(a['id']) is int and type(a['image_id']) is int and type(a['category_id']) is int for a in d['annotations'])
 assert len({a['id'] for a in d['annotations']})==len(d['annotations'])
 assert all(c['source_image_id'] in train_images for c in record['lineage'])
 assert all((data/f'{s}.json').read_bytes()==(source/f'{s}.json').read_bytes() for s in ['val','test'])
 original_mapping={i['id']:i['file_name'] for i in originals['train']['images']}
 repeat_mapping={i['image_id']:i['source_file_name'] for i in record['lineage']}
 for i in d['images']:
  name=original_mapping.get(i['id'],repeat_mapping.get(i['id']));assert name
  assert (data/'images'/i['file_name']).resolve()==(source/'images'/name).resolve()
 result['datasets'][mode]={'fingerprints':dataset_fingerprint(data),'validation_ok':record['validation']['ok'],'train_images':len(d['images']),'annotations':len(d['annotations']),'no_eval_image_ids':True,'all_source_images_original_train':True,'integer_unique_ids':True,'preparation':prepared['label_preparation']['splits']}
assert records['hard']['sampling_pairs']==records['random']['sampling_pairs']
assert len(records['hard']['lineage'])==len(records['random']['lineage'])<=len(train_images)//10
assert len({r['source_image_id'] for r in records['hard']['lineage']})==len(records['hard']['lineage'])
assert all(not records[m]['applied_corrections'] for m in ['baseline','hard','random'])
for change in records['labels']['applied_corrections']:
 assert change['status']=='approved' and change['evidence'] and change['before'] is None
 assert 'resolved_annotation_id' in change
result['paired_sampling_verified']=True
result['review']={'total':len(manifest['reviews']),'reviewed':sum(r.get('reviewed',False) for r in manifest['reviews']),'focus_box_bottle_chair':sum(r['focus_category'] in [1,3,4] for r in manifest['reviews']),'max_per_capture_group':max(Counter(r['group_id'] for r in manifest['reviews']).values())}
assert result['review']['reviewed']==200 and result['review']['max_per_capture_group']<=2
result['tests']={'total':102,'passed':93,'skipped':9,'default_environment':{'total':102,'passed':91,'skipped':11},'command':'uv run --no-sync python -m unittest discover -s tests -v','optional_environment':'PYTHONPATH=/private/tmp/ego_ensemble_env/lib/python3.10/site-packages:src'}
for name in ['final','optional']:
 text=Path(f'/private/tmp/ego_governance_tests_{name}.log').read_text();assert re.search(r'Ran 102 tests',text) and 'OK (skipped=' in text
 shutil.copyfile(f'/private/tmp/ego_governance_tests_{name}.log',out/f'unit_tests_{name}.txt')
shutil.copyfile(out/'unit_tests_optional.txt',out/'unit_tests.txt')
paths=['src/ego_detection/yolo26.py','src/ego_detection/__main__.py','src/ego_detection/annotation_governance.py','scripts/govern_course_annotations.py','scripts/report_course_governance.py','tests/test_stage1.py']
paths += [str(p) for p in Path('configs/experiments/data_enhance').glob('governance_*.yaml')]
result['final_source_sha256']={p:sha(root/p) for p in paths}
result['executed_inference_snapshot_sha256']=sha(Path('/private/tmp/ego_governance_code.tar.gz'))
shutil.copyfile('/private/tmp/ego_governance_code.tar.gz',out/'executed_inference_code.tar.gz')
for mode in ['baseline','labels','hard','random']:
 config=load_config(root/f'configs/experiments/data_enhance/governance_{mode}.yaml')
 saved=json.loads((root/'outputs/20261013/yolo26x_80e_960p_p2_scale_mosaic/202610131448/parameters.json').read_text())
 assert config['train']==saved['train']
 assert config['predict']==saved['predict']
 assert config['per_gpu_batch_size']*8==saved['global_batch_size']
result['historical_training_config_matched']=True
remote=out/'remote_dataset_verification.json'
if remote.exists():
 r=json.loads(remote.read_text())
 for mode in result['datasets']:
  for name in ['train.json','val.json','test.json']:assert r['datasets'][mode]['fingerprints'][name]==result['datasets'][mode]['fingerprints'][name]
 result['linux_coco_hashes_match_local']=True
 result['linux_verification']=str(remote.relative_to(out))
(out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['final_source_sha256','datasets']},indent=2))
