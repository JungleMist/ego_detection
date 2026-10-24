import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import warnings

from pycocotools.coco import COCO
from ego_detection.ensemble import fuse_predictions

root = Path('/Users/jsu/ego_detection')
spec = importlib.util.spec_from_file_location('explore', root / 'scripts/explore_model_ensemble.py')
explore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(explore)
images = [{'id': 1, 'width': 100, 'height': 100, 'group_id': 'one'}]
item = {'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 20, 20], 'score': 0.9}
print('source_AB_score', fuse_predictions(images, [[item], []], weights=[1, 1])[0]['score'])
print('source_AAB_score', fuse_predictions(images, [[item], [item], []], weights=[1, 1, 1])[0]['score'])
config = {'sources': {'A': 'a', 'B': 'b'}, 'combinations': [{'name': 'dup', 'family': 'multi', 'sources': ['A', 'A', 'B'], 'weights': [1,1,1]}], 'conf_types': ['box_and_model_avg'], 'iou_thresholds': [0.7], 'skip_box_thr': 0.001, 'max_det': 100}
print('duplicate_combination_accepted', explore.candidates(config)[-1]['sources'])
with tempfile.TemporaryDirectory(dir='/tmp/ego-wbf-review') as temporary:
    out = Path(temporary)
    meta = out / 'metadata.json'
    document = {'info': {}, 'images': images, 'categories': [{'id': 1, 'name': 'object'}], 'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [10,10,20,20], 'area': 400, 'iscrowd': 0}]}
    meta.write_text(json.dumps(document))
    with contextlib.redirect_stdout(io.StringIO()):
        explore.STATE['coco'] = COCO(str(meta))
    try:
        explore.evaluate([], [1], out / 'empty.json')
    except Exception as error:
        print('empty_evaluate_error', type(error).__name__, str(error))
    for key in ('missing', 'different_hash'):
        source = out / key
        (source / 'predictions').mkdir(parents=True)
        (source / 'predictions/test.bbox.json').write_text(json.dumps([item]))
        (source / 'dataset_fingerprint.json').write_text(json.dumps({'test.json': hashlib.sha256(meta.read_bytes()).hexdigest()}))
        if key == 'different_hash':
            (source / 'evaluation').mkdir()
            for split in ('val', 'test'):
                (source / f'evaluation/{split}_inference_summary.json').write_text(json.dumps({'checkpoint': 'best.pt', 'predict': {'conf':0.001}, 'checkpoint_sha256': split}))
        explore.STATE['output'] = out / f'export_{key}'
        (explore.STATE['output'] / 'selected').mkdir(parents=True)
        export_config = {'test_metadata': str(meta), 'sources': {'A': str(source)}}
        selected = {'spec': {'name': 'fused', 'sources': ['A'], 'method': 'wbf', 'weights': [1], 'iou_thr': 0.7, 'skip_box_thr': 0.001, 'conf_type': 'box_and_model_avg', 'max_det': 100}}
        result = explore.export_test(export_config, selected)
        print('export_accepted_'+key, result['validation']['ok'])
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    try:
        print('zero_score_result', fuse_predictions(images, [[{**item, 'score':0}, {**item, 'score':0, 'bbox':[11,10,20,20]}]], weights=[1], skip_box_thr=0))
    except Exception as error:
        print('zero_score_error', type(error).__name__, str(error))

saved = root / 'outputs/analysis/20261019_model_ensemble_v2'
config = json.loads((saved / 'config.json').read_text())
provenance = json.loads((saved / 'provenance.json').read_text())
recipe = json.loads((saved / 'selected/fusion.json').read_text())
print('saved_recipe', recipe)
for path, digest in provenance['source_code_sha256'].items():
    print('code_hash_matches', path, hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest)
for split, meta_key in [('val','metadata'), ('test','test_metadata')]:
    data = json.loads((root / config[meta_key]).read_text())
    inputs = []
    for name in recipe['sources']:
        path = root / config['sources'][name] / f'predictions/{split}.bbox.json'
        inputs.append(json.loads(path.read_text()))
        if split == 'val':
            print('source_hash_matches', name, hashlib.sha256(path.read_bytes()).hexdigest() == provenance['sources'][name]['prediction_sha256'])
    fused = fuse_predictions(data['images'], inputs, **{k:recipe[k] for k in ['weights','method','iou_thr','skip_box_thr','conf_type','max_det']})
    encoded = (json.dumps(fused,separators=(',',':'),allow_nan=False)+'\n').encode()
    path = saved / 'selected' / f'{split}.bbox.json'
    digest = hashlib.sha256(encoded).hexdigest()
    print('reproduce', split, 'detections',len(fused),'hash',digest,'saved_byte_equal', encoded == path.read_bytes())
    if split == 'val':
        with contextlib.redirect_stdout(io.StringIO()):
            explore.STATE['coco'] = COCO(str(root / config[meta_key]))
        metrics = explore.evaluate(fused, [i['id'] for i in data['images']], Path('/tmp/ego-wbf-review/reproduced_metrics.json'))
        print('reproduced_AP',metrics['AP'])
