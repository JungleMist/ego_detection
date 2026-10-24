import hashlib
import importlib.util
import json
from pathlib import Path
import warnings
from ego_detection.ensemble import fuse_predictions

root = Path.cwd()
out = root / 'outputs/analysis/20261022_wbf_fix'
saved = root / 'outputs/analysis/20261019_model_ensemble_v2'
spec = importlib.util.spec_from_file_location('explore', root / 'scripts/explore_model_ensemble.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
config = json.loads((saved / 'config.json').read_text())
recipe = json.loads((saved / 'selected/fusion.json').read_text())
result = {'recipe': recipe}
try:
    module.audit(config)
except ValueError as error:
    result['strict_preflight_rejects_legacy'] = str(error)
else:
    raise AssertionError('legacy sources unexpectedly verified')
with warnings.catch_warnings(record=True) as records:
    provenance = module.audit(config, allow_unverified=True)
result['source_audit'] = {name: row['inference_audit']['status'] for name, row in provenance.items()}
result['preflight_warnings'] = len(records)
for split, metadata_key in [('val', 'metadata'), ('test', 'test_metadata')]:
    data = json.loads((root / config[metadata_key]).read_text())
    predictions = [json.loads((root / config['sources'][name] / f'predictions/{split}.bbox.json').read_text())
                   for name in recipe['sources']]
    fused = fuse_predictions(data['images'], predictions,
                             **{key: recipe[key] for key in ['weights', 'method', 'iou_thr', 'skip_box_thr', 'conf_type', 'max_det']})
    encoded = (json.dumps(fused, separators=(',', ':'), allow_nan=False) + '\n').encode()
    assert encoded == (saved / f'selected/{split}.bbox.json').read_bytes(), split
    result[split] = {'detections': len(fused), 'sha256': hashlib.sha256(encoded).hexdigest(),
                     'matches_saved_bytes': True}
    if split == 'val':
        module.initialize(config, saved)
        result['val']['metrics'] = module.evaluate(fused, [image['id'] for image in data['images']], out / 'val_metrics.json')
module.STATE['output'] = out
with warnings.catch_warnings(record=True):
    exported = module.export_test(config, {'spec': recipe}, allow_unverified=True)
assert not exported['inference_verified']
assert (out / 'selected/submission.csv').read_bytes() == (saved / 'selected/submission.csv').read_bytes()
result['exported'] = exported
result['submission_matches_saved_bytes'] = True
module.write_json(out / 'replay_result.json', result)
print(json.dumps({key: value for key,value in result.items() if key not in ['recipe','val','exported']}, indent=2))
print('val AP:', result['val']['metrics']['AP'])
print('val hash:', result['val']['sha256'])
print('test hash:', result['test']['sha256'])
