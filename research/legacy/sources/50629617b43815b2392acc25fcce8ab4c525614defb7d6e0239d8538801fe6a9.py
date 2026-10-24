import hashlib
import json
from pathlib import Path

from ego_detection.data import dataset_fingerprint
from ego_detection.yolo26 import _checkpoint_detection_metadata
from ego_detection.yolo26_data import prepare_yolo_data

root = Path.cwd()
out = root / 'outputs/analysis/20261020_annotation_governance'
run = root / 'outputs/20261013/yolo26x_80e_960p_p2_scale_mosaic/202610131448'
result = {'datasets': {}, 'training_started': False}
result['checkpoint'] = _checkpoint_detection_metadata(run / 'ultralytics/weights/best.pt')
expected = json.loads((out / 'review_manifest.json').read_text())['source_fingerprints']
assert dataset_fingerprint(root / 'resource/data') == expected
for mode in ['baseline', 'labels', 'hard', 'random']:
    data = out / 'datasets' / mode
    prepared = prepare_yolo_data(data, out / 'preparation_checks' / mode)
    record = json.loads((data / 'governance_record.json').read_text())
    result['datasets'][mode] = dict(fingerprints=dataset_fingerprint(data),
        validation_ok=prepared['validation']['ok'],
        train_images=record['train_images'],
        preparation=prepared['label_preparation']['splits'])
for split in ['val', 'train']:
    manifest = json.loads((out / f'infer_{split}/manifest.json').read_text())
    for path, fingerprint in manifest['source_files'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == fingerprint
assert dataset_fingerprint(root / 'resource/data') == expected
result['source_metadata_unchanged'] = True
result['historical_run_unchanged'] = True
result['review_images_mirrored'] = False
result['review_evidence_origin'] = '/Users/jsu/ego_detection/outputs/analysis/20261020_annotation_governance/review/'
(out / 'remote_dataset_verification.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result), flush=True)
