import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
sys.path[:0] = [str(OUT / 'code/src'), str(OUT / 'code/scripts')]
import explore_model_ensemble as E
from pycocotools.coco import COCO

sources = json.loads((OUT / 'search_sources.json').read_text())
E.STATE['metadata'] = ROOT / 'resource/data/val.json'
with contextlib.redirect_stdout(io.StringIO()):
    E.STATE['coco'] = COCO(str(E.STATE['metadata']))
rows = []
for name, row in sources.items():
    predictions = json.loads(Path(row['predictions']['val']).read_text())
    validation = E.validate_prediction_items(E.STATE['metadata'], predictions)
    assert validation['ok'], (name, validation['errors'][:3])
    metrics = E.evaluate(predictions, sorted(E.STATE['coco'].imgs), OUT / 'singles' / name / 'full_metrics.json')
    result = {'source': name, 'run': row['run'], 'seed': row['parameters'].get('seed'), 'full': metrics,
              'validation': validation, 'prediction_sha256': E.sha256(Path(row['predictions']['val']))}
    E.write_json(OUT / 'singles' / name / 'result.json', result)
    rows.append(result)
E.write_json(OUT / 'single_results.json', sorted(rows, key=lambda row: -row['full']['AP']))
print(json.dumps([{'source': row['source'], 'AP': row['full']['AP']} for row in rows]), flush=True)
