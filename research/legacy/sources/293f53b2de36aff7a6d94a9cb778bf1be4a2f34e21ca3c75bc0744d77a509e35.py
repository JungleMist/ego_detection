import contextlib
import io
import json
import sys
from pathlib import Path
ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
sys.path[:0] = [str(OUT/'code/src'), str(OUT/'code/scripts')]
import explore_model_ensemble as E
from pycocotools.coco import COCO
E.STATE['metadata'] = ROOT/'resource/data/val.json'
with contextlib.redirect_stdout(io.StringIO()):
    E.STATE['coco'] = COCO(str(E.STATE['metadata']))
sources = json.loads((OUT/'sources.json').read_text())
result = {}
for name in ['T2','R1']:
    old = json.loads(Path(sources[name]['predictions']['val']).read_text())
    new = json.loads((OUT/'fresh'/name/'val/predictions/val.bbox.json').read_text())
    metrics = E.evaluate(new, sorted(E.STATE['coco'].imgs), OUT/'restored_check'/name/'fresh_full.json')
    old_metrics = json.loads((OUT/'singles'/name/'full_metrics.json').read_text())
    by_key = lambda p: (p['image_id'],p['category_id'],-p['score'],*p['bbox'])
    old.sort(key=by_key)
    new.sort(key=by_key)
    paired = [(a,b) for a,b in zip(old,new) if a['image_id']==b['image_id'] and a['category_id']==b['category_id']]
    result[name] = {'historical_AP': old_metrics['AP'],'fresh_AP':metrics['AP'],'delta':metrics['AP']-old_metrics['AP'],
                    'old_count':len(old),'fresh_count':len(new),'sorted_value_equal':old==new,
                    'comparable_order_pairs':len(paired),'max_score_delta_for_comparable_order':max((abs(a['score']-b['score']) for a,b in paired),default=0)}
E.write_json(OUT/'restored_check.json', result)
print(json.dumps(result), flush=True)
