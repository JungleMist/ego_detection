"""Expanded WBF search; all predictions and candidate artifacts stay on server."""
import concurrent.futures
import contextlib
import hashlib
import io
import itertools
import json
import multiprocessing
import sys
import time
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
sys.path[:0] = [str(OUT / 'code/src'), str(OUT / 'code/scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions, split_image_groups
STATE = {}

def write(path, value):
    E.write_json(path, value)

def initialize():
    from pycocotools.coco import COCO
    data = json.loads((ROOT / 'resource/data/val.json').read_text())
    partition = json.loads((OUT / 'partition.json').read_text())
    ids = set(partition['search']['image_ids'])
    STATE['images'] = [image for image in data['images'] if image['id'] in ids]
    STATE['ids'] = sorted(ids)
    sources = json.loads((OUT / 'search_sources.json').read_text())
    STATE['predictions'] = {name: [p for p in json.loads(Path(row['predictions']['val']).read_text()) if p['image_id'] in ids] for name, row in sources.items()}
    E.STATE['metadata'] = ROOT / 'resource/data/val.json'
    with contextlib.redirect_stdout(io.StringIO()):
        E.STATE['coco'] = COCO(str(E.STATE['metadata']))

def spec(names, weights=None, iou=0.925, conf='box_and_model_avg', skip=0.001):
    return dict(sources=list(names), weights=weights or [1.0] * len(names), method='wbf',
                iou_thr=iou, conf_type=conf, skip_box_thr=skip, max_det=100)

def identity(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:20]

def evaluate(recipe):
    target = OUT / 'search' / identity(recipe)
    cache = target / 'result.json'
    if cache.exists():
        return json.loads(cache.read_text())
    start = time.monotonic()
    predictions = fuse_predictions(STATE['images'], [STATE['predictions'][name] for name in recipe['sources']],
                                   **{k: v for k, v in recipe.items() if k != 'sources'})
    metrics = E.evaluate(predictions, STATE['ids'], target / 'metrics.json')
    row = dict(id=identity(recipe), spec=recipe, search=metrics, seconds=time.monotonic()-start,
               detections=len(predictions))
    write(cache, row)
    return row

def batch(recipes, name):
    unique = {identity(recipe): recipe for recipe in recipes}
    write(OUT / f'{name}_plan.json', list(unique.values()))
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context('spawn'), initializer=initialize) as pool:
        futures = [pool.submit(evaluate, recipe) for recipe in unique.values()]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            if len(results) % 20 == 0 or len(results) == len(futures):
                best = max(row['search']['AP'] for row in results)
                print(name, len(results), '/', len(futures), 'best_search_AP', best, flush=True)
    results.sort(key=lambda row: (-row['search']['AP'], row['id']))
    write(OUT / f'{name}_results.json', results)
    return results

def main():
    data = json.loads((ROOT / 'resource/data/val.json').read_text())
    partition = split_image_groups(data['images'], 0.6, 3407)
    assert len(partition['search']['image_ids']) == 563
    write(OUT / 'partition.json', partition)
    sources = json.loads((OUT / 'search_sources.json').read_text())
    yolo = ['X1', 'X2', 'X3', 'L1', 'L2']
    old = spec(yolo + ['T2', 'R1'], [1, 1, 1.25, 1, 1, 0.025, 0.025])
    verified_old = spec(yolo + ['R3'], [1, 0.5, 1, 1, 1, 0.025])
    new = [name for name in sources if name[0] in 'MS']
    bases = [spec(yolo), old, verified_old]
    plan = [old, verified_old]
    for count in range(1, len(new)+1):
        for subset in itertools.combinations(new, count):
            for base in bases:
                plan.append(spec(base['sources'] + list(subset), base['weights'] + [0.5]*len(subset)))
    for base, name, weight, iou in itertools.product(bases, new, [0.1, 0.25, 1, 2], [0.875, 0.925, 0.95]):
        plan.append(spec(base['sources'] + [name], base['weights'] + [weight], iou))
    for prefix in ['M', 'S']:
        names = [name for name in new if name.startswith(prefix)]
        for iou in [0.85, 0.9, 0.925, 0.95]:
            plan.append(spec(names, iou=iou))
        for base, weight, iou in itertools.product(bases, [0.1, 0.25, 1], [0.9, 0.925, 0.95]):
            plan.append(spec(base['sources'] + names, base['weights'] + [weight]*len(names), iou))
    coarse = batch(plan, 'coarse')
    seeds = []
    seen = set()
    for row in coarse:
        names = tuple(row['spec']['sources'])
        if names not in seen:
            seen.add(names)
            seeds.append(row['spec'])
        if len(seeds) == 5:
            break
    write(OUT / 'refinement_seeds.json', seeds)
    plan = []
    for recipe in seeds:
        for iou, conf, skip in itertools.product([0.875, 0.9, 0.9125, 0.925, 0.9375, 0.95],
                                                ['box_and_model_avg', 'absent_model_aware_avg', 'max'], [0.001, 0.01]):
            plan.append(dict(recipe, iou_thr=iou, conf_type=conf, skip_box_thr=skip))
    rows = coarse + batch(plan, 'refined')
    rows.sort(key=lambda row: -row['search']['AP'])
    best = rows[0]['spec']
    plan = []
    # Weight scan and source additions/removals use search images only.
    for index in range(len(best['sources'])):
        for factor in [0.25, 0.5, 0.75, 1.25, 1.5, 2.0]:
            weights = best['weights'].copy()
            weights[index] *= factor
            plan.append(dict(best, weights=weights))
        names = best['sources'].copy()
        weights = best['weights'].copy()
        names.pop(index)
        weights.pop(index)
        plan.append(dict(best, sources=names, weights=weights))
    for name in sources:
        if name in best['sources']:
            continue
        for weight in ([0.01, 0.025, 0.1] if name[0] in 'TR' else [0.1, 0.25, 0.5]):
            plan.append(dict(best, sources=best['sources']+[name], weights=best['weights']+[weight]))
    rows += batch(plan, 'weights_and_membership')
    rows = sorted({row['id']: row for row in rows}.values(), key=lambda row: (-row['search']['AP'], row['id']))
    best = rows[0]['spec']
    final = []
    for iou, skip in itertools.product([0.9, 0.9125, 0.925, 0.9375, 0.95, 0.9625, 0.975], [0.0001, 0.001, 0.005, 0.01]):
        final.append(dict(best, iou_thr=iou, skip_box_thr=skip))
    rows += batch(final, 'boundary')
    rows = sorted({row['id']: row for row in rows}.values(), key=lambda row: (-row['search']['AP'], row['id']))
    write(OUT / 'search_results.json', rows)
    shortlist = {}
    for row in rows:
        has_new = any(name[0] in 'MS' for name in row['spec']['sources'])
        family = 'with_new_sizes' if has_new else 'old_models'
        if family not in shortlist:
            shortlist[family] = row
    frozen = dict(selected=rows[0], shortlist=shortlist, baseline_old=old, baseline_verified=verified_old,
                  candidates=len(rows), selection='search AP only; frozen before confirmation; reused validation is not independent')
    write(OUT / 'frozen.json', frozen)
    print('FROZEN', json.dumps({'candidates': len(rows), 'AP': rows[0]['search']['AP'], 'spec': rows[0]['spec']}), flush=True)

if __name__ == '__main__':
    main()
