"""Validate frozen recipes with strict inference provenance and export on server."""
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
PREVIOUS = ROOT / 'outputs/analysis/20261022_top3_wbf'
sys.path[:0] = [str(OUT / 'code/src'), str(OUT / 'code/scripts')]
import explore_model_ensemble as E
from ego_detection.ensemble import fuse_predictions
from ego_detection.submission import export_submission
from pycocotools.coco import COCO

def fresh_directory(name, split):
    directory = OUT / 'fresh' / name / split
    if not directory.exists():
        directory = PREVIOUS / 'fresh' / name / split
    return directory

def audit_bundle(name, sources):
    bundle = OUT / 'verified_sources' / name
    bundle.mkdir(parents=True, exist_ok=True)
    records = {}
    for split in ['val', 'test']:
        directory = fresh_directory(name, split)
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['status'] == 'completed', (name, split, manifest)
        summary = json.loads((directory / f'evaluation/{split}_inference_summary.json').read_text())
        prediction = directory / f'predictions/{split}.bbox.json'
        assert E.sha256(prediction) == summary['prediction_sha256']
        assert E.sha256(ROOT / f'resource/data/{split}.json') == summary['metadata_sha256']
        checkpoint = Path(summary['checkpoint'])
        if not checkpoint.exists():
            checkpoint = ROOT / sources[name]['run'] / checkpoint.name
        assert E.sha256(checkpoint) == summary['checkpoint_sha256']
        run = ROOT / sources[name]['run']
        original_parameter_hash = next(value for path, value in manifest['source_files'].items() if path.endswith('/parameters.json'))
        assert E.sha256(run / 'parameters.json') == original_parameter_hash
        for relative in [f'predictions/{split}.bbox.json', f'evaluation/{split}_inference_summary.json']:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / relative, target)
        historical = Path(sources[name]['predictions'][split])
        records[split] = {'manifest': manifest, 'value_identical_to_historical': json.loads(prediction.read_text()) == json.loads(historical.read_text()),
                          'historical_prediction_sha256': E.sha256(historical), 'fresh_prediction_sha256': E.sha256(prediction)}
    audit = E.audit_inference(bundle, {s: ROOT / f'resource/data/{s}.json' for s in ['val', 'test']})
    assert audit['status'] == 'verified'
    E.write_json(bundle / 'provenance.json', dict(audit=audit, records=records, source_run=sources[name]['run']))
    return bundle, dict(status='verified', audit=audit, historical_comparison=records)

def evaluate_recipe(name, recipe, predictions, data, partition):
    target = OUT / 'confirmation' / name
    target.mkdir(parents=True, exist_ok=True)
    if recipe['method'] == 'single':
        items = predictions[recipe['sources'][0]]
    else:
        items = fuse_predictions(data['images'], [predictions[k] for k in recipe['sources']], **{k: v for k, v in recipe.items() if k != 'sources'})
    validation = E.validate_prediction_items(ROOT / 'resource/data/val.json', items)
    assert validation['ok'], validation['errors'][:3]
    path = target / 'val.bbox.json'
    path.write_text(json.dumps(items, separators=(',', ':')) + '\n')
    result = dict(spec=recipe, validation=validation, prediction_sha256=E.sha256(path), metrics={})
    for split, ids in [('search', partition['search']['image_ids']), ('confirm', partition['confirm']['image_ids']), ('full', sorted(E.STATE['coco'].imgs))]:
        result['metrics'][split] = E.evaluate(items, ids, target / f'{split}_metrics.json')
    process = subprocess.run([sys.executable, str(ROOT / 'resource/eval.py'), '--gt', str(ROOT / 'resource/data/val.json'),
                              '--pred', str(path), '--per-class'], capture_output=True, text=True, check=True)
    (target / 'course_evaluator.txt').write_text(process.stdout)
    printed = E.re.findall(r'Average Precision.*?=\s+(-?[0-9.]+)', process.stdout)
    assert len(printed) == 6 and all(abs(float(v)-result['metrics']['full'][key]) < 0.000501 for key, v in zip(E.METRICS[:6], printed))
    E.write_json(target / 'result.json', result)
    print('CONFIRMED', name, {key: value['AP'] for key, value in result['metrics'].items()}, flush=True)
    return result

def main():
    E.write_json(OUT / 'final_status.json', {'status': 'waiting_for_inference_and_frozen_recipe'})
    while True:
        state = json.loads((OUT / 'inference_status.json').read_text())
        if state['status'] == 'failed':
            raise RuntimeError(state.get('error'))
        if state['status'] == 'completed' and (OUT / 'frozen.json').exists():
            break
        time.sleep(20)
    E.write_json(OUT / 'final_status.json', {'status': 'auditing_and_evaluating'})
    sources = json.loads((OUT / 'sources.json').read_text())
    frozen = json.loads((OUT / 'frozen.json').read_text())
    partition = json.loads((OUT / 'partition.json').read_text())
    cases = {'single_X1': dict(method='single', sources=['X1']), 'previous_verified': frozen['baseline_verified'],
             'previous_best': frozen['baseline_old'], 'selected': frozen['selected']['spec']}
    required = {name for recipe in cases.values() for name in recipe['sources']}
    bundles = {}
    audits = {}
    for name in sorted(required):
        bundles[name], audits[name] = audit_bundle(name, sources)
    validation_audits = {}
    for name in json.loads((OUT / 'new_sources.json').read_text()):
        directory = OUT / 'fresh' / name / 'val'
        summary = json.loads((directory / 'evaluation/val_inference_summary.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['status'] == 'completed'
        path = directory / 'predictions/val.bbox.json'
        assert E.sha256(path) == summary['prediction_sha256']
        assert E.sha256(ROOT / 'resource/data/val.json') == summary['metadata_sha256']
        historical = Path(sources[name]['predictions']['val'])
        validation_audits[name] = {'checkpoint_sha256': summary['checkpoint_sha256'], 'prediction_sha256': summary['prediction_sha256'],
                                  'value_identical_to_historical': json.loads(path.read_text()) == json.loads(historical.read_text())}
    data = json.loads((ROOT / 'resource/data/val.json').read_text())
    E.STATE['metadata'] = ROOT / 'resource/data/val.json'
    with contextlib.redirect_stdout(io.StringIO()):
        E.STATE['coco'] = COCO(str(E.STATE['metadata']))
    predictions = {name: json.loads((bundle / 'predictions/val.bbox.json').read_text()) for name, bundle in bundles.items()}
    results = {name: evaluate_recipe(name, recipe, predictions, data, partition) for name, recipe in cases.items()}
    accepted = all(results['selected']['metrics'][split]['AP'] >= results['previous_best']['metrics'][split]['AP'] for split in ['search', 'confirm'])
    # A failed confirmation cannot trigger another parameter search.
    selected_name = 'selected' if accepted else 'previous_best'
    recipe = cases[selected_name]
    test_data = json.loads((ROOT / 'resource/data/test.json').read_text())
    test_predictions = [json.loads((bundles[name] / 'predictions/test.bbox.json').read_text()) for name in recipe['sources']]
    fused = fuse_predictions(test_data['images'], test_predictions, **{k: v for k, v in recipe.items() if k != 'sources'})
    selected = OUT / 'selected'
    selected.mkdir(exist_ok=True)
    path = selected / 'test.bbox.json'
    path.write_text(json.dumps(fused, separators=(',', ':')) + '\n')
    validation = export_submission(ROOT / 'resource/data/test.json', path, selected / 'submission.csv')
    with (selected / 'submission.csv').open(newline='') as stream:
        decoded = [p for row in csv.DictReader(stream) for p in json.loads(row['predictions'])]
    assert decoded == fused
    shutil.copyfile(OUT / 'confirmation' / selected_name / 'val.bbox.json', selected / 'val.bbox.json')
    E.write_json(selected / 'fusion.json', recipe)
    E.write_json(selected / 'val_metrics.json', results[selected_name]['metrics']['full'])
    E.write_json(selected / 'submission_validation.json', validation)
    single_rows = json.loads((OUT / 'single_results.json').read_text())
    compact = {'status': 'completed', 'candidates': frozen['candidates'], 'source_count': len(sources),
               'results': results, 'new_candidate_accepted': accepted, 'exported_recipe_name': selected_name,
               'exported_recipe': recipe, 'new_validation_audits': validation_audits,
               'single_metrics': [{'source': r['source'], 'run': r['run'], 'seed': r['seed'], 'full': r['full']} for r in single_rows],
               'submission': dict(path=str(selected / 'submission.csv'), validation=validation, csv_matches_json=True,
                                  sha256=E.sha256(selected / 'submission.csv'), uploaded=False),
               'warning': 'same course validation reused for checkpoint/source/fusion selection; internal confirmation is not independent testing'}
    E.write_json(OUT / 'inference_audit.json', audits)
    E.write_json(OUT / 'summary.json', compact)
    E.write_json(OUT / 'final_status.json', {'status': 'completed', 'selected': selected_name})
    print('COMPLETED', json.dumps({'candidates': frozen['candidates'], 'AP': {k: v['metrics']['full']['AP'] for k, v in results.items()},
                                  'accepted': accepted, 'submission': compact['submission']}), flush=True)

if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        E.write_json(OUT / 'final_status.json', {'status': 'failed', 'error': repr(error)})
        raise
