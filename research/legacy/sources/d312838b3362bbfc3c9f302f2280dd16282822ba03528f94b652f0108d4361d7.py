"""Build source records on the server without exporting raw predictions."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'
PREVIOUS = ROOT / 'outputs/analysis/20261022_top3_wbf'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    old = json.loads((PREVIOUS / 'sources.json').read_text())
    new = json.loads((OUT / 'new_sources.json').read_text())
    sources = {}
    for name, row in old.items():
        run = ROOT / row['run']
        if not (run / 'parameters.json').is_file():
            parts = Path(row['run']).parts
            run = ROOT / parts[0] / parts[1] / Path(*parts[1:])
        assert (run / 'parameters.json').is_file(), run
        framework = 'yolo' if name[0] in 'XL' else 'mmdet'
        previous_fresh = PREVIOUS / 'fresh' / name
        paths = {}
        for split in ['val', 'test']:
            existing = previous_fresh / split / f'predictions/{split}.bbox.json'
            paths[split] = str(existing if existing.exists() else run / f'predictions/{split}.bbox.json')
        sources[name] = dict(run=str(run.relative_to(ROOT)), framework=framework, predictions=paths)
    for name, row in new.items():
        run = ROOT / row['run']
        sources[name] = dict(**row, predictions={s: str(run / f'predictions/{s}.bbox.json') for s in ['val', 'test']})
    for name, row in sources.items():
        run = ROOT / row['run']
        parameters = json.loads((run / 'parameters.json').read_text())
        row['parameters'] = parameters
        row['prediction_sha256'] = {s: sha(Path(p)) for s, p in row['predictions'].items()}
        for split in ['val', 'test']:
            summary = PREVIOUS / 'fresh' / name / split / f'evaluation/{split}_inference_summary.json'
            if summary.exists():
                recorded = json.loads(summary.read_text())
                assert recorded['prediction_sha256'] == row['prediction_sha256'][split]
                assert recorded['metadata_sha256'] == sha(ROOT / f'resource/data/{split}.json')
                original_cp = Path(recorded['checkpoint'])
                if not original_cp.exists():
                    original_cp = run / original_cp.name
                assert sha(original_cp) == recorded['checkpoint_sha256']
        if name == 'R3':
            row['coordinates'] = 'original, from prior verified inference with inverse resize'
        else:
            fingerprints = json.loads((run / 'dataset_fingerprint.json').read_text())
            assert fingerprints['val.json'] == sha(ROOT / 'resource/data/val.json'), name
            assert parameters.get('dataset_preprocessing') is None, name
    (OUT / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(json.dumps({'sources': list(sources), 'count': len(sources)}))

if __name__ == '__main__':
    main()
