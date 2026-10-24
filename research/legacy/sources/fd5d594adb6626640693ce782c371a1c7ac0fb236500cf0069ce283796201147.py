"""Fresh isolated inference, using saved settings and relocated weights."""
import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from ego_detection.predictions import validate_prediction_items

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--split', choices=['val', 'test'], required=True)
    args = parser.parse_args()
    row = json.loads((OUT / 'sources.json').read_text())[args.source]
    run = ROOT / row['run']
    params = json.loads((run / 'parameters.json').read_text())
    dest = OUT / 'fresh' / args.source / args.split
    dest.mkdir(parents=True, exist_ok=False)
    metadata = ROOT / f'resource/data/{args.split}.json'
    fingerprints = json.loads((run / 'dataset_fingerprint.json').read_text())
    assert fingerprints[f'{args.split}.json'] == sha(metadata)
    files = {str(run / n): sha(run / n) for n in ['manifest.json', 'parameters.json', 'dataset_fingerprint.json']}
    if row['framework'] == 'yolo':
        checkpoint = (run / 'checkpoints/best.pt').resolve(strict=True)
        files.update({str(run / n): sha(run / n) for n in ['image_map.json', 'category_mapping.json']})
    else:
        manifest = json.loads((run / 'manifest.json').read_text())
        historical = Path(manifest[f'infer_{args.split}_checkpoint'])
        link = run / 'checkpoints' / historical.name
        checkpoint = link.resolve() if link.exists() else run / Path(os.readlink(link)).name
        if not checkpoint.exists():
            checkpoint = run / historical.name
        assert checkpoint.is_file(), checkpoint
        files[str(run / 'config.py')] = sha(run / 'config.py')
    state = {'status': 'running', 'source': args.source, 'source_run': str(run), 'split': args.split,
             'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
             'metadata_sha256': sha(metadata), 'source_files': files, 'memory_fraction': 0.10,
             'started_at': time.time(), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    write(dest / 'manifest.json', state)
    try:
        torch.cuda.set_per_process_memory_fraction(0.10, 0)
        if row['framework'] == 'yolo':
            from ego_detection.yolo26 import _predict_worker
            os.environ['YOLO_CONFIG_DIR'] = str(dest / 'ultralytics_settings')
            os.environ['MPLCONFIGDIR'] = str(dest / 'matplotlib_cache')
            for n in ['logs', 'predictions', 'evaluation', 'ultralytics_settings', 'matplotlib_cache']:
                (dest / n).mkdir(exist_ok=True)
            _predict_worker(run, params, args.split, checkpoint, output_dir=dest)
            summary = json.loads((dest / f'evaluation/{args.split}_inference_summary.json').read_text())
            assert summary['predict'] == params['predict']
        else:
            from mmengine.config import Config
            from mmengine.runner import Runner
            from mmdet.utils import register_all_modules
            register_all_modules()
            cfg = Config.fromfile(str(run / 'config.py'))
            cfg.test_dataloader = copy.deepcopy(cfg[f'{args.split}_dataloader'])
            cfg.test_dataloader.dataset.data_root = str(metadata.parent) + '/'
            cfg.test_dataloader.dataset.ann_file = metadata.name
            cfg.test_dataloader.num_workers = 2
            cfg.test_dataloader.persistent_workers = False
            cfg.test_evaluator = dict(type='CocoMetric', metric='bbox', format_only=True,
                                      ann_file=str(metadata), outfile_prefix=str(dest / 'predictions' / args.split))
            cfg.work_dir = str(dest / 'work')
            cfg.load_from = str(checkpoint)
            cfg.launcher = 'none'
            cfg.resume = False
            cfg.model.backbone.init_cfg = None
            cfg.dump(str(dest / 'effective_config.py'))
            Runner.from_cfg(cfg).test()
            prediction = dest / f'predictions/{args.split}.bbox.json'
            validation = validate_prediction_items(metadata, json.loads(prediction.read_text()))
            assert validation['ok'], validation['errors'][:3]
            predict = {'framework': 'mmdetection', 'source_config_sha256': files[str(run / 'config.py')],
                       'batch_size': cfg.test_dataloader.batch_size, 'model_test_cfg': cfg.model.get('test_cfg', {}),
                       'preprocessing': params.get('dataset_preprocessing')}
            summary = dict(checkpoint=str(checkpoint), checkpoint_sha256=state['checkpoint_sha256'],
                           metadata_sha256=state['metadata_sha256'], prediction_sha256=sha(prediction), predict=predict)
            write(dest / f'evaluation/{args.split}_inference_summary.json', summary)
            write(dest / f'evaluation/{args.split}_prediction_validation.json', validation)
        assert summary['checkpoint_sha256'] == state['checkpoint_sha256'] == sha(checkpoint)
        assert summary['metadata_sha256'] == state['metadata_sha256'] == sha(metadata)
        assert summary['prediction_sha256'] == sha(dest / f'predictions/{args.split}.bbox.json')
        assert all(sha(Path(p)) == value for p, value in files.items())
        state.update(status='completed', summary=summary, finished_at=time.time(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        write(dest / 'manifest.json', state)

if __name__ == '__main__':
    main()
