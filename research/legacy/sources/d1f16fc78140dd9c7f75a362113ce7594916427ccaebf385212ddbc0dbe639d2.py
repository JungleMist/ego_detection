"""Prepare and run the matched 10-epoch BCE vs unknown-masked BCE pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = {'status': 'preparing', 'created_at': datetime.now(timezone.utc).isoformat(),
               'validation_protocol': 'Ultralytics AP with per-image known-class filtering; positive images only',
               'epochs': 10, 'global_batch_size': 16, 'nbs': 64, 'effective_batch_after_warmup': 64,
               'note': 'Both arms disable multi-image mixing; this is a new matched pilot, not the first 10 epochs of the old 80e schedule.',
               'arms': {}}
    record = output / 'comparison.json'
    write_json(record, summary)
    env_base = {**os.environ, 'PATH': str(Path.home()/'.local/bin') + ':' + os.environ.get('PATH', ''),
                'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1'}
    processes = []
    handles = []
    try:
        for arm, devices in [('control', '0,1,2,3'), ('masked', '4,5,6,7')]:
            run = output / arm
            config = project / f'configs/experiments/egoobjects/yolo26x_p2_10e_{arm}.yaml'
            arm_record = {'run_dir': str(run), 'config': str(config), 'physical_gpus': devices,
                          'status': 'preparing'}
            summary['arms'][arm] = arm_record
            write_json(record, summary)
            with (output / f'prepare_{arm}.log').open('w') as log:
                subprocess.run([sys.executable, '-m', 'ego_detection', 'prepare-yolo26',
                                '--dataset-format', 'egoobjects-course10', '--data-root', str(args.data_root.resolve()),
                                '--config', str(config), '--run-dir', str(run), '--gpus', '4'],
                               cwd=project, env=env_base, stdout=log, stderr=subprocess.STDOUT, check=True)
            arm_record['status'] = 'prepared'
            write_json(record, summary)
        params = {arm: json.loads((Path(info['run_dir'])/'parameters.json').read_text())
                  for arm, info in summary['arms'].items()}
        for field in ['train', 'predict', 'gpu_count', 'per_gpu_batch_size', 'global_batch_size', 'seed',
                      'model', 'detection_strides', 'p2_enabled']:
            if params['control'][field] != params['masked'][field]:
                raise ValueError(f'unmatched comparison field: {field}')
        fingerprints = {arm: json.loads((Path(info['run_dir'])/'dataset_fingerprint.json').read_text())
                        for arm, info in summary['arms'].items()}
        for field in ['train.json', 'val.json', 'test.json']:
            if fingerprints['control'][field] != fingerprints['masked'][field]:
                raise ValueError(f'unmatched dataset fingerprint: {field}')
        summary['matched_data_sha256'] = {field: fingerprints['control'][field]
                                        for field in ['train.json', 'val.json', 'test.json']}
        summary['source_files_sha256'] = {}
        for relative in ['src/ego_detection/federated_yolo.py', 'src/ego_detection/egoobjects_data.py',
                         'src/ego_detection/yolo26.py', 'scripts/run_egoobjects_federated_comparison.py']:
            path = project / relative
            summary['source_files_sha256'][relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        summary['status'] = 'running'
        for arm, info in summary['arms'].items():
            log = (output/f'{arm}_console.log').open('w')
            handles.append(log)
            command = [sys.executable, '-m', 'ego_detection', 'train-yolo26',
                       '--run-dir', info['run_dir'], '--gpus', '4']
            process = subprocess.Popen(command, cwd=project, env={**env_base, 'CUDA_VISIBLE_DEVICES': info['physical_gpus']},
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append((arm, process))
            info.update(status='running', pid=process.pid, command=command)
        write_json(record, summary)
        while any(process.poll() is None for _, process in processes):
            initializations = {arm: Path(info['run_dir'])/'initialization_state.json'
                               for arm, info in summary['arms'].items()}
            if not summary.get('initialization_matched') and all(p.exists() for p in initializations.values()):
                states = {arm: json.loads(path.read_text())['state_dict_sha256']
                          for arm, path in initializations.items()}
                if len(set(states.values())) != 1:
                    raise ValueError(f'initial model weights differ: {states}')
                summary.update(initialization_matched=True, initial_model_sha256=states['control'])
            for arm, process in processes:
                info = summary['arms'][arm]
                metrics = Path(info['run_dir'])/'ultralytics/results.csv'
                if metrics.exists():
                    try:
                        rows = [{k.strip(): v.strip() for k, v in row.items()}
                                for row in csv.DictReader(metrics.open())]
                        if rows:
                            info['epochs_completed'] = int(rows[-1]['epoch'])
                    except (OSError, ValueError, AttributeError):
                        pass  # the trainer may be in the middle of appending a CSV row
                if process.poll() is not None:
                    info.update(status='finished' if process.returncode == 0 else 'failed', returncode=process.returncode)
            write_json(record, summary)
            time.sleep(20)
        for arm, process in processes:
            info = summary['arms'][arm]
            info['returncode'] = process.returncode
            info['status'] = 'completed' if process.returncode == 0 else 'failed'
            metrics = Path(info['run_dir'])/'ultralytics/results.csv'
            if metrics.exists():
                rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(metrics.open())]
                info['epochs_completed'] = len(rows)
                if rows:
                    best = max(rows, key=lambda row: float(row['metrics/mAP50-95(B)']))
                    info['best_epoch'] = int(best['epoch'])
                    info['best_filtered_mAP50_95'] = float(best['metrics/mAP50-95(B)'])
                    info['last_filtered_mAP50_95'] = float(rows[-1]['metrics/mAP50-95(B)'])
            if info.get('epochs_completed') != 10:
                info['status'] = 'failed'
        summary['status'] = 'completed' if all(a['status']=='completed' for a in summary['arms'].values()) else 'failed'
        summary['finished_at'] = datetime.now(timezone.utc).isoformat()
        if summary['status'] == 'completed':
            summary['masked_minus_control_best_AP'] = (summary['arms']['masked']['best_filtered_mAP50_95']
                                                       - summary['arms']['control']['best_filtered_mAP50_95'])
    except Exception as exc:
        summary.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        for _, process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        raise
    finally:
        write_json(record, summary)
        for handle in handles:
            handle.close()
    print(json.dumps(summary, indent=2))
    return 0 if summary['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
