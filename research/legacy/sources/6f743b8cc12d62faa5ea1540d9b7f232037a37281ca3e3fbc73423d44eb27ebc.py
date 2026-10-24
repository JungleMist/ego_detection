"""Summarize saved results without changing experiment artifacts."""
from pathlib import Path
import csv
import hashlib
import json
import re
import os

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

def read_json(path):
    return json.loads(path.read_text())

runs = []
excluded = []
for param_path in sorted(ROOT.glob('outputs/2026101[89]/*/*/parameters.json')):
    run = param_path.parent
    manifest = read_json(run / 'manifest.json')
    params = read_json(param_path)
    if params.get('dataset_format', 'course') != 'course':
        excluded.append({'run': str(run), 'status': manifest['status'],
                         'reason': 'Different dataset: ' + params['dataset_format'],
                         'course_metrics_present': (run / 'logs/metrics.json').exists()})
        continue
    if manifest['status'] != 'completed':
        excluded.append({'run': str(run), 'status': manifest['status'],
                         'reason': 'No completed training/evaluation artifacts'})
        continue
    config = yaml.safe_load((run / 'config.yaml').read_text())
    for key in ['train', 'predict', 'per_gpu_batch_size', 'model']:
        assert config[key] == params[key], (run.name, key)
    metrics = read_json(run / 'logs/metrics.json')
    evaluation_text = (run / 'evaluation/val_metrics.txt').read_text()
    printed_ap = re.findall(r'Average Precision.*?=\s*([\d.]+)\s*$', evaluation_text, re.MULTILINE)
    assert list(map(float, printed_ap)) == [metrics[key] for key in
        ['bbox_mAP_50_95', 'bbox_AP50', 'bbox_AP75', 'bbox_AP_small', 'bbox_AP_medium', 'bbox_AP_large']]
    args = yaml.safe_load((run / 'ultralytics/args.yaml').read_text())
    inference = read_json(run / 'evaluation/val_inference_summary.json')
    validation = read_json(run / 'evaluation/val_prediction_validation.json')
    assert validation['ok'] and inference['images'] == 1000
    assert inference['predict'] == params['predict']
    assert Path(inference['checkpoint']).name == 'best.pt'
    log = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', (run / 'logs/train.log').read_text())
    optimizer = re.search(r'optimizer: MuSGD\(lr=([\d.]+), momentum=([\d.]+)\)', log)
    assert optimizer is not None
    lr, momentum = map(float, optimizer.groups())
    assert lr == params['train']['lr0'] == args['lr0']
    assert momentum == params['train']['momentum'] == args['momentum']
    assert '80 epochs completed' in log
    assert 'Ultralytics 8.4.165' in log and 'NVIDIA GeForce RTX 3090' in log
    assert params['gpu_count'] == 8 and params['global_batch_size'] == 32
    assert params['p2_enabled'] and params['detection_strides'] == [4, 8, 16, 32]
    with (run / 'ultralytics/results.csv').open() as f:
        rows = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert len(rows) == 80
    key = 'metrics/mAP50-95(B)'
    best = max(rows, key=lambda row: row[key])
    fp = read_json(run / 'dataset_fingerprint.json')
    # Independently check local files corresponding to the recorded fingerprints.
    for name in ['train.json', 'val.json', 'test.json']:
        assert hashlib.sha256((ROOT / 'resource/data' / name).read_bytes()).hexdigest() == fp[name]
    for name in ['yolo26x-p2.yaml', 'derived_data/train.json']:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == fp[name]
    runs.append(dict(id=run.name, path=str(run), lr0=lr, momentum=momentum,
                     metrics=metrics, args=args, fingerprint=fp, params=params,
                     pretrained=read_json(run / 'pretrained_checkpoint.json')['sha256'],
                     environment_lock=hashlib.sha256((run / 'environment-lock.txt').read_bytes()).hexdigest(),
                     native_best=best[key], native_peak_epoch=int(best['epoch']),
                     native_last=rows[-1][key], native_mean_last10=sum(x[key] for x in rows[-10:]) / 10,
                     gain_after60=best[key] - max(x[key] for x in rows if x['epoch'] <= 60),
                     hours=float(re.search(r'80 epochs completed in ([\d.]+) hours', log)[1]),
                     checkpoint_present=any((run / name).is_file() for name in
                         ['checkpoints/best.pt', 'ultralytics/weights/best.pt']), rows=rows))

# Only paths and the two intended search parameters may differ in resolved args.
allowed = {'lr0', 'momentum', 'data', 'model', 'project', 'save_dir'}
for run in runs[1:]:
    differences = {key for key in runs[0]['args'] if runs[0]['args'][key] != run['args'].get(key)}
    assert differences <= allowed, differences
    assert run['args'].keys() == runs[0]['args'].keys()
    assert run['pretrained'] == runs[0]['pretrained']
    assert run['environment_lock'] == runs[0]['environment_lock']
    for name in ['train.json', 'val.json', 'test.json', 'yolo26x-p2.yaml', 'derived_data/train.json']:
        assert run['fingerprint'][name] == runs[0]['fingerprint'][name]
    for key in ['gpu_count', 'per_gpu_batch_size', 'global_batch_size', 'seed', 'p2_enabled']:
        assert run['params'][key] == runs[0]['params'][key]

assert len(runs) == 5, f'Expected five course grid runs, got {len(runs)}; review scope'
serial = [{k: v for k, v in run.items() if k != 'rows'} for run in runs]
(OUT / 'summary.json').write_text(json.dumps({'runs': serial, 'excluded': excluded}, ensure_ascii=False, indent=2) + '\n')
fields = ['run_id', 'lr0', 'momentum', 'AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large',
          'native_best', 'native_peak_epoch', 'native_last', 'native_mean_last10', 'hours', 'checkpoint_present']
metric_keys = ['bbox_mAP_50_95', 'bbox_AP50', 'bbox_AP75', 'bbox_AP_small', 'bbox_AP_medium', 'bbox_AP_large']
with (OUT / 'summary.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(fields)
    for run in runs:
        writer.writerow([run['id'], run['lr0'], run['momentum']] + [run['metrics'][key] for key in metric_keys]
                        + [run[key] for key in fields[9:]])

plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
for ax, metric, title in zip(axes, ['bbox_mAP_50_95', 'bbox_AP75', 'bbox_AP_small'],
                            ['Course AP', 'Course AP75', 'Course AP small']):
    data = np.full((2, 3), np.nan)
    for run in runs:
        data[[0.002, 0.005].index(run['lr0']), [0.937, 0.95, 0.98].index(run['momentum'])] = run['metrics'][metric] * 100
    palette = plt.colormaps['YlGnBu'].copy()
    palette.set_bad('#edf0f3')
    im = ax.imshow(data, cmap=palette, aspect='auto')
    for i in range(2):
        for j in range(3):
            value = data[i, j]
            ax.text(j, i, 'missing' if np.isnan(value) else f'{value:.1f}', ha='center', va='center',
                    color='white' if np.isfinite(value) and value > (np.nanmax(data)+np.nanmin(data))/2 else '#182438', fontsize=14)
    ax.set(xticks=range(3), xticklabels=['0.937', '0.95', '0.98'], yticks=range(2), yticklabels=['0.002', '0.005'],
           xlabel='momentum', ylabel='lr0', title=title)
    fig.colorbar(im, ax=ax, shrink=0.75, label='AP (%)')
fig.suptitle('YOLO26X P2 grid search | 18-19 Oct 2026 | one seed (3407)', fontsize=14)
fig.savefig(OUT / 'grid.png', dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
for run in runs:
    epochs = [row['epoch'] for row in run['rows']]
    values = [row['metrics/mAP50-95(B)'] for row in run['rows']]
    label = f"lr={run['lr0']}, m={run['momentum']}"
    for ax in axes[0]:
        ax.plot(epochs, values, label=label, lw=1.6)
    axes[0, 1].scatter(run['native_peak_epoch'], run['native_best'], s=22)
    for ax, key in zip(axes[1], ['train/box_loss', 'val/box_loss']):
        ax.plot(epochs, [row[key] for row in run['rows']], label=label, lw=1.5)
for ax in axes.flat:
    ax.grid(alpha=0.2)
    ax.set_xlabel('Epoch')
    ax.axvline(75.5, color='#666', linestyle='--', alpha=0.7, lw=1)
axes[0, 0].set(title='Native validation mAP50-95 (full)', ylabel='Native mAP50-95', ylim=(0, 0.92))
axes[0, 1].set(title='Late validation / peak markers', xlim=(40, 80), ylim=(0.865, 0.898), ylabel='Native mAP50-95')
axes[1, 0].set(title='Training box loss', ylabel='Loss', ylim=(0.3, 2.1))
axes[1, 1].set(title='Validation box loss', ylabel='Loss', xlim=(10, 80), ylim=(0.44, 0.85))
axes[0, 0].legend(fontsize=8, loc='lower right')
fig.suptitle('Training curves | dashed line: last 5 epochs without mosaic\nNative mAP is different from course AP', fontsize=13)
fig.savefig(OUT / 'curves.png', dpi=180)
plt.close(fig)
print('Verified five completed runs; wrote summary.json, summary.csv, grid.png, curves.png')
