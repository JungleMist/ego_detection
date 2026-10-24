import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

root = Path.home() / 'ego_detection'
out = root / 'outputs/analysis/20261020_annotation_governance'
out.mkdir(parents=True, exist_ok=True)
code = out / 'code'
code.mkdir(exist_ok=True)
with tarfile.open(out / 'code.tar.gz') as archive:
    archive.extractall(code)
run = root / 'outputs/20261013/yolo26x_80e_960p_p2_scale_mosaic/202610131448'
checkpoint = run / 'ultralytics/weights/best.pt'
env = dict(os.environ, PYTHONPATH=str(code / 'src'), OMP_NUM_THREADS='2')
gpus = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                               '--format=csv,noheader,nounits'], text=True)
available = [tuple(map(int, line.split(','))) for line in gpus.strip().splitlines()]
available = [gpu for gpu in available if gpu[1] >= 8000]
if not available:
    raise RuntimeError('No GPU has at least 8000 MiB free; existing jobs are left untouched')
gpu = sorted(available, key=lambda row: (row[2], -row[1], row[0]))[0]
env['CUDA_VISIBLE_DEVICES'] = str(gpu[0])
record = {'physical_gpu': gpu[0], 'free_MiB_before': gpu[1], 'gpu_snapshot': gpus,
          'checkpoint': str(checkpoint), 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          'status': 'validating', 'training_started': False}
(out / 'remote_execution.json').write_text(json.dumps(record, indent=2))
for split in ('val', 'train'):
    target = out / f'infer_{split}'
    command = [sys.executable, '-m', 'ego_detection', 'infer-yolo26', '--run-dir', str(run),
               '--checkpoint', str(checkpoint), '--split', split, '--out-dir', str(target)]
    with (out / f'launcher_{split}.log').open('w') as stream:
        subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if split == 'val':
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        gt = COCO(str(root / 'resource/data/val.json'))
        evaluator = COCOeval(gt, gt.loadRes(str(target / 'predictions/val.bbox.json')), 'bbox')
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
        record['validation_AP'] = float(evaluator.stats[0])
        record['expected_AP'] = 0.879008957
        if abs(record['validation_AP'] - record['expected_AP']) > 0.0005:
            record['status'] = 'validation_mismatch'
            (out / 'remote_execution.json').write_text(json.dumps(record, indent=2))
            raise RuntimeError('Validation replay differs from historical course AP')
        record['status'] = 'inferring_train'
        (out / 'remote_execution.json').write_text(json.dumps(record, indent=2))
record['status'] = 'completed'
(out / 'remote_execution.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
