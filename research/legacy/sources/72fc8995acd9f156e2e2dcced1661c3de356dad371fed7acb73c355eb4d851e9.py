import hashlib,json
from pathlib import Path
root=Path.cwd();rows=[]
paths=list(Path('outputs/20261022').glob('*/*/parameters.json'))+list(Path('outputs/20261023').glob('*/*/parameters.json'))
paths += [Path('outputs/20260928/20260928/deformable_detr_r50_tune/202609281936/parameters.json'),Path('outputs/20260929/20260929/faster_rcnn_r101_fpn_giou_50e_adamw_a800_80g/202609290729/parameters.json')]
for p in paths:
 if not p.exists():continue
 d=p.parent;x=json.loads(p.read_text());m=json.loads((d/'manifest.json').read_text()) if (d/'manifest.json').exists() else {}
 rows.append({'run':str(d),'parameters':x,'manifest':m,'files':[str(f.relative_to(d)) for f in d.glob('checkpoints/*')],'predictions':{s:(d/f'predictions/{s}.bbox.json').exists() for s in ['val','test']},'metrics':json.loads((d/'logs/metrics.json').read_text()) if (d/'logs/metrics.json').exists() else None,'config_sha256':hashlib.sha256((d/'config.py').read_bytes()).hexdigest() if (d/'config.py').exists() else None})
print(json.dumps(rows))
