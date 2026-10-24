"""One-image CPU integration check, independent of the CUDA-only public runner."""
import json
import os
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
os.environ['YOLO_CONFIG_DIR'] = str(root / 'native_settings')
os.environ['MPLCONFIGDIR'] = str(root / 'matplotlib')
os.environ['YOLO_OFFLINE'] = 'true'
from unittest.mock import patch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ego_detection.yolo26 import DEFAULT_YOLO_CONFIG, load_config, prepare_yolo, _predict_worker
from ego_detection.predictions import validate_predictions

source = Path('resource/data').resolve()
subset = root / 'subset'
subset.mkdir(exist_ok=True)
for split in ('train','val','test'):
    coco = json.loads((source / f'{split}.json').read_text())
    if split != 'test':
        # Avoid anomalous labels so this exercise tests native integration only.
        image = next(im for im in coco['images'] if im['file_name'] == json.loads(
            (root / 'real_data/image_map.json').read_text())[next(k for k,v in json.loads(
            (root / 'real_data/image_map.json').read_text()).items() if v['split'] == split)]['source'].split('/images/')[1])
    else:
        image = coco['images'][0]
    images = subset / 'images' / split
    images.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source / 'images' / image['file_name'], images / Path(image['file_name']).name)
    coco['images'] = [image]
    coco['annotations'] = [a for a in coco['annotations'] if a['image_id'] == image['id']]
    (subset / f'{split}.json').write_text(json.dumps(coco))
    if split != 'test':
        label = Path(image['file_name']).with_suffix('.txt')
        (subset / 'labels' / split).mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source / 'labels' / label, subset / 'labels' / label)
shutil.copyfile(source / 'dataset.yaml', subset / 'dataset.yaml')
run = root / 'cpu_native_run'
if not run.exists():
    prepare_yolo(DEFAULT_YOLO_CONFIG,run,1,subset)
params = json.loads((run / 'parameters.json').read_text())
args = dict(params['train'])
args.update(epochs=1,imgsz=64,batch=1,workers=0,amp=False,optimizer='AdamW',warmup_epochs=0,
            mosaic=0,close_mosaic=0,plots=False,device='cpu',project=str(run),name='ultralytics',exist_ok=True)
get_cfg(overrides=args)
model = YOLO('yolo26s.yaml')
# Fonts are irrelevant to this no-plot smoke run; do not fetch them offline.
with patch('ultralytics.data.utils.check_font'):
    model.train(data=params['dataset_yaml'],**args)
for name in ('best','last'):
    assert (run / 'ultralytics/weights' / f'{name}.pt').is_file()
params['predict'].update(imgsz=64,batch=1)
original = YOLO.predict
# Exercise the real adapter on CPU while leaving production device=0 intact.
def cpu_predict(self,**kwargs):
    kwargs['device'] = 'cpu'
    return original(self,**kwargs)
with patch.object(YOLO,'predict',cpu_predict):
    for split in ('val','test'):
        _predict_worker(run,params,split,run/'ultralytics/weights/best.pt')
        result = validate_predictions(subset/f'{split}.json',run/f'predictions/{split}.bbox.json')
        assert result['ok'], result
        print(split,result)
(root / 'cpu_smoke_summary.json').write_text(json.dumps({
    'model':'yolo26s.yaml (random initialization)', 'epochs':1, 'imgsz':64,
    'device':'cpu', 'train_images':1, 'val_images':1, 'test_images':1,
    'best_and_last_created':True, 'prediction_conversion_valid':True,
    'cuda_verified':False},indent=2)+'\n')
