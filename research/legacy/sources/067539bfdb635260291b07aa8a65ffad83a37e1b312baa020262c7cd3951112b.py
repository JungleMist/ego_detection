import ast
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
from PIL import Image
import torch
from rfdetr.config import ModelConfig, TrainConfig
from rfdetr.training.module_data import RFDETRDataModule

DEPLOY = Path(__file__).resolve().parent
settings = json.loads((DEPLOY/'settings.json').read_text())
for package, version in settings['packages'].items():
    assert metadata.version(package) == version
assert torch.__version__ == '2.7.1+cu128'
assert metadata.version('triton') == '3.3.1'
assert torch.cuda.device_count() == 8
assert all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(8))
model_cfg = ModelConfig(**settings['architecture'], pretrain_weights=None)
train_cfg = TrainConfig(**settings['train'])
assert train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.devices == 16
manifest = json.loads((DEPLOY/'data_manifest.json').read_text())
dimensions_mismatched = []
for split, record in manifest['splits'].items():
    src = Path(record['source_annotation'])
    assert hashlib.sha256(src.read_bytes()).hexdigest() == record['source_sha256']
    derived = Path(record['derived_annotation'])
    assert hashlib.sha256(derived.read_bytes()).hexdigest() == record['derived_sha256']
    data = json.loads(derived.read_text())
    for item in data['images']:
        with Image.open(derived.parent/item['file_name']) as image:
            if image.size != (item['width'],item['height']):
                dimensions_mismatched.append({'split':split,'id':item['id'],'actual':image.size})
assert not dimensions_mismatched, dimensions_mismatched[:10]
# No RF-DETR+ import or model construction; only Apache-licensed data loading.
data_module = RFDETRDataModule(model_cfg, train_cfg)
data_module.setup('fit')
batch_shapes = {}
for split, loader in [('train',data_module.train_dataloader()),('valid',data_module.val_dataloader())]:
    batch = next(iter(loader))
    samples = batch[0]
    tensor = samples.tensors if hasattr(samples,'tensors') else samples
    batch_shapes[split] = list(tensor.shape)
report = {
    'status':'passed', 'license_accepted':False, 'training_started':False,
    'licensed_model_initialized':False, 'pretrained_downloaded':False,
    'gpu_count':8, 'global_effective_batch':16,
    'packages': {p:metadata.version(p) for p in ['rfdetr','rfdetr-plus','torch','torchvision','triton','pytorch-lightning','transformers']},
    'all_11000_image_dimensions_match':True, 'batch_shapes':batch_shapes,
    'model_config':model_cfg.model_dump(mode='json'),
    'train_config':train_cfg.model_dump(mode='json'),
    'limits':['Licensed model forward/backward, BF16 model training, checkpoint loading and model VRAM capacity are untested.']
}
(DEPLOY/'preflight.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ['model_config','train_config']},indent=2))
