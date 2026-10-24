import argparse
import hashlib
import json
import os
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--accept-platform-model-license',action='store_true')
    parser.add_argument('--seed',type=int,choices=[42],default=42)
    args=parser.parse_args()
    if not args.accept_platform_model_license:
        parser.error('Training is disabled until the user accepts PML-1.0 with a valid Roboflow account.')
    if int(os.environ.get('WORLD_SIZE','0')) != 8:
        parser.error('Launch through launch_8gpu.sh: exactly eight torchrun ranks are required.')
    root=Path(__file__).resolve().parent
    settings=json.loads((root/'settings.json').read_text())
    weights=Path(settings['pretrained']['local_path'])
    if not weights.is_file():
        parser.error('Official pretrained weights are not prepared.')
    if hashlib.md5(weights.read_bytes()).hexdigest()!=settings['pretrained']['official_md5']:
        parser.error('Official pretrained weights MD5 mismatch.')
    training=dict(settings['train'])
    assert training['seed'] == args.seed
    assert training.get('resume') is None
    # The guarded branch is the only place that imports/initializes the licensed model.
    import torch
    from pytorch_lightning import seed_everything
    from rfdetr_plus import RFDETR2XLarge
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    seed_everything(args.seed,workers=True)
    if int(os.environ['RANK'])==0:
        output=Path(training['output_dir'])
        output.mkdir(parents=True,exist_ok=True)
        provenance={
            'license_accepted_by_explicit_launch_flag':True,
            'user_asserts_valid_roboflow_account':True,
            'requested_training':training,'architecture':settings['architecture'],
            'config_changes':json.loads((root/'config_changes.json').read_text()),
            'fresh_from_official_pretrained':True,
            'pretrained_sha256':hashlib.sha256(weights.read_bytes()).hexdigest(),
            'data_manifest':json.loads((Path(settings['deployment_directory'])/'data_manifest.json').read_text()),
            'deployment_preflight':json.loads((Path(settings['deployment_directory'])/'preflight.json').read_text()),
        }
        (output/'launch_manifest.json').write_text(json.dumps(provenance,indent=2))
    model=RFDETR2XLarge(
        accept_platform_model_license=True,
        pretrain_weights=str(weights),
        **settings['architecture']
    )
    from optimizer_audit import install_optimizer_audit
    install_optimizer_audit(root, settings)
    model.train(**training)

if __name__=='__main__':
    main()
