from pathlib import Path
import hashlib, json, shutil
root=Path(__file__).resolve().parents[3]
out=Path(__file__).resolve().parent
config=json.loads((out/'original_experiment_config.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
status=json.loads((out/'remote/inference_status.json').read_text())
assert status['status']=='completed'
audit={}
for model,relative in config['sources'].items():
    original=root/relative
    target=out/'sources'/model
    target.mkdir(parents=True,exist_ok=False)
    for directory in ['predictions','evaluation']: (target/directory).mkdir()
    for name in ['parameters.json','dataset_fingerprint.json']:
        shutil.copyfile(original/name,target/name)
    manifests={}
    for split in ['val','test']:
        remote=out/'remote/inference'/model/split
        manifest=json.loads((remote/'manifest.json').read_text())
        assert manifest['status']=='completed'
        assert manifest['source_files'][str(Path('/home/sujunhang/ego_detection')/relative/'parameters.json')]==sha(target/'parameters.json')
        assert manifest['source_files'][str(Path('/home/sujunhang/ego_detection')/relative/'dataset_fingerprint.json')]==sha(target/'dataset_fingerprint.json')
        summary=json.loads((remote/f'evaluation/{split}_inference_summary.json').read_text())
        prediction=remote/f'predictions/{split}.bbox.json'
        assert summary['prediction_sha256']==sha(prediction)
        assert summary['metadata_sha256']==sha(root/f'resource/data/{split}.json')
        assert summary['checkpoint_sha256']==manifest['checkpoint_sha256']
        assert summary['predict']==json.loads((target/'parameters.json').read_text())['predict']
        shutil.copyfile(prediction,target/f'predictions/{split}.bbox.json')
        shutil.copyfile(remote/f'evaluation/{split}_inference_summary.json',target/f'evaluation/{split}_inference_summary.json')
        manifests[split]=manifest
    assert manifests['val']['checkpoint_sha256']==manifests['test']['checkpoint_sha256']
    audit[model]={'source_run':relative,'inference_manifests':manifests,'historical_prediction_sha256':{split:sha(original/f'predictions/{split}.bbox.json') for split in ['val','test']},'fresh_prediction_sha256':{split:sha(target/f'predictions/{split}.bbox.json') for split in ['val','test']}}
    (target/'manifest.json').write_text(json.dumps({'stage':'fresh_yolo26_inference_bundle','source_run':relative,'inference_manifests':manifests},indent=2)+'\n')
    config['sources'][model]=str(target.relative_to(root))
(out/'fresh_experiment_config.json').write_text(json.dumps(config,indent=2)+'\n')
(out/'fresh_inference_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Fresh source bundles assembled; checkpoint, metadata, prediction and parameter hashes matched.')
