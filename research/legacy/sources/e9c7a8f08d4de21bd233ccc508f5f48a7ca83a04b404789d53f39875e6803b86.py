import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import urllib.error

parser=argparse.ArgumentParser()
parser.add_argument('--accept-platform-model-license',action='store_true')
args=parser.parse_args()
if not args.accept_platform_model_license:
    parser.error('Requires the user to accept PML-1.0 and hold a valid Roboflow account.')
root=Path(__file__).resolve().parent
config=json.loads((root/'settings.json').read_text())['pretrained']
folder=root/'weights'
folder.mkdir(exist_ok=True)
target=folder/config['filename']
if not target.exists():
    temporary=target.with_suffix('.download')
    canonical=config['url']
    alternatives=[canonical,canonical.replace('https://storage.googleapis.com/rfdetr/','https://rfdetr.storage.googleapis.com/')]
    response=None
    for download_url in alternatives:
        try:
            response=urllib.request.urlopen(download_url,timeout=120)
            break
        except urllib.error.URLError as exc:
            print(f'Download endpoint failed: {download_url}: {exc}',flush=True)
    if response is None:
        raise RuntimeError('Official download endpoints unavailable.')
    downloaded=0
    with response, temporary.open('wb') as output:
        while chunk:=response.read(8*1024*1024):
            output.write(chunk)
            downloaded+=len(chunk)
            print(f'Downloaded {downloaded}/{response.headers.get("Content-Length","?")} bytes',flush=True)
    (root/'download_endpoint.json').write_text(json.dumps({'canonical_url':canonical,'download_url':download_url},indent=2))
    assert hashlib.md5(temporary.read_bytes()).hexdigest()==config['official_md5'], 'Weight MD5 mismatch'
    os.replace(temporary,target)
assert hashlib.md5(target.read_bytes()).hexdigest()==config['official_md5']
(root/'weights_manifest.json').write_text(json.dumps({
    'path':str(target),'url':config['url'],
    'md5':config['official_md5'],'sha256':hashlib.sha256(target.read_bytes()).hexdigest()
},indent=2))
print(target)
