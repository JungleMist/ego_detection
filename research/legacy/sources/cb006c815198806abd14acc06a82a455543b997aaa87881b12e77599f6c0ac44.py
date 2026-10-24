import importlib.metadata as metadata
import json
from pathlib import Path
from packaging.requirements import Requirement

root=Path(__file__).resolve().parent
site=root/'.venv/lib/python3.10/site-packages'
errors=[]
checked=[]
# uv's static checker omits packages inherited through our read-only .pth.
# Resolve requirements against the actual running interpreter instead.
distributions=list(metadata.distributions(path=[str(site)]))
for name in ['torch','torchvision']:
    distributions.append(metadata.distribution(name))
for distribution in distributions:
    name=distribution.metadata['Name']
    checked.append(name)
    for text in distribution.requires or []:
        requirement=Requirement(text)
        if requirement.marker and not requirement.marker.evaluate({'extra':''}):
            continue
        try:
            version=metadata.version(requirement.name)
            if requirement.specifier and version not in requirement.specifier:
                errors.append({'package':name,'requires':str(requirement),'installed':version})
        except metadata.PackageNotFoundError:
            errors.append({'package':name,'requires':str(requirement),'installed':None})
result={
    'status':'passed' if not errors else 'failed',
    'packages_checked':len(checked),
    'errors':errors,
    'inherited_cuda_site_packages':str(Path('/home/sujunhang/ego_detection/.venv/lib/python3.10/site-packages')),
    'note':'Checks actual interpreter metadata, including the read-only .pth inheritance. uv pip check does not scan that inherited directory.'
}
(root/'dependency_runtime_check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
assert not errors
