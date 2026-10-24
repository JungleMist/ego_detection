import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
DEPLOY = ROOT / 'outputs/rfdetr2xl_20261023_deploy'
DATASET = DEPLOY / 'dataset'

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {'source': str(ROOT / 'resource/data'), 'dataset': str(DATASET), 'splits': {}}
expected_categories = ['pillow','box','book','bottle','chair','mug','door','shelf','plate','sofa']
for source_split, dest_split in [('train', 'train'), ('val', 'valid')]:
    source = ROOT / 'resource/data' / (source_split + '.json')
    original = json.loads(source.read_text())
    data = copy.deepcopy(original)
    assert sorted(data['categories'], key=lambda c:c['id']) == [
        {'id': i, 'name': name} for i,name in enumerate(expected_categories)
    ]
    images = {item['id']: item for item in data['images']}
    assert len(images) == len(data['images'])
    split_dir = DATASET / dest_split
    split_dir.mkdir(parents=True, exist_ok=True)
    for item in data['images']:
        src = ROOT / 'resource/data/images' / item['file_name']
        assert src.is_file(), str(src)
        dest = split_dir / src.name
        assert not dest.exists() or dest.resolve() == src.resolve()
        if not dest.exists():
            dest.symlink_to(src)
        item['file_name'] = src.name
    retained, dropped, clipped = [], [], []
    ann_ids = set()
    for annotation in data['annotations']:
        assert annotation['id'] not in ann_ids
        ann_ids.add(annotation['id'])
        assert annotation['image_id'] in images
        assert annotation['category_id'] in range(10)
        x,y,w,h = annotation['bbox']
        assert all(math.isfinite(float(v)) for v in [x,y,w,h])
        if source_split == 'train':
            image = images[annotation['image_id']]
            x1,y1 = max(0.,min(float(image['width']),x)),max(0.,min(float(image['height']),y))
            x2,y2 = max(0.,min(float(image['width']),x+w)),max(0.,min(float(image['height']),y+h))
            box = [x1,y1,max(0.,x2-x1),max(0.,y2-y1)]
            if box[2] <= 0 or box[3] <= 0:
                dropped.append(annotation['id'])
                continue
            if any(abs(a-b) > 1e-8 for a,b in zip(box, annotation['bbox'])):
                clipped.append(annotation['id'])
            if x < 0 or y < 0 or x+w > image['width'] or y+h > image['height']:
                annotation['bbox'] = box
                annotation['area'] = box[2]*box[3]
        annotation.setdefault('iscrowd', 0)
        retained.append(annotation)
    data['annotations'] = retained
    data.setdefault('info', {})
    target = split_dir / '_annotations.coco.json'
    target.write_text(json.dumps(data, ensure_ascii=False))
    manifest['splits'][source_split] = {
        'source_annotation': str(source), 'source_sha256': sha256(source),
        'derived_annotation': str(target), 'derived_sha256': sha256(target),
        'images': len(images), 'source_boxes': len(original['annotations']),
        'retained_boxes': len(retained), 'dropped_annotation_ids': dropped,
        'clipped_box_count': len(clipped), 'clipped_annotation_ids': clipped,
        'category_id_to_label': {str(i):i for i in range(10)}
    }
    if source_split == 'val':
        assert data['annotations'] == original['annotations']
manifest['test_split_included'] = False
(DEPLOY/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({split:{k:v for k,v in record.items() if k != 'clipped_annotation_ids'} for split,record in manifest['splits'].items()},indent=2))
