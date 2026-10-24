import concurrent.futures,contextlib,hashlib,io,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import explore_model_ensemble as E

def rank(row):
    original=row['run']; d=ROOT/original
    if not (d/'predictions/val.bbox.json').exists():d=OUT/original
    conversions=json.loads((OUT/'coordinate_conversions.json').read_text())
    conversion=next((c for c in conversions if c['source_run']==original),None)
    if conversion:d=Path(conversion['local_source'])
    p=d/'predictions/val.bbox.json'; digest=E.sha256(p)
    target=OUT/'ranking'/digest
    cached=target/'full_metrics.json'
    if cached.exists():m=json.loads(cached.read_text())
    else:
        E.STATE['metadata']=ROOT/'resource/data/val.json'
        from pycocotools.coco import COCO
        with contextlib.redirect_stdout(io.StringIO()):E.STATE['coco']=COCO(str(E.STATE['metadata']))
        if not conversion:
            fp=json.loads((d/'dataset_fingerprint.json').read_text())
            assert fp['val.json']==E.sha256(E.STATE['metadata']),original
            params=json.loads((d/'parameters.json').read_text());assert params.get('dataset_preprocessing') is None,original
        predictions=json.loads(p.read_text())
        validation=E.validate_prediction_items(E.STATE['metadata'],predictions)
        assert validation['ok'],(original,validation['errors'][:3])
        m=E.evaluate(predictions,sorted(E.STATE['coco'].imgs),cached)
        E.write_json(target/'validation.json',validation)
    return dict(**row,local_source=str(d),prediction_sha256=digest,full=m)

def main():
    rows={}
    for location in ['remote','local']:
        for row in json.loads((OUT/f'inventory_{location}.json').read_text()):
            if row['val']:rows[row['run']]=row
    results=[]; rejected=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for f in concurrent.futures.as_completed([pool.submit(rank,r) for r in rows.values()]):
            
            try:
                r=f.result();results.append(r);print(len(results),r['family'],r['full']['AP'],r['run'],flush=True)
            except Exception as e:
                rejected.append(repr(e));print('REJECTED',repr(e),flush=True)
    E.write_json(OUT/'rejected_sources.json',rejected)
    E.write_json(OUT/'all_ranked.json',sorted(results,key=lambda r:-r['full']['AP']))
    top={};excluded=[]
    for family in ['deformable_detr','faster_rcnn','yolo26x','yolo26l']:
        selected=[];hashes=set()
        for row in sorted([r for r in results if r['family']==family],key=lambda r:(-r['full']['AP'],r['run'])):
            if row['prediction_sha256'] in hashes:
                excluded.append(dict(run=row['run'],reason='identical validation predictions'));continue
            hashes.add(row['prediction_sha256']);selected.append(row)
        top[family]=selected[:3]
    E.write_json(OUT/'top3_sources.json',top);E.write_json(OUT/'duplicates.json',excluded)
    print('TOP3',json.dumps({k:[(r['run'],r['full']['AP']) for r in v] for k,v in top.items()},indent=2),flush=True)
if __name__=='__main__':main()
