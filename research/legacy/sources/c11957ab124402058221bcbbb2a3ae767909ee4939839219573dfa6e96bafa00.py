import argparse
import concurrent.futures
import copy
import multiprocessing as mp
import os
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
from common import *

DATA=read(PLAN['metadata']['val']['path'])
PART=read(ROOT/'partition.json')
REG={}
VIEW_CACHE={}
NODE_CACHE={}
RAW_CACHE={}

def baseview(source,size=880,flip=False,precision='fp32',aa=True):
    if source in ['YX','YL']:return source+'_s960_f0_fp32'
    return f'{source}_s{size}_f{int(flip)}_{precision}_aa{int(aa)}'

def prepare():
    for view in PLAN['views']:
        audit_view(view['id'],'val')
        pred=read(view_dir(view['id'],'val')/'predictions.bbox.json')
        VIEW_CACHE[view['id']]=topk(pred,100)
        if view['id']==baseview('R666'): RAW_CACHE[view['id']]=pred

def get(name,split='val',cache=None):
    cache=NODE_CACHE if cache is None else cache
    if name.startswith('@'):
        ident=name[1:]
        if split=='val':return VIEW_CACHE[ident]
        if name not in cache:
            audit_view(ident,split)
            cache[name]=topk(read(view_dir(ident,split)/'predictions.bbox.json'),100)
        return cache[name]
    if name in cache:return cache[name]
    spec=REG[name]
    if split=='val' and (ART/'candidates'/name/'predictions.bbox.json').exists():
        cache[name]=read(ART/'candidates'/name/'predictions.bbox.json');return cache[name]
    kind=spec['kind']
    if kind=='single':result=get('@'+spec['view'],split,cache)
    elif kind=='fusion':result=fusion(spec,split,cache)
    elif kind in ['hard_nms','soft_nms']:
        if split=='val':raw=RAW_CACHE[spec['view']]
        else:raw=read(view_dir(spec['view'],split)/'predictions.bbox.json')
        result=suppress(raw,spec)
    elif kind=='geometry':
        parent=REG[spec['input']]
        pool=fusion(parent,split,cache,cap=1000000)
        components=[get(child,split,cache) for child in parent['sources']]
        result=rerank(pool,components,parent['weights'],spec['power'])
    else:raise ValueError(kind)
    cache[name]=result
    return result

def fusion(spec,split,cache,cap=100):
    meta=read(PLAN['metadata'][split]['path'])
    return fuse_predictions(meta['images'],[get(s,split,cache) for s in spec['sources']],
        weights=spec['weights'],method='wbf',iou_thr=spec['iou'],skip_box_thr=0.001,
        conf_type=spec['conf'],max_det=cap)

def boxious(box,others):
    box=np.asarray(box,dtype=np.float64); others=np.asarray(others,dtype=np.float64)
    lo=np.maximum(box[:2],others[:,:2]); hi=np.minimum(box[:2]+box[2:],others[:,:2]+others[:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=1)
    union=box[2:].prod()+others[:,2:].prod(axis=1)-inter
    return np.divide(inter,union,out=np.zeros_like(inter),where=union>0)

def suppress(pred,spec):
    groups=defaultdict(list)
    for p in pred:groups[p['image_id'],p['category_id']].append(p)
    result=[]
    for entries in groups.values():
        boxes=[p['bbox'] for p in entries]; scores=np.array([p['score'] for p in entries],dtype=np.float64)
        alive=np.arange(len(entries))
        while len(alive):
            best=int(alive[np.argmax(scores[alive])])
            score=float(scores[best])
            if score<0.0001:break
            result.append(dict(entries[best],score=score))
            alive=alive[alive!=best]
            if not len(alive):break
            iou=boxious(boxes[best],[boxes[i] for i in alive])
            if spec['kind']=='hard_nms':alive=alive[iou<=spec['iou']]
            elif spec['mode']=='gaussian':scores[alive]*=np.exp(-(iou*iou)/spec['sigma'])
            else:scores[alive]*=np.where(iou>spec['iou'],1-iou,1)
    return topk(result,100)

def rerank(pred,components,weights,power):
    indexes=[]
    for component in components:
        groups=defaultdict(list)
        for p in component:groups[p['image_id'],p['category_id']].append(p['bbox'])
        indexes.append(groups)
    result=[]
    for p in pred:
        key=p['image_id'],p['category_id']
        supports=[]
        for index in indexes:
            boxes=index.get(key,[])
            supports.append(float(boxious(p['bbox'],boxes).max(initial=0)) if boxes else 0.)
        q=sum(w*u for w,u in zip(weights,supports))/sum(weights)
        result.append(dict(p,score=float(p['score']*max(0.,min(1.,q))**power)))
    return topk(result,100)

def add(spec):
    assert spec['name'] not in REG
    REG[spec['name']]=spec
    return spec

def fusion_specs(family,label,sources,weights,**extra):
    specs=[]
    for iou in [0.75,0.9]:
        for conf in ['max','box_and_model_avg']:
            specs.append(add(dict(name=f'{label}_i{iou:g}_{conf}',kind='fusion',family=family,
                sources=sources,weights=weights,iou=iou,conf=conf,**extra)))
    return specs

def evaluate_candidate(spec):
    started=time.monotonic();directory=ART/'candidates'/spec['name']
    result_path=directory/'result.json'
    if result_path.exists():
        old=read(result_path);assert old['spec']==spec
        return old
    pred=get(spec['name'])
    validation=validate_prediction_items(Path(PLAN['metadata']['val']['path']),pred)
    assert validation['ok'],validation['errors'][:3]
    write(directory/'spec.json',spec)
    write(directory/'predictions.bbox.json',pred,compact=True)
    result={'spec':spec,'search':evaluate(pred,PART['search']['image_ids']),
        'prediction_sha256':sha(directory/'predictions.bbox.json'),'detections':len(pred),
        'analysis_seconds':time.monotonic()-started}
    write(result_path,result)
    return result

def batch(specs,stage):
    print('SEARCH_STAGE',stage,'candidates',len(specs),flush=True)
    write(ROOT/'search_registry.json',REG)
    rows=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('fork')) as pool:
        futures=[pool.submit(evaluate_candidate,s) for s in specs]
        for future in concurrent.futures.as_completed(futures):
            row=future.result();rows.append(row)
            print('SEARCH',row['spec']['name'],row['search']['AP'],flush=True)
    rows.sort(key=lambda r:r['search']['AP'],reverse=True)
    write(ART/f'stage_{stage}_results.json',rows)
    return rows

def phase_search():
    prepare()
    results=[]
    singles=[]
    for view in PLAN['views']:
        if view['flip']:continue
        spec=add({'name':'single_'+view['id'],'kind':'single','family':'single','view':view['id'],'scope':'yolo' if view['source'] in ['YX','YL'] else 'rf'})
        singles.append(spec)
    stage0=list(singles)
    for iou in [0.5,0.7,0.9]:
        stage0.append(add({'name':f'nms_{iou:g}','kind':'hard_nms','family':'hard_nms','view':baseview('R666'),'iou':iou,'scope':'rf'}))
    for sigma in [0.3,0.5,0.7]:
        stage0.append(add({'name':f'soft_gaussian_{sigma:g}','kind':'soft_nms','family':'soft_nms','view':baseview('R666'),'mode':'gaussian','sigma':sigma,'scope':'rf'}))
    for iou in [0.5,0.7]:
        stage0.append(add({'name':f'soft_linear_{iou:g}','kind':'soft_nms','family':'soft_nms','view':baseview('R666'),'mode':'linear','iou':iou,'scope':'rf'}))
    results+=batch(stage0,'0_single_nms')
    specs=[]
    for seed in ['R666','R42','R888']:
        for label,sizes in [('flip880',[880]),('multi3',[800,880,960]),('multi4',[800,880,960,1040])]:
            views=['@'+baseview(seed,size,flip) for size in sizes for flip in [False,True]]
            specs+=fusion_specs('tta',f'tta_{seed}_{label}',views,[1]*len(views),seed=seed,scope='rf')
    combos=[(['R666','R42'],[1,1]),(['R666','R888'],[1,1]),(['R42','R888'],[1,1]),(['R666','R42','R888'],[1,1,1]),(['R666','R42','R888'],[2,1,1])]
    for idx,(names,weights) in enumerate(combos):
        specs+=fusion_specs('ensemble_native',f'ensemble_native_{idx}',['@'+baseview(n) for n in names],weights,scope='rf')
    results+=batch(specs,'1_tta_native_ensemble')
    best_tta={seed:max([r for r in results if r['spec'].get('family')=='tta' and r['spec'].get('seed')==seed],key=lambda r:r['search']['AP'])['spec']['name'] for seed in ['R666','R42','R888']}
    specs=[]
    for idx,(names,weights) in enumerate(combos):
        specs+=fusion_specs('ensemble_tta',f'ensemble_tta_{idx}',[best_tta[n] for n in names],weights,scope='rf')
    results+=batch(specs,'2_tta_ensemble')
    best_rf=max([r for r in results if r['spec'].get('scope')=='rf'],key=lambda r:r['search']['AP'])
    write(ROOT/'search_stage_freeze.json',{'best_tta':best_tta,'best_rf':best_rf['spec'],'rule':'Selected only on predeclared search partition.'})
    specs=[]
    for labels in [['YX'],['YL'],['YX','YL']]:
        for weight in [0.25,0.5,1.0]:
            specs+=fusion_specs('cross_architecture','cross_'+'_'.join(labels)+f'_w{weight:g}',
                [best_rf['spec']['name']]+['@'+baseview(label) for label in labels],
                [1]+[weight]*len(labels),scope='cross')
    results+=batch(specs,'3_cross_architecture')
    best_fusion=max([r for r in results if r['spec']['kind']=='fusion'],key=lambda r:r['search']['AP'])
    specs=[add({'name':f'geometry_power_{power:g}','kind':'geometry','family':'geometry','input':best_fusion['spec']['name'],'power':power,'scope':'cross'}) for power in [0.25,0.5]]
    results+=batch(specs,'4_geometry')
    baseline=max([r for r in results if r['spec']['family']=='single'],key=lambda r:r['search']['AP'])
    proposal=max(results,key=lambda r:r['search']['AP'])
    families={}
    for row in results:
        family=row['spec']['family']
        if family not in families or row['search']['AP']>families[family]['search']['AP']:
            families[family]=row
    freeze={'baseline':baseline['spec'],'proposal':proposal['spec'],'family_winners':{k:v['spec'] for k,v in families.items()},
        'registry_sha256':sha(ROOT/'search_registry.json'),'selection':'All chosen on search only; frozen before confirmation.','candidate_count':len(results)}
    write(ROOT/'search_registry.json',REG);freeze['registry_sha256']=sha(ROOT/'search_registry.json')
    write(ROOT/'frozen_shortlist.json',freeze)
    write(ART/'all_search_results.json',sorted(results,key=lambda r:r['search']['AP'],reverse=True))
    print('FROZEN',json.dumps(freeze),flush=True)

def phase_confirm():
    REG.update(read(ROOT/'search_registry.json'))
    prepare()
    freeze=read(ROOT/'frozen_shortlist.json')
    assert freeze['registry_sha256']==sha(ROOT/'search_registry.json')
    names=set(s['name'] for s in freeze['family_winners'].values())|{freeze['baseline']['name'],freeze['proposal']['name']}
    # Full single-view comparisons are diagnostic after all recipe selection has been frozen.
    names.update(s['name'] for s in REG.values() if s['family']=='single')
    rows={}
    all_ids=[i['id'] for i in DATA['images']]
    for name in sorted(names):
        row=read(ART/'candidates'/name/'result.json')
        pred=get(name)
        row['confirm']=evaluate(pred,PART['confirm']['image_ids'])
        row['full']=evaluate(pred,all_ids)
        write(ART/'candidates'/name/'result.json',row)
        rows[name]=row
        print('CONFIRM',name,row['confirm']['AP'],row['full']['AP'],flush=True)
    baseline=rows[freeze['baseline']['name']];proposal=rows[freeze['proposal']['name']]
    accepted=proposal['search']['AP']>baseline['search']['AP'] and proposal['confirm']['AP']>baseline['confirm']['AP']
    selected=proposal if accepted else baseline
    for name in {baseline['spec']['name'],selected['spec']['name']}:
        pred=get(name)
        standard=evaluate(pred,all_ids,standard=True)
        fast=rows[name]['full']
        assert max(abs(standard[k]-fast[k]) for k in ['AP','AP50','AP75'])<1e-6,(name,standard,fast)
        write(ART/'candidates'/name/'standard_coco_metrics.json',standard)
    selected_pred=get(selected['spec']['name'])
    write(ART/'selected'/'val.bbox.json',selected_pred,compact=True)
    decision={'status':'selection_completed','accepted':accepted,'baseline':baseline,'proposal':proposal,'selected':selected,
        'family_results':{family:rows[spec['name']] for family,spec in freeze['family_winners'].items()},
        'confirmed_rows':rows,'registry':REG,'freeze_sha256':sha(ROOT/'frozen_shortlist.json'),
        'no_confirmation_retuning':True,'no_test_used_for_selection':True}
    write(ROOT/'selection.json',decision)
    print('SELECTED',selected['spec']['name'],'AP',selected['full']['AP'],'accepted',accepted,flush=True)

def used_views(name,registry):
    s=registry[name]
    if s['kind']=='single' or s['kind'] in ['hard_nms','soft_nms']:return {s['view']}
    if s['kind']=='geometry':return used_views(s['input'],registry)
    result=set()
    for child in s['sources']:
        result|={child[1:]} if child.startswith('@') else used_views(child,registry)
    return result

def export_selected():
    decision=read(ROOT/'selection.json');REG.update(decision['registry'])
    selected=decision['selected']['spec']
    views=used_views(selected['name'],REG)
    provenance={}
    for ident in sorted(views):
        val=audit_view(ident,'val');test=audit_view(ident,'test')
        assert val['checkpoint_sha256']==test['checkpoint_sha256'] and val['predict']==test['predict']
        provenance[ident]={'val':val,'test':test}
    predictions=get(selected['name'],'test',cache={})
    validation=validate_prediction_items(Path(PLAN['metadata']['test']['path']),predictions)
    assert validation['ok'],validation['errors'][:3]
    out=ART/'selected'
    write(out/'test.bbox.json',predictions,compact=True)
    submission=export_submission(Path(PLAN['metadata']['test']['path']),out/'test.bbox.json',out/'submission.csv')
    assert submission['ok'],submission
    rows=list(__import__('csv').DictReader((out/'submission.csv').open()))
    flat=[p for row in rows for p in json.loads(row['predictions'])]
    expected=topk(predictions,100)
    assert len(rows)==2000 and len(flat)==len(expected)
    assert sorted(json.dumps(p,sort_keys=True) for p in flat)==sorted(json.dumps(p,sort_keys=True) for p in expected)
    write(out/'source_provenance.json',provenance)
    summary={'status':'completed','selected':decision['selected'],'baseline':decision['baseline'],'accepted':decision['accepted'],
        'family_results':decision['family_results'],'candidate_count':read(ROOT/'frozen_shortlist.json')['candidate_count'],
        'test_views':sorted(views),'submission_validation':submission,
        'files':{name:{'path':str(out/name),'sha256':sha(out/name)} for name in ['val.bbox.json','test.bbox.json','submission.csv','source_provenance.json']},
        'uploaded':False,'evidence_boundaries':PLAN['boundaries']}
    write(ROOT/'summary.json',summary)
    write(ROOT/'status.json',{'status':'completed','phase':'finished','summary':str(ROOT/'summary.json'),'submission':str(out/'submission.csv')})
    print('EXPORT_COMPLETED',json.dumps({'views':len(views),'rows':len(rows),'detections':len(flat),'AP':decision['selected']['full']['AP']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['search','confirm','export','test_views']);a=p.parse_args()
    if a.phase=='search':phase_search()
    elif a.phase=='confirm':phase_confirm()
    elif a.phase=='export':export_selected()
    else:
        d=read(ROOT/'selection.json');print(','.join(sorted(used_views(d['selected']['spec']['name'],d['registry']))))
