"""Sequential server exploration. Durable phase artifacts and strict source audits."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import copy
import importlib.metadata
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import strategy_exploration as S

ROOT, OUT, PREVIOUS = S.ROOT, S.OUT, S.PREVIOUS
TRAIN_PYTHON = Path(os.environ.get("EGO_PYTHON", ROOT/".venv/bin/python"))
CONFIG = ROOT/"configs/experiments/inference_sweep/strategy_exploration_20261023.json"
STATE = {}

def identity(spec):
    import hashlib
    return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]

def env():
    return dict(os.environ, OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",NUMBA_NUM_THREADS="1",
                PYTHONPATH=str(ROOT/"src"), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")

def status(phase, state="running", **extra):
    previous=S.read(OUT/"status.json") if (OUT/"status.json").exists() else {}
    if state != "failed":
        previous.pop("error",None)
    previous.update(status=state,phase=phase,updated_at=time.time(),**extra)
    S.write(OUT/"status.json",previous)
    print("STATUS",phase,state,json.dumps(extra,ensure_ascii=False),flush=True)

def prepare():
    if OUT.exists():
        S.require(S.read(OUT/"plan.json")==S.read(CONFIG), "Frozen plan mismatch")
        return
    OUT.mkdir(parents=True)
    shutil.copy2(CONFIG,OUT/"plan.json")
    S.engine()
    from ego_detection.ensemble import split_image_groups
    data=S.read(ROOT/"resource/data/val.json")
    partition=split_image_groups(data["images"],0.6,3407)
    S.require(len(partition["search"]["image_ids"])==563, 'validation failed at scripts/run_strategy_exploration.py:53')
    S.write(OUT/"partition.json",partition)
    protected={str(ROOT/f"resource/data/{split}.json"):S.sha(ROOT/f"resource/data/{split}.json")
               for split in ["train","val","test"]}
    protected.update({str(p):S.sha(p) for p in [CONFIG,ROOT/"scripts/strategy_exploration.py"]})
    S.write(OUT/"provenance.json",dict(
        protected_files=protected,
        baseline_recipe=S.read(PREVIOUS/"selected/fusion.json"),
        baseline_AP=S.read(PREVIOUS/"selected/val_metrics.json")["AP"],
        partition=S.sha(OUT/"partition.json"),
        packages={n:importlib.metadata.version(n) for n in ["numpy","pycocotools","ensemble-boxes"]},
        source_code_sha256={str(p.relative_to(ROOT)):S.sha(p) for p in [
            *sorted((ROOT/"src/ego_detection").glob("*.py")),
            *[ROOT/"scripts"/name for name in ["explore_model_ensemble.py", "strategy_exploration.py",
                                             "run_strategy_exploration.py", "train_strategy_branch.py"]]]},
        caveat="Reused course validation; confirmation is an internal diagnostic, not independent test."
    ))
    status("prepared")

def path_view(name,split,size,flip,conf=0.001,cap=100):
    return OUT/"views"/name/split/f"s{size}_f{int(flip)}_c{conf:g}_k{cap}"

def view_job(name,split,size,flip,conf=0.001,cap=100):
    output=path_view(name,split,size,flip,conf,cap)
    command=[str(TRAIN_PYTHON),"-u",str(ROOT/"scripts/strategy_exploration.py"),"view",
             "--source",name,"--split",split,"--size",str(size),"--conf",str(conf),
             "--cap",str(cap),"--output",str(output)]
    if flip: command.append("--flip")
    return dict(output=str(output),command=command,label=f"{name}_{split}_{size}_{flip}_{conf}_{cap}")

def gpu_inventory():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                                 "--format=csv,noheader,nounits"],text=True)
    return {int(v[0]):dict(memory_mb=int(v[1]),utilization=int(v[2]))
            for line in raw.splitlines() if (v:=line.split(","))}

def gpu_jobs(jobs):
    unique={job["output"]:job for job in jobs}
    pending=[]
    for job in unique.values():
        manifest=Path(job["output"])/"manifest.json"
        if manifest.exists() and S.read(manifest)["status"]=="completed":
            split="test" if "/test/" in job["output"] else "val"
            S.audit_view(job["output"],split)
        else: pending.append(job)
    if not pending:return
    gpus=S.read(CONFIG)["gpu_ids"]
    inventory=gpu_inventory()
    for gpu in gpus:
        if inventory[gpu]["memory_mb"]>500:
            raise RuntimeError(f"GPU {gpu} occupied; preserving other tasks: {inventory[gpu]}")
    S.write(OUT/"gpu_jobs_latest.json",dict(jobs=pending,inventory=inventory,at=time.time()))
    def queue(gpu,queue_jobs):
        for job in queue_jobs:
            log=OUT/"logs"/f"{job['label']}.log"
            log.parent.mkdir(exist_ok=True)
            print("GPU_JOB",gpu,job["label"],flush=True)
            with log.open("w") as stream:
                result=subprocess.run(job["command"],cwd=ROOT,
                     env=dict(env(),CUDA_VISIBLE_DEVICES=str(gpu)),stdout=stream,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{job['label']} failed, see {log}")
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures=[pool.submit(queue,gpu,pending[i::len(gpus)]) for i,gpu in enumerate(gpus)]
        for future in as_completed(futures):future.result()

def candidate_init(inputs,phase):
    STATE.clear()
    STATE["phase"]=phase
    data=S.read(ROOT/"resource/data/val.json")
    ids=S.read(OUT/"partition.json")["search"]["image_ids"]
    keep=set(ids)
    STATE["ids"]=ids
    STATE["images"]=[im for im in data["images"] if im["id"] in keep]
    STATE["predictions"]={n:[p for p in S.read(path) if p["image_id"] in keep]
                           for n,path in inputs.items()}

def apply(spec,images,predictions,complete=False):
    mode=spec.get("mode","wbf")
    if mode=="single":return S.topk(predictions[spec["sources"][0]])
    if mode=="rerank":
        return S.rerank(predictions[spec["pool"]],
                        [predictions[k] for k in spec["sources"]],spec["weights"],
                        spec["power"],spec["floor"])
    return S.fuse(images,[predictions[k] for k in spec["sources"]],spec,
                  cap=100000 if complete else None)

def candidate(spec):
    directory=OUT/STATE["phase"]/"search"/identity(spec)
    cache=directory/"result.json"
    if cache.exists():return S.read(cache)
    started=time.monotonic()
    predictions=apply(spec,STATE["images"],STATE["predictions"])
    metrics=S.evaluate(predictions,STATE["ids"],directory/"metrics.json")
    row=dict(spec=spec,id=identity(spec),search=metrics,seconds=time.monotonic()-started)
    S.write(cache,row)
    return row

def analyze(phase,inputs,specs,baseline):
    directory=OUT/phase
    result_file=directory/"summary.json"
    if result_file.exists():return S.read(result_file)
    directory.mkdir(parents=True,exist_ok=True)
    unique={identity(s):s for s in specs+[baseline]}
    if (directory/"plan.json").exists():
        S.require(S.read(directory/"plan.json")==list(unique.values()), "stage plan changed")
    else:S.write(directory/"plan.json",list(unique.values()))
    S.write(directory/"inputs.json",{n:dict(path=str(p),sha256=S.sha(p)) for n,p in inputs.items()})
    rows=[]
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context("spawn"),
                             initializer=candidate_init,initargs=(inputs,phase)) as pool:
        futures=[pool.submit(candidate,s) for s in unique.values()]
        for future in as_completed(futures):
            row=future.result()
            rows.append(row)
            if len(rows)%6==0 or len(rows)==len(futures):
                print("SEARCH",phase,len(rows),"/",len(futures),
                      "best",max(r["search"]["AP"] for r in rows),flush=True)
    base=next(r for r in rows if r["id"]==identity(baseline))
    proposed=max(rows,key=lambda r:(r["search"]["AP"],r["id"]==base["id"]))
    frozen=dict(baseline=base,proposed=proposed,selection="search AP only; no confirmation retuning")
    if phase == "phase1_single_model_tta":
        frozen["best_non_single"]=max((r for r in rows if r["spec"].get("mode")=="wbf"),key=lambda r:r["search"]["AP"])
    S.write(directory/"frozen.json",frozen)
    data=S.read(ROOT/"resource/data/val.json")
    predictions={n:S.read(path) for n,path in inputs.items()}
    partitions=S.read(OUT/"partition.json")
    for key,row in [("baseline",base),("proposed",proposed)]:
        pred=apply(row["spec"],data["images"],predictions)
        target=directory/key
        S.write(target/"val.bbox.json",pred)
        row["confirm"]=S.evaluate(pred,partitions["confirm"]["image_ids"],target/"confirm.json")
        row["full"]=S.evaluate(pred,[im["id"] for im in data["images"]],target/"full.json")
        row["prediction"]=str(target/"val.bbox.json")
    accepted=(proposed["search"]["AP"]>base["search"]["AP"]+1e-12
              and proposed["confirm"]["AP"]>base["confirm"]["AP"]+1e-12)
    selected=proposed if accepted else base
    summary=dict(phase=phase,status="completed",baseline=base,proposed=proposed,
                 selected=selected,accepted=accepted,candidates=len(rows),
                 boundary="Repeated internal validation confirmation; not independent generalization.")
    S.write(directory/"search_results.json",sorted(rows,key=lambda r:-r["search"]["AP"]))
    S.write(result_file,summary)
    print("RESULT",phase,"accepted",accepted,"baseline",base["full"]["AP"],
          "proposed",proposed["full"]["AP"],"selected",selected["full"]["AP"],flush=True)
    return summary

def tta_spec(views,iou,conf):
    return dict(mode="wbf",sources=views,weights=[1]*len(views),iou_thr=iou,
                conf_type=conf,skip_box_thr=0.001,max_det=100)

def phase1():
    name="phase1_single_model_tta"
    status(name)
    cfg=S.read(CONFIG)["phase1"]
    gpu_jobs([view_job("X1","val",size,flip) for size,flip in itertools.product(cfg["sizes"],cfg["flips"])])
    inputs={f"s{size}_f{int(flip)}":str(path_view("X1","val",size,flip)/"predictions/val.bbox.json")
            for size,flip in itertools.product(cfg["sizes"],cfg["flips"])}
    original=S.read(PREVIOUS/"search_sources.json")["X1"]["predictions"]["val"]
    old=S.read(original)
    new=S.read(inputs["s960_f0"])
    # Stable JSON representation can differ; coordinates and scores must match.
    canonical=lambda x:sorted(x,key=lambda p:(p["image_id"],p["category_id"],*p["bbox"],p["score"]))
    S.require(canonical(old)==canonical(new), "960px identity view differs from frozen baseline")
    S.write(OUT/name/"identity_control.json",dict(value_identical=True,
                 historical_sha256=S.sha(original),fresh_sha256=S.sha(inputs["s960_f0"])))
    sets=dict(scale=["s800_f0","s960_f0","s1152_f0"],
              flip=["s960_f0","s960_f1"],all=list(inputs))
    specs=[tta_spec(views,iou,conf) for views,iou,conf in itertools.product(
           sets.values(),cfg["iou_thresholds"],cfg["conf_types"])]
    baseline=dict(mode="single",sources=["s960_f0"])
    return analyze(name,inputs,specs,baseline)

def resolved_source(name):
    """Apply explicit relocation records; strict audit still validates every file."""
    row=copy.deepcopy(S.all_sources()[name])
    path=OUT/"source_path_overrides.json"
    overrides=S.read(path) if path.exists() else {}
    for split,prediction in overrides.get(name,{}).items():
        if split not in {"val","test"}:
            raise ValueError("source relocation split must be val or test")
        row["predictions"][split]=prediction
    return row

def materialize(definitions,split,label):
    jobs=[]
    for key,d in definitions.items():
        if d["kind"]=="view":
            jobs.append(view_job(d["source"],split,d["size"],d["flip"],d.get("conf",0.001),d.get("cap",100)))
        elif d["kind"]=="tta":
            for view in d["views"]:
                jobs.append(view_job(d["source"],split,view["size"],view["flip"],
                                     view.get("conf",0.001),view.get("cap",100)))
        elif d["kind"]=="mmdet":
            output=OUT/"mmdet"/d["source"]/split/f"c{d['conf']:g}_soft{int(d['soft'])}_k{d['cap']}"
            command=[str(TRAIN_PYTHON),"-u",str(ROOT/"scripts/strategy_exploration.py"),
                "mmdet","--source",d["source"],"--split",split,"--conf",str(d["conf"]),
                "--cap",str(d["cap"]),"--output",str(output)]
            if d["soft"]:command.append("--soft")
            jobs.append(dict(output=str(output),command=command,label=f"{d['source']}_{split}_{identity(d)}"))
    gpu_jobs(jobs)
    data=S.read(ROOT/f"resource/data/{split}.json")
    inputs={}
    evidence={}
    for key,d in definitions.items():
        if d["kind"]=="source":
            row=resolved_source(d["source"])
            summary=S.audit_source(d["source"],row,split)
            inputs[key]=summary["prediction"]
            evidence[key]=summary
        elif d["kind"]=="view":
            directory=path_view(d["source"],split,d["size"],d["flip"],d.get("conf",0.001),d.get("cap",100))
            evidence[key]=S.audit_view(directory,split)
            inputs[key]=str(directory/f"predictions/{split}.bbox.json")
        elif d["kind"]=="mmdet":
            directory=OUT/"mmdet"/d["source"]/split/f"c{d['conf']:g}_soft{int(d['soft'])}_k{d['cap']}"
            evidence[key]=S.audit_view(directory,split)
            inputs[key]=str(directory/f"predictions/{split}.bbox.json")
        elif d["kind"]=="tta":
            view_inputs={}
            for view in d["views"]:
                directory=path_view(d["source"],split,view["size"],view["flip"],
                                    view.get("conf",0.001),view.get("cap",100))
                summary=S.audit_view(directory,split)
                view_inputs[view["key"]]=str(directory/f"predictions/{split}.bbox.json")
            target=OUT/"components"/label/key/split
            pred=apply(d["spec"],data["images"],{k:S.read(p) for k,p in view_inputs.items()})
            S.write(target/f"{split}.bbox.json",pred)
            evidence[key]=dict(kind="derived_tta",definition=d,
                     input_prediction_sha256={k:S.sha(p) for k,p in view_inputs.items()})
            S.write(target/"provenance.json",evidence[key])
            inputs[key]=str(target/f"{split}.bbox.json")
        else:raise ValueError(d)
    S.write(OUT/label/f"{split}_component_provenance.json",evidence)
    return inputs

def view_definition(source,key,conf=0.001,cap=100):
    size,flip=key.split("_")
    return dict(kind="view",source=source,size=int(size[1:]),flip=bool(int(flip[1:])),
                conf=conf,cap=cap)

def phase2():
    phase="phase2_hierarchical_fusion"
    if (OUT/phase/"summary.json").exists():return S.read(OUT/phase/"summary.json")
    status(phase)
    cfg=S.read(CONFIG)["phase2"]
    original=S.read(PREVIOUS/"selected/fusion.json")
    definitions={n:dict(kind="source",source=n) for n in original["sources"]}
    # This recipe was explicitly frozen before phase1 confirmation was inspected.
    tta=S.read(OUT/"phase1_single_model_tta/frozen.json")["best_non_single"]["spec"]
    for name in cfg["tta_sources"]:
        views=[dict(view_definition(name,k),key=k) for k in tta["sources"]]
        definitions[name+"@tta"]=dict(kind="tta",source=name,views=views,spec=tta)
        for k in tta["sources"]:
            definitions[name+"@"+k]=view_definition(name,k)
    inputs=materialize(definitions,"val",phase)
    S.write(OUT/phase/"component_definitions.json",definitions)
    baseline=dict(original,mode="wbf")
    specs=[]
    for replacements,style,iou,conf in itertools.product(
          cfg["replace_sets"],cfg["styles"],cfg["iou_thresholds"],cfg["conf_types"]):
        names,weights=[],[]
        for name,weight in zip(original["sources"],original["weights"]):
            if name not in replacements:
                names.append(name);weights.append(weight)
            elif style=="hierarchical":
                names.append(name+"@tta");weights.append(weight)
            else:
                names.extend(name+"@"+k for k in tta["sources"])
                weights.extend([weight/len(tta["sources"])]*len(tta["sources"]))
        specs.append(dict(baseline,sources=names,weights=weights,iou_thr=iou,conf_type=conf,
                          style=style,replacements=replacements))
    return analyze(phase,inputs,specs,baseline)

def support_components(spec,components):
    yolo,mmdet=[],[]
    catalog=S.all_sources()
    for name in spec["sources"]:
        base=name.split("@")[0]
        items=components[name]
        if catalog[base]["framework"]=="yolo":yolo.extend(items)
        else:mmdet.extend(items)
    return [yolo,mmdet]

def phase3():
    phase="phase3_geometry_reranking"
    if (OUT/phase/"summary.json").exists():return S.read(OUT/phase/"summary.json")
    status(phase)
    p2=S.read(OUT/"phase2_hierarchical_fusion/summary.json")
    recipe=p2["selected"]["spec"]
    records=S.read(OUT/"phase2_hierarchical_fusion/inputs.json")
    predictions={n:S.read(records[n]["path"]) for n in recipe["sources"]}
    data=S.read(ROOT/"resource/data/val.json")
    pool=apply(recipe,data["images"],predictions,complete=True)
    components=support_components(recipe,predictions)
    directory=OUT/phase
    paths=dict(pool=directory/"pool.json",support_yolo=directory/"support_yolo.json",
               support_mmdet=directory/"support_mmdet.json",baseline=Path(p2["selected"]["prediction"]))
    for key,items in zip(["pool","support_yolo","support_mmdet"],[pool,*components]):
        S.write(paths[key],items)
    cfg=S.read(CONFIG)["phase3"]
    specs=[dict(mode="rerank",pool="pool",sources=["support_yolo","support_mmdet"],
                weights=weights,power=power,floor=floor)
           for weights,power,floor in itertools.product(cfg["support_weight_options"],cfg["powers"],cfg["floors"])]
    baseline=dict(mode="single",sources=["baseline"])
    S.write(directory/"support_definition.json",dict(
         definition="Maximum same-category IoU against every component box in each framework group.",
         groups=["all_yolo","all_mmdet"],correlation_warning="Heuristic support, not independent correctness probability.",
         phase2_recipe=recipe,complete_pool_detections=len(pool)))
    return analyze(phase,{k:str(p) for k,p in paths.items()},specs,baseline)

def frozen_context():
    p2=S.read(OUT/"phase2_hierarchical_fusion/summary.json")
    p3=S.read(OUT/"phase3_geometry_reranking/summary.json")
    spec=p2["selected"]["spec"]
    definitions=S.read(OUT/"phase2_hierarchical_fusion/component_definitions.json")
    definitions={n:definitions[n] for n in spec["sources"]}
    rank=p3["selected"]["spec"] if p3["selected"]["spec"].get("mode")=="rerank" else None
    return dict(fusion=spec,definitions=definitions,rerank=rank)

def contextual_predictions(context,inputs,split):
    data=S.read(ROOT/f"resource/data/{split}.json")
    predictions={n:S.read(inputs[n]) for n in context["fusion"]["sources"]}
    pool=apply(context["fusion"],data["images"],predictions,complete=bool(context["rerank"]))
    if context["rerank"]:
        rank=context["rerank"]
        return S.rerank(pool,support_components(context["fusion"],predictions),
                        rank["weights"],rank["power"],rank["floor"])
    return pool

def save_context_candidate(directory,name,context):
    inputs=materialize(context["definitions"],"val",str(directory.relative_to(OUT)/name))
    predictions=contextual_predictions(context,inputs,"val")
    path=directory/name/"val.bbox.json"
    S.write(path,predictions)
    S.write(directory/name/"context.json",context)
    S.write(directory/name/"input_hashes.json",{n:S.sha(p) for n,p in inputs.items()})
    return str(path)

def phase4_inference():
    phase="phase4_candidate_pool"
    if (OUT/phase/"summary.json").exists():return S.read(OUT/phase/"summary.json")
    status(phase)
    context=frozen_context()
    cfg=S.read(CONFIG)["phase4"]
    definitions={}
    contexts={"baseline":copy.deepcopy(context)}
    for candidate in cfg["yolo_candidates"]:
        updated=copy.deepcopy(context)
        for key,d in updated["definitions"].items():
            if d["source"]!="X1":continue
            if d["kind"]=="source":
                updated["definitions"][key]=dict(kind="view",source="X1",size=960,
                                                  flip=False,conf=candidate["conf"],cap=candidate["max_det"])
            elif d["kind"]=="view":
                d.update(conf=candidate["conf"],cap=candidate["max_det"])
            elif d["kind"]=="tta":
                for view in d["views"]:view.update(conf=candidate["conf"],cap=candidate["max_det"])
        contexts[f"yolo_c{candidate['conf']:g}_k{candidate['max_det']}"]=updated
    if cfg["mmdet_source"] in context["definitions"]:
        for threshold,soft,cap in itertools.product(
              cfg["mmdet_thresholds"],cfg["mmdet_soft_nms"],cfg["mmdet_final_caps"]):
            updated=copy.deepcopy(context)
            name=cfg["mmdet_source"]
            updated["definitions"][name]=dict(kind="mmdet",source=name,conf=threshold,soft=soft,cap=cap)
            contexts[f"mmdet_c{threshold:g}_soft{int(soft)}_k{cap}"]=updated
    S.write(OUT/phase/"context_plan.json",contexts)
    inputs={name:save_context_candidate(OUT/phase,name,c) for name,c in contexts.items()}
    specs=[dict(mode="single",sources=[name]) for name in contexts if name!="baseline"]
    result=analyze(phase,inputs,specs,dict(mode="single",sources=["baseline"]))
    selected_key=result["selected"]["spec"]["sources"][0]
    S.write(OUT/phase/"selected_context.json",contexts[selected_key])
    return result

def train_branches():
    phase="phase4_training"
    cfg=S.read(CONFIG)["phase4"]["training"]
    for name in cfg["branches"]:
        manifest=OUT/phase/name/"manifest.json"
        if manifest.exists() and S.read(manifest)["status"]=="completed":
            continue
        inventory=gpu_inventory()
        if any(row["memory_mb"]>500 for row in inventory.values()):
            raise RuntimeError("GPU occupied before matched training; no existing job was interrupted")
        status(phase,branch=name)
        log=OUT/"logs"/f"train_{name}.log"
        with log.open("w") as stream:
            proc=subprocess.run([str(TRAIN_PYTHON),"-u",str(ROOT/"scripts/train_strategy_branch.py"),
                                 "--branch",name],cwd=ROOT,env=dict(env(),PATH="/home/sujunhang/.local/bin:"+os.environ.get("PATH",""),
                                 CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"),stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"training {name} failed: {log}")
    # Every branch receives fresh, matching FP32, single-view course inference.
    definitions={f"train_{name}":dict(kind="view",source=f"train_{name}",size=960,flip=False,
                  conf=0.001,cap=100) for name in cfg["branches"]}
    definitions["original_X1"]=dict(kind="source",source="X1")
    inputs=materialize(definitions,"val",phase)
    specs=[dict(mode="single",sources=[name]) for name in definitions if name!="train_control"]
    result=analyze(phase,inputs,specs,dict(mode="single",sources=["train_control"]))
    # All branches are integrated on search using a predeclared weight grid; each is retained as an ablation.
    return result

def integrate_training():
    phase="phase4_training_integration"
    if (OUT/phase/"summary.json").exists():return S.read(OUT/phase/"summary.json")
    context=S.read(OUT/"phase4_candidate_pool/selected_context.json")
    cfg=S.read(CONFIG)["phase4"]["training"]
    contexts={"baseline":context}
    for name,weight in itertools.product(cfg["branches"],[0.25,0.5,1.0]):
        updated=copy.deepcopy(context)
        key=f"train_{name}"
        updated["fusion"]["sources"]=updated["fusion"]["sources"]+[key]
        updated["fusion"]["weights"]=updated["fusion"]["weights"]+[weight]
        updated["definitions"][key]=dict(kind="view",source=key,size=960,flip=False,conf=0.001,cap=100)
        contexts[f"{key}_w{weight}"]=updated
    S.write(OUT/phase/"context_plan.json",contexts)
    inputs={name:save_context_candidate(OUT/phase,name,c) for name,c in contexts.items()}
    specs=[dict(mode="single",sources=[name]) for name in contexts if name!="baseline"]
    result=analyze(phase,inputs,specs,dict(mode="single",sources=["baseline"]))
    selected_key=result["selected"]["spec"]["sources"][0]
    S.write(OUT/phase/"selected_context.json",contexts[selected_key])
    return result

def final_export():
    phase="final_export"
    context=S.read(OUT/"phase4_training_integration/selected_context.json")
    completed = OUT/"summary.json"
    if completed.exists():
        summary = S.read(completed)
        S.require(summary.get("status") == "completed", "existing final export is incomplete")
        S.require(S.read(OUT/"frozen_final_recipe.json") == context, "completed recipe changed")
        from ego_detection.submission import audit_submission_pair
        audit_submission_pair(ROOT/"resource/data/test.json", OUT/"selected/test.bbox.json",
                              OUT/"selected/submission.csv", summary["submission_sha256"])
        return summary
    status(phase)
    # Final recipe is saved before accessing any new test predictions.
    S.write(OUT/"frozen_final_recipe.json",context)
    val_inputs=materialize(context["definitions"],"val",phase)
    test_inputs=materialize(context["definitions"],"test",phase)
    for name in context["fusion"]["sources"]:
        d=context["definitions"][name]
        if d["kind"]=="source":
            source=resolved_source(d["source"])
            a=S.audit_source(d["source"],source,"val")
            b=S.audit_source(d["source"],source,"test")
            S.require(a["checkpoint_sha256"]==b["checkpoint_sha256"], 'validation failed at scripts/run_strategy_exploration.py:499')
            S.require(a["predict"]==b["predict"], 'validation failed at scripts/run_strategy_exploration.py:500')
        elif d["kind"]=="view":
            a=S.audit_view(path_view(d["source"],"val",d["size"],d["flip"],d["conf"],d["cap"]),"val")
            b=S.audit_view(path_view(d["source"],"test",d["size"],d["flip"],d["conf"],d["cap"]),"test")
            S.require(a["checkpoint_sha256"]==b["checkpoint_sha256"] and a["predict"]==b["predict"], 'validation failed at scripts/run_strategy_exploration.py:504')
        elif d["kind"]=="tta":
            for view in d["views"]:
                a=S.audit_view(path_view(d["source"],"val",view["size"],view["flip"],view["conf"],view["cap"]),"val")
                b=S.audit_view(path_view(d["source"],"test",view["size"],view["flip"],view["conf"],view["cap"]),"test")
                S.require(a["checkpoint_sha256"]==b["checkpoint_sha256"] and a["predict"]==b["predict"], 'validation failed at scripts/run_strategy_exploration.py:509')
        elif d["kind"]=="mmdet":
            summaries=[]
            for split in ["val","test"]:
                directory=OUT/"mmdet"/d["source"]/split/f"c{d['conf']:g}_soft{int(d['soft'])}_k{d['cap']}"
                summaries.append(S.audit_view(directory,split))
            S.require(summaries[0]["checkpoint_sha256"]==summaries[1]["checkpoint_sha256"], 'validation failed at scripts/run_strategy_exploration.py:515')
            S.require(summaries[0]["predict"]==summaries[1]["predict"], 'validation failed at scripts/run_strategy_exploration.py:516')
    val=contextual_predictions(context,val_inputs,"val")
    test=contextual_predictions(context,test_inputs,"test")
    directory=OUT/"selected"
    S.write(directory/"val.bbox.json",val)
    S.write(directory/"test.bbox.json",test)
    S.engine()
    from ego_detection.predictions import validate_prediction_items
    from ego_detection.submission import export_submission,validate_submission
    for split,items in [("val",val),("test",test)]:
        validation=validate_prediction_items(ROOT/f"resource/data/{split}.json",items)
        S.require(validation["ok"], validation)
        S.write(directory/f"{split}_validation.json",validation)
    export_submission(ROOT/"resource/data/test.json",directory/"test.bbox.json",directory/"submission.csv")
    validation=validate_submission(ROOT/"resource/data/test.json",directory/"submission.csv")
    S.require(validation["ok"], validation)
    # Round-trip the public CSV representation against the exact final predictions.
    import csv
    import numpy as np
    by_image={}
    for item in test:
        by_image.setdefault(item["image_id"],[]).append(item)
    expected_ids=[im["id"] for im in S.read(ROOT/"resource/data/test.json")["images"]]
    with (directory/"submission.csv").open(newline="") as f:
        reader=csv.DictReader(f)
        rows=list(reader)
    S.require([int(row["id"]) for row in rows]==expected_ids, 'validation failed at scripts/run_strategy_exploration.py:542')
    for row in rows:
        S.require(json.loads(row["predictions"])==by_image.get(int(row["id"]),[]), 'validation failed at scripts/run_strategy_exploration.py:544')
    S.write(directory/"submission_validation.json",dict(validation,csv_json_equivalent=True,
                 submission_sha256=S.sha(directory/"submission.csv")))
    ids=[im["id"] for im in S.read(ROOT/"resource/data/val.json")["images"]]
    metrics=S.evaluate(val,ids,directory/"val_metrics.json")
    for p,digest in S.read(OUT/"provenance.json")["protected_files"].items():
        S.require(S.sha(p)==digest, f"protected source changed: {p}")
    summary=dict(status="completed",full_validation=metrics,submission=str(directory/"submission.csv"),
                 submission_sha256=S.sha(directory/"submission.csv"),validation=validation,uploaded=False,
                 final_recipe=str(OUT/"frozen_final_recipe.json"),finished_at=time.time())
    S.write(OUT/"summary.json",summary)
    write_report()
    status("completed",state="completed",AP=metrics["AP"])

def write_report():
    phases=["phase1_single_model_tta","phase2_hierarchical_fusion","phase3_geometry_reranking",
            "phase4_candidate_pool","phase4_training","phase4_training_integration"]
    lines=["# 顺序策略探索","",
       "全部代码、配置、推理、训练与产物均在 3090 服务器执行。原始标注和历史运行保留。",
       "搜索/确认沿用固定 group_id 563/437 图；每阶段先冻结再确认。验证集已被多轮使用，不能作为独立泛化评估。",
       "","| 阶段 | 状态 | 基线AP | 候选AP | 确认区是否接受 | 保留AP |",
       "|---|---|---:|---:|---|---:|"]
    for phase in phases:
        path=OUT/phase/"summary.json"
        if path.exists():
            r=S.read(path)
            lines.append(f"| {phase} | completed | {r['baseline']['full']['AP']:.9f} | "
                         f"{r['proposed']['full']['AP']:.9f} | {r['accepted']} | {r['selected']['full']['AP']:.9f} |")
        else:lines.append(f"| {phase} | pending | | | | |")
    lines.extend(["","phase4_training 是从同一课程权重开始的 15 轮匹配继续训练，"
                  "控制组与增强/调度/多尺度分支共享初始化、数据、种子、全局batch和训练预算。",
                  "最终成绩仅指本地课程验证；未上传竞赛。"])
    if (OUT/"summary.json").exists():
        final=S.read(OUT/"summary.json")
        lines.extend(["",f"最终完整验证 AP：{final['full_validation']['AP']:.9f}",
                      f"提交：{final['submission']}",f"SHA256：{final['submission_sha256']}"])
    (OUT/"report.md").write_text("\n".join(lines)+"\n")

def run_all(through):
    if (OUT/"summary.json").exists():
        return final_export()
    prepare()
    try:
        phase1()
        write_report()
        if through>=2:phase2();write_report()
        if through>=3:phase3();write_report()
        if through>=4:
            phase4_inference();write_report()
            train_branches();write_report()
            integrate_training();write_report()
            final_export()
        else:status(f"phase{through}_completed",state="completed")
    except BaseException as error:
        write_report()
        status(S.read(OUT/"status.json").get("phase","unknown"),state="failed",error=repr(error))
        raise

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--through",type=int,choices=range(1,5),default=4)
    run_all(parser.parse_args().through)
