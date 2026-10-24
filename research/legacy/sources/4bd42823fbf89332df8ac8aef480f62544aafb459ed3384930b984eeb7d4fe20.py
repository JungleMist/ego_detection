"""Local validation-only WBF search for the eight recent detector runs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv, hashlib, importlib.metadata, json, multiprocessing, os, platform, re, shutil, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR",str(OUT/".numba_cache"))
os.environ.setdefault("MPLCONFIGDIR",str(OUT/".matplotlib"))
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT/"scripts"))
import explore_model_ensemble as engine


def main():
    config=json.loads((OUT/"experiment_config.json").read_text())
    output=OUT/"results"
    output.mkdir(exist_ok=False)
    provenance=engine.audit(config)
    data=json.loads((ROOT/config["metadata"]).read_text())
    partition=engine.split_image_groups(data["images"],config["search_fraction"],config["seed"])
    engine.write_json(output/"config.json",config)
    engine.write_json(output/"partition.json",partition)
    engine.write_json(output/"provenance.json",dict(sources=provenance,python=sys.version,platform=platform.platform(),
        packages={name:importlib.metadata.version(name) for name in ["numpy","pycocotools","ensemble-boxes"]},
        source_code_sha256={str(path):engine.sha256(path) for path in [Path(__file__),ROOT/"src/ego_detection/ensemble.py",ROOT/"scripts/explore_model_ensemble.py"]},
        metadata_sha256=engine.sha256(ROOT/config["metadata"])))
    engine.write_json(output/"status.json",dict(status="searching",completed=0,total=296))
    specs=engine.candidates(config)
    assert len(specs)==296
    print("PARTITION",{k:dict(groups=len(v["groups"]),images=len(v["image_ids"])) for k,v in partition.items()},flush=True)
    context=multiprocessing.get_context("spawn")
    results=[]
    try:
        with ProcessPoolExecutor(max_workers=3,mp_context=context,initializer=engine.initialize,initargs=(config,str(output))) as pool:
            futures=[pool.submit(engine.run_candidate,spec) for spec in specs]
            for future in as_completed(futures):
                result=future.result();results.append(result)
                if len(results)%8==0 or len(results)==len(specs):
                    print(f"SEARCH {len(results)}/{len(specs)} {result['spec']['name']} AP={result['search']['AP']:.6f}",flush=True)
                    engine.write_json(output/"status.json",dict(status="searching",completed=len(results),total=len(specs)))
        results.sort(key=lambda r:(-r["search"]["AP"],r["spec"]["name"]))
        engine.write_json(output/"search_results.json",results)
        with (output/"search_results.csv").open("w") as stream:
            writer=csv.writer(stream);writer.writerow(["name","family",*engine.METRICS[:6],"fusion_seconds","detections"])
            for row in results:writer.writerow([row["spec"]["name"],row["spec"]["family"],*[row["search"][key] for key in engine.METRICS[:6]],row["fusion_seconds"],row["detections"]])
        engine.write_json(output/"status.json",dict(status="confirming",completed=len(results),total=len(specs)))
        engine.initialize(config,str(output))
        singles,shortlist,baseline,proposed,accepted=engine.confirm(results,config)
        assert len(singles)==8 and len(shortlist)==16
        for row in singles+shortlist:
            directory=output/"candidates"/row["spec"]["name"]
            command=[sys.executable,str(ROOT/"resource/eval.py"),"--gt",str(ROOT/config["metadata"]),"--pred",str(directory/"val.bbox.json"),"--per-class"]
            process=subprocess.run(command,capture_output=True,text=True,check=True)
            (directory/"course_evaluator.txt").write_text(process.stdout)
            printed=re.findall(r"Average Precision.*?=\s+([0-9.]+)",process.stdout)
            assert len(printed)==6 and all(abs(float(value)-row["full"][key])<=0.000501 for value,key in zip(printed,engine.METRICS[:6]))
        for row in singles:
            saved=json.loads((ROOT/config["sources"][row["spec"]["sources"][0]]/"logs/metrics.json").read_text())
            assert abs(row["full"]["AP"]-saved["bbox_mAP_50_95"])<=.000501
        selected=proposed if accepted else baseline
        directory=output/"selected"
        directory.mkdir()
        shutil.copyfile(output/"candidates"/selected["spec"]["name"]/"val.bbox.json",directory/"val.bbox.json")
        engine.write_json(directory/"fusion.json",selected["spec"])
        engine.write_json(directory/"val_metrics.json",selected["full"])
        perf=[]
        for _ in range(3):
            start=time.monotonic()
            fused=engine.fuse_predictions(data["images"],[engine.STATE["predictions"][s] for s in proposed["spec"]["sources"]],
                **{key:proposed["spec"][key] for key in ["weights","method","iou_thr","skip_box_thr","conf_type","max_det"]})
            perf.append(time.monotonic()-start)
        summary=dict(partition=partition,singles=singles,shortlist=shortlist,baseline=baseline,proposed=proposed,accepted=accepted,
            search_candidates=len(specs),selected=selected["spec"],fusion_only_benchmark_seconds=perf,
            protocol="Validation-only local CPU fusion of saved original-image predictions; no single-model CUDA inference or test export.",
            selection="Select per-pair parameters and global winner on search AP only; freeze before confirm/full evaluation. Source checkpoints already used full validation for selection.")
        engine.write_json(output/"summary.json",summary)
        engine.write_json(output/"status.json",dict(status="completed",completed=len(specs),total=len(specs)))
        print("COMPLETED",json.dumps(dict(baseline=baseline["spec"]["name"],best=proposed["spec"]["name"],accepted=accepted,baseline_full=baseline["full"]["AP"],best_full=proposed["full"]["AP"],benchmark=perf)),flush=True)
    except Exception as error:
        engine.write_json(output/"status.json",dict(status="failed",error=str(error)));raise

if __name__=="__main__":main()
