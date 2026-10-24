"""Server-only, hash-backed detection strategy experiments."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/analysis/20261023_strategy_exploration"
PREVIOUS = ROOT / "outputs/analysis/20261023_expanded_wbf"

from ego_detection.artifacts import file_sha256, write_json as write, require
from ego_detection.paths import project_path, relocate
from ego_detection.postprocessing import unflip_xywh, topk, ious, rerank


def read(path):
    return relocate(json.loads(project_path(path, ROOT).read_text()), ROOT)


def sha(path):
    return file_sha256(project_path(path, ROOT))


def checked_hash(path, expected, context):
    if sha(path) != expected:
        raise ValueError(f"{context}: SHA256 mismatch for {path}")


def engine():
    # Maintained implementation is versioned with this runner.
    sys.path.insert(0, str(ROOT / "scripts"))
    import explore_model_ensemble as E
    from ego_detection.ensemble import fuse_predictions
    return E, fuse_predictions

def evaluate(predictions, ids, path):
    E, _ = engine()
    if "coco" not in E.STATE:
        from pycocotools.coco import COCO
        E.STATE["metadata"] = ROOT / "resource/data/val.json"
        with contextlib.redirect_stdout(io.StringIO()):
            E.STATE["coco"] = COCO(str(E.STATE["metadata"]))
    selected = set(ids)
    return E.evaluate([p for p in predictions if p["image_id"] in selected], ids, Path(path))

def fuse(images, components, spec, cap=None):
    _, fn = engine()
    keys = ("weights", "iou_thr", "conf_type", "skip_box_thr", "max_det")
    kwargs = {k: spec[k] for k in keys}
    if cap is not None:
        kwargs["max_det"] = cap
    return fn(images, components, method="wbf", **kwargs)

def checkpoint_for(row):
    if row["framework"] == "yolo":
        return (ROOT / row["run"] / "checkpoints/best.pt").resolve(strict=True)
    for split in ["val", "test"]:
        path = PREVIOUS / "fresh" / row["name"] / split / "manifest.json"
        if path.exists():
            return Path(read(path)["checkpoint"]).resolve(strict=True)
    raise FileNotFoundError("No verified checkpoint for " + row["name"])

def audit_source(name, row, split="val"):
    path = Path(row["predictions"][split])
    summary_path = path.parent.parent / f"evaluation/{split}_inference_summary.json"
    summary = read(summary_path)
    for key in ["checkpoint_sha256", "metadata_sha256", "prediction_sha256", "predict"]:
        if key not in summary:
            raise ValueError(f"missing strict evidence {name}: {key}")
    checkpoint = Path(summary["checkpoint"])
    checked_hash(checkpoint, summary["checkpoint_sha256"], name)
    checked_hash(ROOT / f"resource/data/{split}.json", summary["metadata_sha256"], name)
    checked_hash(path, summary["prediction_sha256"], name)
    return dict(prediction=str(path), summary=str(summary_path), **summary)

def audit_view(directory, split):
    summary = read(Path(directory) / f"evaluation/{split}_inference_summary.json")
    checked_hash(summary["checkpoint"], summary["checkpoint_sha256"], "checkpoint")
    checked_hash(ROOT / f"resource/data/{split}.json", summary["metadata_sha256"], split)
    checked_hash(Path(directory) / f"predictions/{split}.bbox.json", summary["prediction_sha256"], split)
    return summary

def infer_view(name, split, size, flip, conf, cap, output):
    import cv2
    import torch
    from ultralytics import YOLO
    from ego_detection.yolo26 import result_predictions
    from ego_detection.predictions import validate_prediction_items

    output = Path(output)
    done = output / "manifest.json"
    settings = dict(imgsz=int(size), batch=4, conf=float(conf), max_det=int(cap),
                    half=False, rect=True, augment=False, horizontal_flip=bool(flip))
    if done.exists():
        state = read(done)
        if state["status"] == "completed" and state["predict"] == settings:
            audit_view(output, split)
            return
        raise FileExistsError(f"incomplete or mismatched view: {output}")
    output.mkdir(parents=True, exist_ok=False)
    os.environ["YOLO_CONFIG_DIR"] = str(output / "settings")
    os.environ["MPLCONFIGDIR"] = str(output / "mpl")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    torch.set_num_threads(2)
    sources = all_sources()
    row = dict(sources[name], name=name)
    run = ROOT / row["run"]
    params = read(run / "parameters.json")
    checkpoint = checkpoint_for(row)
    metadata = ROOT / f"resource/data/{split}.json"
    data = read(metadata)
    image_info = {im["id"]: im for im in data["images"]}
    source_map = read(run / "image_map.json")
    paths = [(str(project_path(p, ROOT)), entry["image_id"]) for p, entry in source_map.items()
             if entry["split"] == split]
    require(set(i for _, i in paths) == set(image_info), 'validation failed at scripts/strategy_exploration.py:121')
    fingerprints = read(run / "dataset_fingerprint.json")
    require(sha(metadata) == fingerprints[f"{split}.json"], 'validation failed at scripts/strategy_exploration.py:123')
    protected = [run / n for n in ["manifest.json", "parameters.json", "image_map.json",
                                    "category_mapping.json", "dataset_fingerprint.json"]]
    protected += [checkpoint, metadata]
    before = {str(p): sha(p) for p in protected}
    mapping = {int(k): v for k, v in read(run / "category_mapping.json")["to_dataset"].items()}
    state = dict(status="running", source=name, source_run=str(run), split=split,
                 checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                 metadata_sha256=sha(metadata), predict=settings, source_files=before,
                 gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), started_at=time.time())
    write(done, state)
    try:
        model = YOLO(str(checkpoint), task="detect")
        expected = {index: image["name"] for index, image in enumerate(sorted(data["categories"], key=lambda c:c["id"]))}
        actual = dict(enumerate(model.names)) if isinstance(model.names, list) else model.names
        require(actual == expected, (actual, expected))
        predictions = []
        started = time.monotonic()
        for start in range(0, len(paths), 4):
            chunk = paths[start:start+4]
            # Loading paths for unflipped views preserves the historical preprocessing.
            if flip:
                arrays = []
                for path, image_id in chunk:
                    array = cv2.imread(path)
                    require(array is not None and tuple(array.shape[:2]) == (
                        image_info[image_id]["height"], image_info[image_id]["width"]), 'validation failed at scripts/strategy_exploration.py:148')
                    arrays.append(cv2.flip(array, 1))
                inputs = arrays
            else:
                inputs = [p for p, _ in chunk]
            options = {k:v for k,v in settings.items() if k != "horizontal_flip"}
            results = list(model.predict(source=inputs, device=0, stream=True,
                                         save=False, verbose=False, **options))
            require(len(results) == len(chunk), 'validation failed at scripts/strategy_exploration.py:157')
            for result, (_, image_id) in zip(results, chunk):
                items = result_predictions(result, image_id, mapping)
                if flip:
                    items = [dict(p, bbox=unflip_xywh(p["bbox"], image_info[image_id]["width"])) for p in items]
                predictions.extend(items)
            if start % 100 == 0:
                print(name, split, size, flip, start, "/", len(paths), flush=True)
        validation = validate_prediction_items(metadata, predictions)
        require(validation["ok"], validation["errors"][:5])
        pred = output / f"predictions/{split}.bbox.json"
        write(pred, predictions)
        require(all(sha(p) == value for p, value in before.items()), "source changed")
        summary = dict(checkpoint=str(checkpoint), checkpoint_sha256=state["checkpoint_sha256"],
                       metadata_sha256=state["metadata_sha256"], prediction_sha256=sha(pred),
                       predict=settings, images=len(paths), detections=len(predictions),
                       inference_seconds=time.monotonic()-started,
                       versions={"torch":torch.__version__, "ultralytics": __import__("ultralytics").__version__},
                       prediction_format="COCO original-image pixel xywh; flip inverted exactly once")
        write(output / f"evaluation/{split}_inference_summary.json", summary)
        write(output / f"evaluation/{split}_prediction_validation.json", validation)
        state.update(status="completed", finished_at=time.time(), summary=summary)
    except BaseException as error:
        state.update(status="failed", error=repr(error), finished_at=time.time())
        raise
    finally:
        write(done, state)

def infer_mmdet(name, split, threshold, soft, cap, output):
    import copy
    import torch
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules
    from ego_detection.predictions import validate_prediction_items
    output = Path(output)
    settings = dict(framework="mmdetection", score_thr=float(threshold), soft_nms=bool(soft),
                    proposal_cap=1000, final_view_cap=int(cap))
    if (output / "manifest.json").exists():
        require(read(output / "manifest.json")["status"] == "completed", 'validation failed at scripts/strategy_exploration.py:196')
        require(read(output / "manifest.json")["predict"] == settings, 'validation failed at scripts/strategy_exploration.py:197')
        audit_view(output, split)
        return
    output.mkdir(parents=True, exist_ok=False)
    register_all_modules()
    row = dict(all_sources()[name], name=name)
    run = ROOT / row["run"]
    checkpoint = checkpoint_for(row)
    metadata = ROOT / f"resource/data/{split}.json"
    protected = [run/"config.py",run/"parameters.json",run/"manifest.json",checkpoint,metadata]
    before = {str(p):sha(p) for p in protected}
    state = dict(status="running",checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                 metadata_sha256=sha(metadata), source_files=before,predict=settings,started_at=time.time())
    write(output / "manifest.json",state)
    try:
        torch.cuda.set_per_process_memory_fraction(0.85,0)
        cfg = Config.fromfile(str(run/"config.py"))
        cfg.test_dataloader = copy.deepcopy(cfg[f"{split}_dataloader"])
        cfg.test_dataloader.dataset.data_root = str(metadata.parent)+"/"
        cfg.test_dataloader.dataset.ann_file = metadata.name
        cfg.test_dataloader.num_workers = 2
        cfg.test_dataloader.persistent_workers = False
        cfg.model.test_cfg.rcnn.score_thr = threshold
        cfg.model.test_cfg.rcnn.max_per_img = int(cap)
        if soft:
            cfg.model.test_cfg.rcnn.nms = dict(type="soft_nms",iou_threshold=0.5,
                                               min_score=0.001,method="linear")
        cfg.test_evaluator = dict(type="CocoMetric",metric="bbox",format_only=True,
                                 ann_file=str(metadata),outfile_prefix=str(output/"predictions"/split))
        cfg.work_dir = str(output/"work")
        cfg.load_from = str(checkpoint)
        cfg.launcher = "none"
        cfg.resume = False
        cfg.model.backbone.init_cfg = None
        cfg.dump(str(output/"effective_config.py"))
        Runner.from_cfg(cfg).test()
        pred = output/f"predictions/{split}.bbox.json"
        validation = validate_prediction_items(metadata,read(pred))
        require(validation["ok"], validation["errors"][:5])
        require(all(sha(p)==v for p,v in before.items()), 'validation failed at scripts/strategy_exploration.py:236')
        summary = dict(checkpoint=str(checkpoint),checkpoint_sha256=state["checkpoint_sha256"],
                       metadata_sha256=sha(metadata),prediction_sha256=sha(pred),predict=settings,
                       effective_config_sha256=sha(output/"effective_config.py"))
        write(output/f"evaluation/{split}_inference_summary.json",summary)
        state.update(status="completed",finished_at=time.time(),summary=summary)
    except BaseException as error:
        state.update(status="failed",error=repr(error))
        raise
    finally:
        write(output/"manifest.json",state)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["view","mmdet"])
    p.add_argument("--source",required=True)
    p.add_argument("--split",default="val",choices=["val","test"])
    p.add_argument("--size",type=int,default=960)
    p.add_argument("--flip",action="store_true")
    p.add_argument("--conf",type=float,default=0.001)
    p.add_argument("--cap",type=int,default=100)
    p.add_argument("--soft",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.kind=="view":
        infer_view(a.source,a.split,a.size,a.flip,a.conf,a.cap,a.output)
    else:
        infer_mmdet(a.source,a.split,a.conf,a.soft,a.cap,a.output)

def all_sources():
    rows=read(PREVIOUS/"search_sources.json")
    trained=OUT/"trained_sources.json"
    if trained.exists():
        rows.update(read(trained))
    return rows

if __name__=="__main__":
    main()
