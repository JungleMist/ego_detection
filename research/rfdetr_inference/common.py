import contextlib
import io
import json
import os
from pathlib import Path

from ego_detection.artifacts import file_sha256 as sha, write_json as write, require
from ego_detection.paths import PROJECT_ROOT, relocate
from ego_detection.postprocessing import topk
from ego_detection.ensemble import fuse_predictions
from ego_detection.predictions import validate_prediction_items
from ego_detection.submission import export_submission, validate_submission

ROOT = Path(os.environ.get("EGO_RFDETR_ANALYSIS_DIR",
            PROJECT_ROOT / "outputs/analysis/20261024_130509_rfdetr_inference_optimization"))
ART = ROOT / "artifacts"


def read(path):
    return json.loads(Path(path).read_text())


plan_path = ROOT / "plan.json"
PLAN = relocate(read(plan_path)) if plan_path.exists() else {}


def view_by_id(view_id):
    return next(v for v in PLAN['views'] if v['id']==view_id)
def view_dir(view_id,split): return ART/'fresh'/view_id/split
def audit_view(view_id, split):
    directory = view_dir(view_id, split)
    summary = read(directory / "inference_summary.json")
    view = view_by_id(view_id)
    source = PLAN["sources"][view["source"]]
    require(summary["status"] == "completed", "view is incomplete")
    require(summary["actual_torch_matmul_allow_tf32"] is False, "TF32 matmul mismatch")
    require(summary["actual_torch_cudnn_allow_tf32"] is False, "TF32 cuDNN mismatch")
    for key, path, expected in [
        ("checkpoint_sha256", source["checkpoint"], source["checkpoint_sha256"]),
        ("source_metadata_sha256", source["metadata"], source["source_metadata_sha256"]),
        ("metadata_sha256", PLAN["metadata"][split]["path"], PLAN["metadata"][split]["sha256"]),
        ("prediction_sha256", directory / "predictions.bbox.json", summary["prediction_sha256"]),
    ]:
        require(summary[key] == expected == sha(path), f"{view_id}: {key} mismatch")
    require(summary["predict"] == {k: v for k, v in view.items() if k not in ["id", "source"]},
            f"{view_id}: prediction settings mismatch")
    return summary


def evaluate(pred,ids,output=None,standard=False):
    import numpy as np
    metadata=PLAN['metadata']['val']['path']
    with contextlib.redirect_stdout(io.StringIO()):
        if standard:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        else:
            from faster_coco_eval import COCO,COCOeval_faster as COCOeval
        gt=COCO(metadata)
        chosen=set(ids)
        pred=[dict(p) for p in pred if p['image_id'] in chosen]
        if pred:
            dt=gt.loadRes(pred)
        else:
            dt=COCO()
            dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]}
            dt.createIndex()
        ev=COCOeval(gt,dt,'bbox')
        ev.params.imgIds=sorted(ids)
        ev.params.maxDets=[1,10,100]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        metrics=dict(zip(['AP','AP50','AP75','AP_small','AP_medium','AP_large','AR1','AR10','AR100','AR_small','AR_medium','AR_large'],map(float,ev.stats)))
        metrics['per_class']={}
        for idx,cat in enumerate(ev.params.catIds):
            vals=ev.eval['precision'][:,:,idx,0,-1]
            vals=vals[vals>-1]
            metrics['per_class'][gt.cats[cat]['name']]=float(vals.mean()) if vals.size else None
    if output: write(output,metrics)
    return metrics
