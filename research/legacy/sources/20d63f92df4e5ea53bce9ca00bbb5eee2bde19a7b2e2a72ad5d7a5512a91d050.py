from pathlib import Path
from datetime import datetime
from collections import Counter
import csv, gc, hashlib, json, re, statistics
from mmengine.config import Config
from ego_detection.data import dataset_fingerprint
from ego_detection.predictions import validate_predictions
from ego_detection.submission import validate_submission
from ego_detection.experiment import evaluate_prediction_file

ROOT = Path.cwd()
QUEUE = ROOT / "outputs/20261020/fixed80_adamw_musgd_comparison"
OUT = Path(__file__).resolve().parent
state = json.loads((QUEUE / "status.json").read_text())
assert state["status"] == "completed"
current_fingerprint = dataset_fingerprint(ROOT / "resource/data")
source_hashes = json.loads((QUEUE / "source_hashes.json").read_text())
checks = {"recorded_training_sources_unchanged": all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == v for p, v in source_hashes.items()),
          "metadata_fingerprints_current": all(current_fingerprint.get(k) == v for k, v in state["dataset_fingerprint"].items() if not k.startswith("derived_data/"))}
results = []
curves = []

def parse_curve(lines):
    rows = []
    for number, line in enumerate(lines, 1):
        match = re.search(r"Epoch\(val\) \[(\d+)\].*coco/bbox_mAP:", line)
        if not match:
            continue
        row = dict(epoch=int(match.group(1)), log_line=number)
        for field in ["bbox_mAP", "bbox_mAP_50", "bbox_mAP_75", "bbox_mAP_s", "bbox_mAP_m", "bbox_mAP_l"]:
            row[field] = float(re.search("coco/" + field + r": ([0-9.]+)", line).group(1))
        rows.append(row)
    return rows

for job in state["jobs"]:
    run = Path(job["run_dir"])
    print("Auditing", job["name"], flush=True)
    manifest = json.loads((run / "manifest.json").read_text())
    params = json.loads((run / "parameters.json").read_text())
    cfg = Config.fromfile(str(run / "config.py"))
    lines = (run / "logs/train.log").read_text().splitlines()
    curve = parse_curve(lines)
    assert [x["epoch"] for x in curve] == list(range(1, 81))
    assert manifest["status"] == "completed"
    assert cfg.train_cfg.max_epochs == 80 and not cfg.resume and cfg.load_from is None
    assert not any(h["type"] == "EarlyStoppingHook" for h in cfg.custom_hooks)
    val_checkpoint = Path(manifest["infer_val_checkpoint"]).resolve()
    test_checkpoint = Path(manifest["infer_test_checkpoint"]).resolve()
    assert val_checkpoint == test_checkpoint == (run / "checkpoints/best.pth").resolve()
    best_epoch = int(re.search(r"epoch_(\d+)\.pth", val_checkpoint.name).group(1))
    assert curve[best_epoch-1]["bbox_mAP"] == max(x["bbox_mAP"] for x in curve)
    assert json.loads((run / "dataset_fingerprint.json").read_text()) == state["dataset_fingerprint"]
    assert hashlib.sha256((run / "derived_data/train.json").read_bytes()).hexdigest() == state["dataset_fingerprint"]["derived_data/train.json"]
    evaluation = OUT / job["name"]
    for name in ("logs", "evaluation"):
        (evaluation / name).mkdir(parents=True, exist_ok=True)
    metrics = evaluate_prediction_file(ROOT / "resource/data/val.json", run / "predictions/val.bbox.json", evaluation)
    assert metrics == job["metrics"] == json.loads((run / "logs/metrics.json").read_text())
    assert metrics["bbox_mAP_50_95"] == curve[best_epoch-1]["bbox_mAP"]
    pv = {split: validate_predictions(ROOT / f"resource/data/{split}.json", run / f"predictions/{split}.bbox.json") for split in ("val", "test")}
    submission = validate_submission(ROOT / "resource/data/test.json", run / "submission.csv")
    assert all(x["ok"] for x in pv.values()) and submission["ok"] and submission["rows"] == 2000
    flattened = []
    with (run / "submission.csv").open() as stream:
        for row in csv.DictReader(stream):
            flattened.extend(json.loads(row["predictions"]))
    predictions = json.loads((run / "predictions/test.bbox.json").read_text())
    canonical = lambda items: Counter(json.dumps(x, sort_keys=True) for x in items)
    assert canonical(flattened) == canonical(predictions)
    submission["exact_prediction_content_match"] = True
    del flattened, predictions
    norms = [float(re.search(r"grad_norm: ([0-9.e+-]+)", line).group(1)) for line in lines if "grad_norm:" in line]
    train_lines = [line for line in lines if "Epoch(train)" in line]
    times = [float(re.search(r"(?<!data_)time: ([0-9.]+)", line).group(1)) for line in train_lines]
    memory = [int(re.search(r"memory: (\d+)", line).group(1)) for line in train_lines]
    import torch
    checkpoint = torch.load(val_checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint["meta"]["epoch"] == best_epoch and checkpoint["meta"]["seed"] == 3407
    del checkpoint
    checkpoint = torch.load(run / "epoch_80.pth", map_location="cpu", weights_only=False)
    assert checkpoint["meta"]["epoch"] == 80
    groups = checkpoint["optimizer"]["param_groups"]
    lrs = sorted({g["lr"] for g in groups})
    muon_groups = sum(bool(g.get("use_muon")) for g in groups)
    expected_lrs = [0.000004, 0.00004] if "adamw" in job["name"] else [0.0001, 0.001]
    assert all(abs(x-y) < 1e-12 for x,y in zip(lrs, expected_lrs)) and len(lrs) == 2
    if "musgd" in job["name"]:
        assert muon_groups > 0 and any(not g["use_muon"] for g in groups)
        assert any("momentum_buffer_SGD" in v for v in checkpoint["optimizer"]["state"].values())
    del checkpoint, groups
    phase = {}
    for name, low, high in [("pre_decay",1,64),("post_decay_mosaic",65,75),("post_close_mosaic",76,80)]:
        rows = [row for row in curve if low <= row["epoch"] <= high]
        top = max(rows, key=lambda row: row["bbox_mAP"])
        phase[name] = dict(best=top["bbox_mAP"], best_epoch=top["epoch"], mean=statistics.mean(row["bbox_mAP"] for row in rows))
    history = None
    if "adamw" in job["name"]:
        previous = (ROOT / "outputs/20261020/deformable_detr_r50_adamw_80e_960p_accum64_es5_aug/202610200851"
                    if job["name"].startswith("deformable") else
                    ROOT / "outputs/20261020/faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug/20261020112651")
        old_curve = parse_curve((previous / "logs/train.log").read_text().splitlines())
        diffs = [dict(epoch=old["epoch"], previous=old["bbox_mAP"], current=curve[old["epoch"]-1]["bbox_mAP"])
                 for old in old_curve if old["bbox_mAP"] != curve[old["epoch"]-1]["bbox_mAP"]]
        oldcfg = Config.fromfile(str(previous / "config.py"))
        matching = {}
        for key in ("model","randomness","train_dataloader","val_dataloader","test_dataloader","optim_wrapper","param_scheduler"):
            x=cfg[key].to_dict() if hasattr(cfg[key], "to_dict") else cfg[key]
            y=oldcfg[key].to_dict() if hasattr(oldcfg[key], "to_dict") else oldcfg[key]
            if key=="train_dataloader":
                x["dataset"].pop("ann_file",None); y["dataset"].pop("ann_file",None)
            matching[key] = x==y
        history = dict(run_dir=str(previous), epochs=len(old_curve), previous_best=max(x["bbox_mAP"] for x in old_curve),
                       mismatched_prefix_epochs=len(diffs), first_differences=diffs[:5], settings_match=matching)
    row = dict(name=job["name"], run_dir=str(run), params=params, metrics=metrics, best_epoch=best_epoch,
               final_epoch_map=curve[-1]["bbox_mAP"], phases=phase, checkpoint=str(val_checkpoint),
               prediction_validation=pv, submission_validation=submission,
               pipeline_hours=(datetime.fromisoformat(job["finished_at"])-datetime.fromisoformat(job["started_at"])).total_seconds()/3600,
               median_train_iteration_seconds=statistics.median(times), max_logged_memory_mb=max(memory),
               grad_norm=dict(log_samples=len(norms), minimum=min(norms), median=statistics.median(norms), maximum=max(norms), above_threshold=sum(x>0.1 for x in norms)),
               final_optimizer_lrs=lrs, muon_groups=muon_groups,
               close_mosaic_log=[dict(line=i,text=v) for i,v in enumerate(lines,1) if "Close Mosaic for" in v],
               muon_log=[v for v in lines if "MMDetectionMuSGD:" in v],
               failure_log=[dict(line=i,text=v) for i,v in enumerate(lines,1) if re.search(r"(?:loss\w*:|grad_norm:)\s*(?:nan|inf)\b|CUDA out of memory|Traceback \(most recent call last\)",v,re.I)],
               historical_comparison=history)
    assert len(row["close_mosaic_log"])==1 and not row["failure_log"]
    results.append(row)
    curves.extend([dict(name=job["name"],**x) for x in curve])
    gc.collect()
    print("PASS",job["name"],"best",best_epoch,metrics["bbox_mAP_50_95"],"phases",phase,flush=True)
assert all(checks.values())
with (OUT/"training_curves.csv").open("w") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(curves[0]));writer.writeheader();writer.writerows(curves)
(OUT/"audit_results.json").write_text(json.dumps(dict(audited_at=datetime.now().astimezone().isoformat(),checks=checks,results=results),indent=2,ensure_ascii=False)+"\n")
print("ALL_AUDITS_PASSED",OUT,flush=True)
