"""Matched 15-epoch continuation branches; no source-run or annotation mutations."""
import argparse
import copy
import os
from pathlib import Path
import sys
import time
import yaml
import strategy_exploration as S

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--branch",required=True)
    args=parser.parse_args()
    cfg=S.read(S.OUT/"plan.json")["phase4"]["training"]
    S.require(args.branch in cfg["branches"], 'validation failed at scripts/train_strategy_branch.py:16')
    row=S.read(S.PREVIOUS/"search_sources.json")["X1"]
    source=S.ROOT/row["run"]
    params=S.read(source/"parameters.json")
    checkpoint=(source/"checkpoints/best.pt").resolve(strict=True)
    directory=S.OUT/"phase4_training"/args.branch
    if (directory/"manifest.json").exists():
        raise FileExistsError(directory)
    directory.mkdir(parents=True,exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"]=str(directory/"settings")
    os.environ["MPLCONFIGDIR"]=str(directory/"mpl")
    protected={str(p):S.sha(p) for p in [checkpoint,source/"manifest.json",source/"parameters.json",
                     *[S.ROOT/f"resource/data/{n}.json" for n in ["train","val","test"]]]}
    train=copy.deepcopy(params["train"])
    train.update(epochs=cfg["epochs"],patience=cfg["patience"],seed=cfg["seed"],
                 optimizer=cfg["optimizer"],lr0=cfg["lr0"],momentum=cfg["momentum"],
                 warmup_epochs=cfg["warmup_epochs"],nbs=cfg["nbs"],imgsz=cfg["imgsz"],
                 multi_scale=0.0,cos_lr=False,save_period=5)
    train.update(cfg["branches"][args.branch])
    specification=dict(model=str(checkpoint),per_gpu_batch_size=4,train=train,
                       predict=dict(imgsz=960,batch=4,conf=0.001,max_det=100))
    config=S.ROOT/"configs/experiments/strategy_enhance"/f"continue15_{args.branch}.yaml"
    config.parent.mkdir(parents=True,exist_ok=True)
    if config.exists():
        from ego_detection.yolo26 import _load_config_document
        from ego_detection.paths import relocate
        if relocate(_load_config_document(config), S.ROOT) != specification:
            raise ValueError(f"continuation configuration differs from the frozen branch: {config}")
    else:config.write_text(yaml.safe_dump(specification,sort_keys=False))
    state=dict(status="running",branch=args.branch,source_run=str(source),
               initialization_checkpoint_sha256=S.sha(checkpoint),protected_files=protected,
               config=str(config),config_sha256=S.sha(config),started_at=time.time())
    S.write(directory/"manifest.json",state)
    try:
        sys.path.insert(0,str(S.ROOT/"src"))
        from ego_detection.yolo26 import prepare_yolo,train_yolo
        run=directory/"run"
        prepare_yolo(config,run,8,S.ROOT/"resource/data")
        # prepare_yolo must inherit the same class mapping and data.
        current=S.read(run/"parameters.json")
        S.require(current["global_batch_size"]==32, 'validation failed at scripts/train_strategy_branch.py:56')
        S.require(current["seed"]==2077 and current["train"]["patience"]==0, 'validation failed at scripts/train_strategy_branch.py:57')
        best=train_yolo(run,8)
        S.require(all(S.sha(path)==value for path,value in protected.items()), 'validation failed at scripts/train_strategy_branch.py:59')
        records=S.read(S.OUT/"trained_sources.json") if (S.OUT/"trained_sources.json").exists() else {}
        key="train_"+args.branch
        records[key]=dict(run=str(run.relative_to(S.ROOT)),framework="yolo",parameters=current,
                          predictions={},training_branch=args.branch)
        S.write(S.OUT/"trained_sources.json",records)
        state.update(status="completed",run=str(run),best_checkpoint=str(best),best_checkpoint_sha256=S.sha(best),
                     finished_at=time.time())
    except BaseException as error:
        state.update(status="failed",error=repr(error),finished_at=time.time())
        raise
    finally:S.write(directory/"manifest.json",state)
if __name__=="__main__":main()
