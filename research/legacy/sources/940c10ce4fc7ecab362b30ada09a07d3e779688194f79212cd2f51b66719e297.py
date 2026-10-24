from pathlib import Path
import gc
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
import torch
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.optim import build_optim_wrapper
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from ego_detection.experiment import prepare
register_all_modules()
folder = Path(__file__).resolve().parent
results = []
for family, stem in (("deformable_detr", "deformable_detr_r50"),
                     ("faster_rcnn", "faster_rcnn_r50_fpn_giou")):
    config = Path("configs/experiments") / family / f"{stem}_musgd_80e_960p_accum64_aug.py"
    preflight = folder / f"{family}_prepared"
    prepare(config, preflight, 8)
    cfg = Config.fromfile(str(preflight / "config.py"))
    model = MODELS.build(cfg.model)
    model.init_weights()
    model.cuda().train()
    wrapper = build_optim_wrapper(model, cfg.optim_wrapper)
    wrapper.initialize_count_status(model, 0, 4)
    probe = next(p for g in wrapper.optimizer.param_groups if g["use_muon"]
                 for p in g["params"] if p.requires_grad)
    before = probe.detach().clone()
    dl = cfg.train_dataloader
    dl.num_workers = 0
    dl.persistent_workers = False
    loader = Runner.build_dataloader(dl, seed=3407)
    batches = iter(loader)
    for iteration in range(4):
        output = model.train_step(next(batches), wrapper)
        assert all(torch.isfinite(v).all() for v in output.values() if isinstance(v, torch.Tensor))
        print(f"{family}: microbatch {iteration + 1}/4 complete", flush=True)
    optimizer = wrapper.optimizer
    assert not torch.equal(probe, before)
    populated = [(p, optimizer.state[p], g["use_muon"]) for g in optimizer.param_groups
                 for p in g["params"] if optimizer.state.get(p)]
    assert any(flag and "momentum_buffer_SGD" in state for p, state, flag in populated)
    assert any(not flag and "momentum_buffer" in state for p, state, flag in populated)
    assert all(torch.isfinite(value).all() for p, state, flag in populated
               for value in state.values() if isinstance(value, torch.Tensor))
    result = dict(model=family, passed=True, microbatches=4, optimizer_steps=2,
                  muon_groups=sum(g["use_muon"] for g in optimizer.param_groups),
                  sgd_groups=sum(not g["use_muon"] for g in optimizer.param_groups),
                  lrs=sorted({g["lr"] for g in optimizer.param_groups}),
                  max_memory_mb=torch.cuda.max_memory_allocated()/2**20)
    print(json.dumps(result), flush=True)
    results.append(result)
    del model, wrapper, optimizer, loader, batches, output, before, probe, populated
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
(folder / "cuda_smoke_results.json").write_text(json.dumps(results, indent=2))
