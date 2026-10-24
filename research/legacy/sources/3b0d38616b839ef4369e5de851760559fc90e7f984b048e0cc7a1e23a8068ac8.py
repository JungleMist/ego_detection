from pathlib import Path
import gc
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["PATH"] = str(Path.home()/".local/bin") + os.pathsep + os.environ.get("PATH", "")
import torch
from mmengine.config import Config
from mmengine.runner import Runner, CheckpointLoader
from mmengine.optim import build_optim_wrapper
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
from ego_detection.experiment import prepare
register_all_modules()
folder=Path(__file__).resolve().parent
results=[]
for family, stem in (("deformable_detr", "deformable_detr_r101"),
                     ("faster_rcnn", "faster_rcnn_r101_fpn_giou")):
    for kind in ("adamw", "musgd"):
        name=f"{stem}_{kind}_80e_960p_accum64_aug"
        config=Path("configs/experiments")/family/(name+".py")
        run=folder/name
        prepare(config,run,8)
        cfg=Config.fromfile(str(run/"config.py"))
        model=MODELS.build(cfg.model)
        model.init_weights()
        pretrained=CheckpointLoader.load_checkpoint("torchvision://resnet101",map_location="cpu")
        pretrained=pretrained.get("state_dict",pretrained)
        for key in ("conv1.weight", "layer3.22.conv3.weight"):
            assert torch.equal(model.backbone.state_dict()[key].cpu(),pretrained[key]),key
        del pretrained
        model.cuda().train()
        wrapper=build_optim_wrapper(model,cfg.optim_wrapper)
        wrapper.initialize_count_status(model,0,4)
        probe=next(p for p in model.parameters() if p.requires_grad)
        before=probe.detach().clone()
        cfg.train_dataloader.num_workers=0
        cfg.train_dataloader.persistent_workers=False
        loader=Runner.build_dataloader(cfg.train_dataloader,seed=3407)
        batches=iter(loader)
        for i in range(4):
            output=model.train_step(next(batches),wrapper)
            assert all(torch.isfinite(v).all() for v in output.values() if isinstance(v,torch.Tensor))
            print(f"{name}: microbatch {i+1}/4 complete",flush=True)
        optimizer=wrapper.optimizer
        assert not torch.equal(probe,before)
        if kind=="musgd":
            assert any("momentum_buffer_SGD" in v for v in optimizer.state.values())
            assert any(g["use_muon"] for g in optimizer.param_groups)
        assert all(torch.isfinite(v).all() for state in optimizer.state.values()
                   for v in state.values() if isinstance(v,torch.Tensor))
        result=dict(name=name,passed=True,pretrained_weights_verified=True,depth=101,
                    microbatches=4,optimizer_steps=2,lrs=sorted({g["lr"] for g in optimizer.param_groups}),
                    max_memory_mb=torch.cuda.max_memory_allocated()/2**20)
        print(json.dumps(result),flush=True)
        results.append(result)
        del model,wrapper,optimizer,probe,before,loader,batches,output
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
(folder/"cuda_smoke_results.json").write_text(json.dumps(results,indent=2))
