import json
import os
from pathlib import Path
import torch
from rfdetr.training.module_model import RFDETRModelModule

def install_optimizer_audit(job_root, settings):
    original = RFDETRModelModule.configure_optimizers
    def checked(module):
        result = original(module)
        optimizer = result["optimizer"]
        expected = settings["train"]
        assert type(optimizer) is torch.optim.Adam, type(optimizer)
        assert tuple(optimizer.defaults["betas"]) == tuple(expected["optimizer_kwargs"]["betas"])
        assert optimizer.defaults["lr"] == expected["lr"]
        assert optimizer.defaults["weight_decay"] == expected["weight_decay"]
        assert not optimizer.defaults.get("decoupled_weight_decay", False)
        assert all(tuple(group["betas"]) == tuple(expected["optimizer_kwargs"]["betas"]) for group in optimizer.param_groups)
        initial_lrs = [group.get("initial_lr", group["lr"]) for group in optimizer.param_groups]
        assert max(initial_lrs) == expected["lr"], initial_lrs
        if int(os.environ.get("RANK", "0")) == 0:
            output = Path(expected["output_dir"])
            report = {
                "status": "passed",
                "optimizer_class": type(optimizer).__module__ + "." + type(optimizer).__name__,
                "defaults": {key: value for key, value in optimizer.defaults.items() if isinstance(value, (int, float, str, bool, tuple, list, type(None)))},
                "param_group_initial_lrs": initial_lrs,
                "param_group_weight_decays": [group["weight_decay"] for group in optimizer.param_groups],
                "param_group_betas": [list(group["betas"]) for group in optimizer.param_groups],
                "train_lr": expected["lr"],
                "encoder_lr_config": expected["lr_encoder"],
                "fused_adamw_kernel_active": bool(module._use_fused_optimizer)
            }
            assert report["fused_adamw_kernel_active"] is False
            (output/"optimizer_runtime_verification.json").write_text(json.dumps(report, indent=2))
            print("Verified runtime optimizer:", json.dumps({"class": report["optimizer_class"], "lr": expected["lr"], "betas": optimizer.defaults["betas"]}), flush=True)
        return result
    RFDETRModelModule.configure_optimizers = checked
