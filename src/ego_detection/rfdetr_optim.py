"""Check the optimizer actually constructed by RF-DETR before training."""

import os
from pathlib import Path

from .artifacts import write_json


def install_optimizer_audit(training):
    import torch
    from rfdetr.training.module_model import RFDETRModelModule

    original = RFDETRModelModule.configure_optimizers

    def checked(module):
        result = original(module)
        optimizer = result["optimizer"]
        expected_type = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[training["optimizer"]]
        if type(optimizer) is not expected_type:
            raise ValueError(f"optimizer mismatch: expected {expected_type}, got {type(optimizer)}")
        for key in ("lr", "weight_decay"):
            if optimizer.defaults[key] != training[key]:
                raise ValueError(f"optimizer {key} differs from frozen configuration")
        betas = training.get("optimizer_kwargs", {}).get("betas")
        if betas is not None and any(tuple(group["betas"]) != tuple(betas) for group in optimizer.param_groups):
            raise ValueError("optimizer betas differ from frozen configuration")
        initial_lrs = [group.get("initial_lr", group["lr"]) for group in optimizer.param_groups]
        if max(initial_lrs) != training["lr"]:
            raise ValueError("optimizer parameter group learning rates differ from configuration")
        if int(os.environ.get("RANK", "0")) == 0:
            write_json(Path(training["output_dir"]) / "optimizer_runtime_verification.json", {
                "status": "passed", "optimizer_class": type(optimizer).__module__ + "." + type(optimizer).__name__,
                "defaults": {k: v for k, v in optimizer.defaults.items()
                             if isinstance(v, (int, float, str, bool, tuple, list, type(None)))},
                "param_group_initial_lrs": initial_lrs,
                "param_group_weight_decays": [group["weight_decay"] for group in optimizer.param_groups],
                "param_group_betas": [list(group["betas"]) for group in optimizer.param_groups],
                "fused_adamw_kernel_active": bool(module._use_fused_optimizer),
            })
        return result

    RFDETRModelModule.configure_optimizers = checked
