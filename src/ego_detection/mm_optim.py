"""MuSGD integration preserving MMEngine parameter-wise learning rates."""

from collections.abc import Mapping

from mmengine.logging import print_log
from mmengine.registry import OPTIMIZERS
from ultralytics.optim import MuSGD


@OPTIMIZERS.register_module()
class MMDetectionMuSGD(MuSGD):
    """Enable Muon for matrix/conv weights and SGD for all other tensors.

    MMEngine constructs parameter groups with backbone and transformer LR
    multipliers before calling this optimizer. Split within those groups so
    their LR and decay settings survive. The blend matches the pinned
    Ultralytics trainer (muon=0.2, sgd=1.0), without YOLO-specific head boosts.
    """

    def __init__(self, params, lr=0.01, momentum=0.9, weight_decay=1e-4,
                 nesterov=True, muon=0.2, sgd=1.0):
        groups = list(params)
        if groups and not isinstance(groups[0], Mapping):
            groups = [dict(params=groups)]
        split_groups = []
        for group in groups:
            options = dict(group)
            tensors = list(options.pop("params"))
            for use_muon in (True, False):
                selected = [p for p in tensors if (p.ndim in (2, 4)) == use_muon]
                if selected:
                    split_groups.append(dict(options, params=selected, use_muon=use_muon))
        super().__init__(split_groups, lr=lr, momentum=momentum, weight_decay=weight_decay,
                         nesterov=nesterov, muon=muon, sgd=sgd)
        counts = {flag: sum(p.numel() for g in self.param_groups if g["use_muon"] == flag
                            for p in g["params"] if p.requires_grad) for flag in (True, False)}
        print_log(f"MMDetectionMuSGD: Muon+SGD trainable elements={counts[True]}, "
                  f"SGD-only trainable elements={counts[False]}, muon={muon}, sgd={sgd}",
                  logger="current")
