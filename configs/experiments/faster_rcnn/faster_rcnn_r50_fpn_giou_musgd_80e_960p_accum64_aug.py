_base_ = ["./faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_aug.py"]

custom_imports = dict(
    imports=["ego_detection.mm_augmentation", "ego_detection.mm_optim"],
    allow_failed_imports=False,
)
# At effective batch 64, prepare scales 0.005 * 64 / 32 to LR=0.01.
# Retain clipping and all inherited backbone/transformer LR multipliers.
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True, type="MMDetectionMuSGD", lr=0.005, momentum=0.9,
        nesterov=True, weight_decay=1e-4, muon=0.2, sgd=1.0,
    ),
)
