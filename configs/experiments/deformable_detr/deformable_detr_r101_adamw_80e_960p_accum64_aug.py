_base_ = ["./deformable_detr_r50_adamw_80e_960p_accum64_aug.py"]

# Change only backbone depth and its ImageNet initialization.
model = dict(backbone=dict(
    depth=101,
    init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet101"),
))
