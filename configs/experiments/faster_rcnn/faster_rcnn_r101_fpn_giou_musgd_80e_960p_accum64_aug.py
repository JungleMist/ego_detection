_base_ = ["./faster_rcnn_r50_fpn_giou_musgd_80e_960p_accum64_aug.py"]

# Change only backbone depth and its ImageNet initialization.
model = dict(backbone=dict(
    depth=101,
    init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet101"),
))
