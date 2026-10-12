_base_ = ["../../baseline/faster_rcnn_r50_fpn_giou_20e.py"]

# Keep the baseline's FPN and detection heads; ResNet-101 uses the same
# stage output channels as ResNet-50, so the FPN channel settings remain valid.
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet101"),
    )
)

# Inherit the common YOLO26-style augmentation from the R50 config.
# Pixel normalization remains in the inherited DetDataPreprocessor.
