_base_ = ["./faster_rcnn_r50_fpn_giou_20e.py"]

# Keep the baseline's FPN and detection heads; ResNet-101 uses the same
# stage output channels as ResNet-50, so the FPN channel settings remain valid.
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet101"),
    )
)

# Keep the input preprocessing explicit for the R101 experiment. Pixel
# normalization and batch padding are handled by DetDataPreprocessor in the
# inherited model config.
train_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(1333, 800), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackDetInputs"),
]

train_dataloader = dict(dataset=dict(pipeline=train_pipeline))
