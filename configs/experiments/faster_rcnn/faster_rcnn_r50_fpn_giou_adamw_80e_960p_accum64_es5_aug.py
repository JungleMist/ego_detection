_base_ = ["../../baseline/faster_rcnn_r50_fpn_giou_20e.py"]

# Fresh ImageNet-backbone initialization; accumulation/LR resolve in prepare().
load_from = None
resume = False
max_epochs = 80
train_cfg = dict(max_epochs=max_epochs, val_interval=1)
param_scheduler = [
    dict(type="MultiStepLR", begin=0, end=max_epochs, by_epoch=True,
         milestones=[64], gamma=0.1),
]

experiment_img_scale = (960, 960)
experiment_load_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=experiment_img_scale, keep_ratio=True),
    dict(type="Pad", size=experiment_img_scale, pad_val=dict(img=(114, 114, 114))),
]
experiment_single_image_pipeline = [
    dict(type="YOLO26RandomAffine", output_size=experiment_img_scale,
         max_rotate_degree=5.0, max_translate_ratio=0.1,
         scaling_ratio_range=(0.5, 1.5), max_shear_degree=2.0,
         border_val=(114, 114, 114)),
    dict(type="YOLO26HSVRandomAug", hgain=0.015, sgain=0.7, vgain=0.4),
    dict(type="RandomFlip", prob=0.5, direction="horizontal"),
    dict(type="CutOut", n_holes=(0, 1),
         cutout_shape=[(48, 48), (72, 72), (96, 96)], fill_in=(114, 114, 114)),
    dict(type="FilterAnnotations", min_gt_bbox_wh=(2, 2), keep_empty=False),
    dict(type="PackDetInputs"),
]
train_pipeline = experiment_load_pipeline + [
    dict(type="CachedMosaic", img_scale=experiment_img_scale, pad_val=114.0,
         prob=1.0, max_cached_images=20, random_pop=True),
] + experiment_single_image_pipeline
final_train_pipeline = experiment_load_pipeline + experiment_single_image_pipeline
train_dataloader = dict(batch_size=4, dataset=dict(
    filter_cfg=dict(filter_empty_gt=False, min_size=32), pipeline=train_pipeline))

# Keep the same square canvas for training, validation, and unlabeled test.
val_pipeline = experiment_load_pipeline + [
    dict(type="PackDetInputs",
         meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
]
test_pipeline = [step for step in val_pipeline if step["type"] != "LoadAnnotations"]
val_dataloader = dict(dataset=dict(pipeline=val_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

custom_hooks = [
    dict(type="CloseMosaicHook", num_last_epochs=5, switch_pipeline=final_train_pipeline),
    # MMEngine 0.10.7 needs a positive delta for equal scores to count as stale.
    dict(type="EarlyStoppingHook", monitor="coco/bbox_mAP", rule="greater",
         min_delta=1e-6, patience=5, strict=True, check_finite=True),
]

# Match the Deformable DETR control: 8 GPUs x 4 images x 2 accumulation = 64.
# prepare() scales 2e-4 at batch 32 to 4e-4 at effective batch 64 exactly once.
effective_batch_size = 64
auto_scale_lr = dict(enable=True, base_batch_size=32)
optim_wrapper = dict(
    _delete_=True,
    type="OptimWrapper",
    optimizer=dict(type="AdamW", lr=2e-4, betas=(0.9, 0.999), weight_decay=1e-4),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={"backbone": dict(lr_mult=0.1)}),
)

# Match the reference frozen BN affine parameters as well as running statistics.
# FPN, RPN, RoI heads, feature outputs, and detection losses remain Faster R-CNN.
model = dict(backbone=dict(norm_cfg=dict(type="BN", requires_grad=False)))
