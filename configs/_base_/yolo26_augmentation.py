"""Training augmentation matched to the locked YOLO26 defaults.

CachedMosaic keeps the existing CocoDataset interface. Its worker-local cache
needs four warmup samples; sampling differs from Ultralytics' Mosaic.
Only training input resolution changes. Validation and model normalization
remain owned by the detector configs.
"""

custom_imports = dict(imports=["ego_detection.mm_augmentation"], allow_failed_imports=False)

yolo26_img_scale = (640, 640)
yolo26_load_pipeline = [
    dict(type="LoadImageFromFile", backend_args=None),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=yolo26_img_scale, keep_ratio=True),
    dict(type="Pad", size=yolo26_img_scale, pad_val=dict(img=(114, 114, 114))),
]
yolo26_single_image_pipeline = [
    dict(type="YOLO26RandomAffine", output_size=yolo26_img_scale,
         max_rotate_degree=0.0, max_translate_ratio=0.1,
         scaling_ratio_range=(0.5, 1.5), max_shear_degree=0.0,
         border_val=(114, 114, 114)),
    dict(type="YOLO26HSVRandomAug", hgain=0.015, sgain=0.7, vgain=0.4),
    dict(type="RandomFlip", prob=0.5, direction="horizontal"),
    dict(type="FilterAnnotations", min_gt_bbox_wh=(2, 2), keep_empty=False),
    dict(type="PackDetInputs"),
]
yolo26_train_pipeline = yolo26_load_pipeline + [
    dict(type="CachedMosaic", img_scale=yolo26_img_scale, pad_val=114.0,
         prob=1.0, max_cached_images=20, random_pop=True),
] + yolo26_single_image_pipeline
yolo26_final_train_pipeline = yolo26_load_pipeline + yolo26_single_image_pipeline

custom_hooks = [
    dict(type="CloseMosaicHook", num_last_epochs=5,
         switch_pipeline=yolo26_final_train_pipeline),
]
