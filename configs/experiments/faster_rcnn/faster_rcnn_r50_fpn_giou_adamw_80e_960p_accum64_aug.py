_base_ = ["./faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug.py"]

# Fixed 80-epoch budget: decay at 64, close Mosaic for epochs 76-80.
# Keep the historical early-stopped configuration unchanged.
custom_hooks = [
    dict(type="CloseMosaicHook", num_last_epochs=5,
         switch_pipeline=_base_.final_train_pipeline),
]
