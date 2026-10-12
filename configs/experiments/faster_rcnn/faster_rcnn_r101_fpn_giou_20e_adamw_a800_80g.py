_base_ = ["./faster_rcnn_r101_fpn_giou_20e.py"]

# Starting profile for one A800 80 GB: 16 images per optimizer step.
# Keep the inherited input resolution and 20-epoch warmup/decay schedule.
train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
)

optim_wrapper = dict(
    type="AmpOptimWrapper",
    loss_scale="dynamic",
    # Replace the SGD dictionary completely so its momentum is not inherited.
    optimizer=dict(
        _delete_=True,
        type="AdamW",
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# AdamW uses its own starting LR rather than the inherited SGD scaling rule.
# This profile assumes --gpus 1; tune LR for a different global batch size.
auto_scale_lr = dict(enable=False, base_batch_size=16)
