_base_ = ["./deformable_detr_r50_tune.py"]

# Four images per GPU on eight GPUs gives a global batch size of 32.
# Launch with --gpus 8; the GPU count is controlled by the training command.
train_dataloader = dict(batch_size=4)

# Retain the inherited gradient clipping and parameter-wise LR multipliers.
optim_wrapper = dict(
    optimizer=dict(
        _delete_=True,
        type="AdamW",
        lr=2e-4,
        betas=(0.9, 0.999),
        weight_decay=1e-4,
    ),
)

# The 4 x 8 setup matches the reference batch size, so LR remains 2e-4.
auto_scale_lr = dict(enable=True, base_batch_size=32)
