_base_ = ["../../baseline/deformable_detr_r50.py"]

# Scale the base learning rate (2e-4) to the actual global batch size.
# The reference batch size is 32; one GPU with batch_size=2 uses 1/16 LR.
auto_scale_lr = dict(enable=True, base_batch_size=32)

train_dataloader = dict(batch_size=2)
train_cfg = dict(max_epochs=50)
