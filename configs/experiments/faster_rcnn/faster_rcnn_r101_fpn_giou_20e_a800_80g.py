_base_ = ["./faster_rcnn_r101_fpn_giou_20e.py"]

# A single A800 80 GB profile. Mixed precision allows a larger per-GPU batch;
# this batch size and LR assume --gpus 1 (global batch size 8).
train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    pin_memory=True,
)

# The reference schedule uses SGD lr=0.02 at global batch size 16. Scale to
# global batch size 8 for one GPU while retaining momentum and weight decay.
optim_wrapper = dict(
    type="AmpOptimWrapper",
    loss_scale="dynamic",
    optimizer=dict(lr=0.01),
)
