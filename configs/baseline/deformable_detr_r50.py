_base_ = ["../../resource/mm/config/deformable-detr_r50.py",
          "./_base_/yolo26_augmentation.py"]
class_head_path = "model.bbox_head.num_classes"

train_pipeline = _base_.yolo26_train_pipeline
train_dataloader = dict(dataset=dict(pipeline=train_pipeline))

# DETR uses img_shape for transformer masks and bbox normalization. Match the
# training canvas at evaluation time, retaining only deterministic transforms.
val_pipeline = _base_.yolo26_load_pipeline + [
    dict(type="PackDetInputs",
         meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor")),
]
test_pipeline = [step for step in val_pipeline if step["type"] != "LoadAnnotations"]
val_dataloader = dict(dataset=dict(pipeline=val_pipeline))
test_dataloader = dict(dataset=dict(pipeline=test_pipeline))

randomness = dict(seed=3407, diff_rank_seed=False, deterministic=True)

default_hooks = dict(
    checkpoint=dict(interval=1, save_last=True, save_best="coco/bbox_mAP", rule="greater", max_keep_ckpts=3)
)
