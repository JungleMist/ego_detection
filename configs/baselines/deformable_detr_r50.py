_base_ = ["../../resource/mm/config/deformable-detr_r50.py"]
class_head_path = "model.bbox_head.num_classes"

randomness = dict(seed=3407, diff_rank_seed=False, deterministic=True)

default_hooks = dict(
    checkpoint=dict(interval=1, save_last=True, save_best="coco/bbox_mAP", rule="greater", max_keep_ckpts=3)
)
