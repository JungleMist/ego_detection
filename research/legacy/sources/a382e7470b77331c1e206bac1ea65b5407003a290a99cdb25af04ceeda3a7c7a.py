
# Ultralytics Multi-GPU training temp file (should be automatically deleted after use)
if __name__ == "__main__":
    import sys
    sys.path = ['/home/sujunhang/ego_detection/outputs/20261019/egoobjects_course10_yolo26x_p2_80e_masked_es10_warmup5/202610192315', '/home/sujunhang/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python310.zip', '/home/sujunhang/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10', '/home/sujunhang/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/lib/python3.10/lib-dynload', '/home/sujunhang/ego_detection/.venv/lib/python3.10/site-packages', '/home/sujunhang/ego_detection/src']

    from ultralytics.utils import DEFAULT_CFG_DICT
    from ultralytics.utils.patches import torch_load

    state = torch_load('/home/sujunhang/ego_detection/outputs/20261019/egoobjects_course10_yolo26x_p2_80e_masked_es10_warmup5/202610192315/ultralytics_settings/Ultralytics/DDP/_temp_ojrkq3oh140233342089440.pt', map_location="cpu")

    cfg = DEFAULT_CFG_DICT.copy()
    cfg.update(save_dir='')   # handle the extra key 'save_dir'
    trainer = state["trainer"](cfg=cfg, overrides=state["args"], _callbacks=state["callbacks"])
    trainer.model = state["model"]
    trainer.train()
