"""MMDetection adapters for the locked YOLO26 training augmentation recipe."""

import cv2
import numpy as np
from mmcv.transforms import BaseTransform, Compose
from mmengine.hooks import Hook
from mmdet.datasets.transforms import RandomAffine
from mmdet.registry import HOOKS, TRANSFORMS


@TRANSFORMS.register_module()
class YOLO26RandomAffine(RandomAffine):
    """Center scale/translation and crop mosaic or single images to one size."""

    def __init__(self, output_size=(640, 640), **kwargs):
        super().__init__(**kwargs)
        self.output_size = output_size

    def _get_random_homography_matrix(self, height, width):
        matrix = super()._get_random_homography_matrix(height, width)
        input_height, input_width = self._input_shape
        center = np.eye(3, dtype=np.float32)
        center[:2, 2] = (-input_width / 2, -input_height / 2)
        output_center = np.eye(3, dtype=np.float32)
        output_center[:2, 2] = (width / 2, height / 2)
        return output_center @ matrix @ center

    def transform(self, results):
        self._input_shape = results["img"].shape[:2]
        height, width = self._input_shape
        old_border = self.border
        self.border = ((self.output_size[0] - width) // 2,
                       (self.output_size[1] - height) // 2)
        try:
            return super().transform(results)
        finally:
            self.border = old_border


@TRANSFORMS.register_module()
class YOLO26HSVRandomAug(BaseTransform):
    """Add hue and multiply saturation/value as in Ultralytics 8.4.165."""

    def __init__(self, hgain=0.015, sgain=0.7, vgain=0.4):
        self.gains = (hgain, sgain, vgain)

    def transform(self, results):
        image = results["img"]
        if image.shape[-1] != 3 or not any(self.gains):
            return results
        gains = np.random.uniform(-1, 1, 3) * self.gains
        values = np.arange(256, dtype=gains.dtype)
        hue_lut = ((values + gains[0] * 180) % 180).astype(image.dtype)
        saturation_lut = np.clip(values * (1 + gains[1]), 0, 255).astype(image.dtype)
        saturation_lut[0] = 0
        value_lut = np.clip(values * (1 + gains[2]), 0, 255).astype(image.dtype)
        hue, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        hsv = cv2.merge((cv2.LUT(hue, hue_lut), cv2.LUT(saturation, saturation_lut),
                         cv2.LUT(value, value_lut)))
        cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=image)
        return results


@HOOKS.register_module()
class CloseMosaicHook(Hook):
    """Switch for the last N epochs, including resumed and longer runs.

    The worker restart follows MMDetection's PipelineSwitchHook. This hook
    changes only the dataset pipeline, without modifying detector loss heads.
    """

    def __init__(self, num_last_epochs, switch_pipeline):
        if type(num_last_epochs) is not int or num_last_epochs < 1:
            raise ValueError("num_last_epochs must be a positive integer")
        self.num_last_epochs = num_last_epochs
        self.switch_pipeline = switch_pipeline
        self._has_switched = False
        self._restart_dataloader = False

    def before_train_epoch(self, runner):
        loader = runner.train_dataloader
        switch_epoch = max(0, runner.max_epochs - self.num_last_epochs)
        if runner.epoch >= switch_epoch and not self._has_switched:
            loader.dataset.pipeline = Compose(self.switch_pipeline)
            runner.logger.info("Close Mosaic for the final %s epochs", self.num_last_epochs)
            if getattr(loader, "persistent_workers", False):
                loader._DataLoader__initialized = False
                loader._iterator = None
                self._restart_dataloader = True
            self._has_switched = True
        elif self._restart_dataloader:
            loader._DataLoader__initialized = True
            self._restart_dataloader = False
