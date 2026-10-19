"""Opt-in EgoObjects unknown-category masking for Ultralytics 8.4.165.

Both arms use identical federated class filtering at validation. Multi-image
mixing is rejected until spatial annotation-coverage masks are implemented.
No installed Ultralytics source is modified.
"""

from __future__ import annotations

import hashlib
import json
from copy import copy
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK, colorstr
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model


MIXING_ARGUMENTS = ("mosaic", "mixup", "cutmix", "copy_paste")


def validate_federated_train_options(options: dict) -> None:
    for name in MIXING_ARGUMENTS:
        if options.get(name, 1.0 if name == "mosaic" else 0.0) != 0:
            raise ValueError(f"federated supervision requires train.{name}=0 (no spatial coverage masks yet)")
    if options.get("augmentations"):
        raise ValueError("custom augmentations are not supported with federated supervision")
    if options.get("multi_scale", 0) or options.get("single_cls", False) or options.get("classes"):
        raise ValueError("federated supervision requires fixed scale and the complete class mapping")


def load_known_classes(metadata_path: Path, nc: int) -> dict[str, torch.Tensor]:
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    if document.get("info", {}).get("supervision") != "egoobjects-federated-v1":
        raise ValueError(f"missing federated metadata marker: {metadata_path}; prepare this run again")
    positives = {str(image["id"]): set() for image in document["images"]}
    for annotation in document["annotations"]:
        positives[str(annotation["image_id"])].add(annotation["category_id"])
    masks = {}
    for image in document["images"]:
        if image.get("not_exhaustive_category_ids"):
            raise ValueError("non-exhaustive positive classes need per-IoU ignore handling; unsupported in this pilot")
        known = positives[str(image["id"])] | set(image["neg_category_ids"])
        if any(type(category) is not int or category < 0 or category >= nc for category in known):
            raise ValueError("federated metadata contains an invalid model class")
        mask = torch.zeros(nc, dtype=torch.bool)
        mask[list(sorted(known))] = True
        masks[Path(image["file_name"]).stem] = mask
    return masks


class FederatedYOLODataset(YOLODataset):
    def __init__(self, *args, federated_metadata: Path, **kwargs):
        super().__init__(*args, **kwargs)
        self.known_classes = load_known_classes(federated_metadata, self.data["nc"])
        missing = [p for p in self.im_files if Path(p).stem not in self.known_classes]
        if missing:
            raise ValueError(f"missing federated masks for {len(missing)} images")

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["known_classes"] = self.known_classes[Path(item["im_file"]).stem].clone()
        return item

    @staticmethod
    def collate_fn(batch):
        masks = torch.stack([item["known_classes"] for item in batch])
        result = YOLODataset.collate_fn([{k: v for k, v in item.items() if k != "known_classes"}
                                         for item in batch])
        result["known_classes"] = masks
        return result


def build_federated_dataset(args, img_path, batch, data, mode, stride):
    if args.task != "detect" or args.fraction != 1.0:
        raise ValueError("federated pilot supports full-split detection only")
    if mode == "train":
        validate_federated_train_options(vars(args))
    return FederatedYOLODataset(
        img_path=img_path, imgsz=args.imgsz, batch_size=batch, augment=mode == "train",
        hyp=args, rect=args.rect or mode == "val", cache=args.cache or None,
        single_cls=False, stride=stride, pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "), task="detect", classes=None, data=data, fraction=1.0,
        federated_metadata=Path(data["path"]) / f"{mode}.json",
    )


class UnknownMaskedBCE(nn.Module):
    """Keep BCE on verified classes and all assigned positives; ignore unknown negatives."""

    def __init__(self):
        super().__init__()
        self.known_classes = None

    def forward(self, logits, targets):
        if self.known_classes is None:
            raise ValueError("federated loss requires known_classes in every batch")
        known = self.known_classes.to(device=logits.device, dtype=torch.bool)
        if known.shape != (logits.shape[0], logits.shape[-1]):
            raise ValueError("known_classes must have shape (batch, classes)")
        keep = known[:, None, :] | (targets > 0)
        return nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none") * keep


class FederatedDetectionLoss(v8DetectionLoss):
    def __init__(self, model, tal_topk=10, tal_topk2=None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.bce = UnknownMaskedBCE()

    def get_assigned_targets_and_loss(self, preds, batch):
        self.bce.known_classes = batch.get("known_classes")
        try:
            return super().get_assigned_targets_and_loss(preds, batch)
        finally:
            self.bce.known_classes = None


class FederatedDetectionModel(DetectionModel):
    def init_criterion(self):
        if getattr(self.model[-1], "one2one_cv2", None) is not None:
            return E2ELoss(self, loss_fn=FederatedDetectionLoss)
        return FederatedDetectionLoss(self)


def filter_unknown_predictions(predictions, known_classes):
    """Match official per-image class selection, without changing scores or GT."""
    if known_classes.shape[0] != len(predictions):
        raise ValueError("prediction batch and known masks differ")
    filtered = []
    for prediction, known in zip(predictions, known_classes):
        keep = known.to(prediction["cls"].device)[prediction["cls"].long()]
        filtered.append({key: value[keep] for key, value in prediction.items()})
    return filtered


class FederatedDetectionValidator(DetectionValidator):
    """Ultralytics box metrics with official known-class filtering, not the full official API."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return build_federated_dataset(self.args, img_path, batch, self.data, mode, self.stride)

    def update_metrics(self, preds, batch):
        result = super().update_metrics(filter_unknown_predictions(preds, batch["known_classes"]), batch)
        self._observed_files.extend(batch['im_file'])
        return result

    def init_metrics(self, model):
        super().init_metrics(model)
        self._observed_files = []

    def gather_stats(self):
        local = {"rank": RANK, "training": self.training, "files": self._observed_files,
                 "target_count": sum(len(x) for x in self.metrics.stats["target_cls"])}
        super().gather_stats()
        if RANK > -1:
            # Do not let another validation cycle reset mutable stats before all
            # ranks have completed the current object gathers.
            dist.barrier()
        local['merged_target_count'] = sum(len(x) for x in self.metrics.stats['target_cls'])
        if RANK in {-1, 0}:
            expected = sum(len(label['cls']) for label in self.dataloader.dataset.labels)
            if local['merged_target_count'] != expected:
                raise RuntimeError(f"validation GT count mismatch: {local['merged_target_count']} != {expected}")
        with (self.save_dir / f'validation_audit_rank{RANK}.jsonl').open('a') as stream:
            stream.write(json.dumps(local) + '\n')


class FederatedControlTrainer(DetectionTrainer):
    """Native BCE control with the same dataset and validation as the masked arm."""

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_federated_dataset(self.args, img_path, batch, self.data, mode, stride)

    def get_validator(self):
        return FederatedDetectionValidator(self.test_loader, save_dir=self.save_dir,
                                          args=copy(self.args), _callbacks=self.callbacks)

    def set_model_attributes(self):
        super().set_model_attributes()
        if RANK in {-1, 0}:
            digest = hashlib.sha256()
            for name, value in self.model.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
            (self.save_dir.parent / "initialization_state.json").write_text(json.dumps({
                "state_dict_sha256": digest.hexdigest(), "trainer": type(self).__name__,
                "validation_protocol": "Ultralytics AP with per-image known-class filtering",
            }, indent=2) + "\n")


class FederatedMaskedTrainer(FederatedControlTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(FederatedDetectionModel(
            cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return model
