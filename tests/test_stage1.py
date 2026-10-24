import ast
import json
import importlib.util
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ego_detection import experiment
from ego_detection.__main__ import main
from ego_detection.data import category_mapping, validate_dataset, write_clean_train
from ego_detection.experiment import evaluate, parse_official_metrics, prepare, run_baseline, set_head_classes
from ego_detection.image_preprocessing import preprocess_images
from ego_detection.predictions import validate_predictions, xyxy_to_xywh
from ego_detection.runs import new_run_dir, write_record
from ego_detection.submission import export_submission, validate_submission


class GradientAccumulationTests(unittest.TestCase):
    def config(self, target=64):
        return dict(effective_batch_size=target, train_dataloader=dict(batch_size=4),
                    optim_wrapper=dict(optimizer=dict(type="AdamW", lr=2e-4),
                                       clip_grad=dict(max_norm=0.1, norm_type=2),
                                       paramwise_cfg=dict(custom_keys={"backbone": dict(lr_mult=0.1)})),
                    auto_scale_lr=dict(enable=True, base_batch_size=32))

    def test_effective_batch_and_lr_are_independent_of_gpu_count(self):
        for gpus, counts in ((1, 16), (2, 8), (4, 4), (8, 2), (16, 1)):
            with self.subTest(gpus=gpus):
                cfg = self.config()
                settings = experiment._configure_gradient_accumulation(cfg, gpus)
                self.assertEqual(settings, dict(per_gpu_batch_size=4, global_batch_size=4 * gpus,
                                                accumulative_counts=counts, effective_batch_size=64))
                self.assertEqual(cfg["optim_wrapper"]["accumulative_counts"], counts)
                if counts > 1:
                    self.assertFalse(cfg["auto_scale_lr"]["enable"])
                    self.assertEqual(cfg["resolved_auto_scale_lr"]["factor"], 2)
                    self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 4e-4)
                    # Reusing a resolved snapshot must not scale the LR twice.
                    experiment._configure_gradient_accumulation(cfg, gpus)
                    self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 4e-4)
                else:
                    self.assertTrue(cfg["auto_scale_lr"]["enable"])
                    self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 2e-4)
                self.assertEqual(cfg["optim_wrapper"]["clip_grad"]["max_norm"], 0.1)
                self.assertEqual(cfg["optim_wrapper"]["paramwise_cfg"]["custom_keys"]
                                 ["backbone"]["lr_mult"], 0.1)

    def test_invalid_batch_target_is_rejected(self):
        for target, gpus in ((0, 4), (-64, 4), (True, 4), (64.0, 4),
                             (64, 3), (64, 32)):
            with self.subTest(target=target, gpus=gpus):
                with self.assertRaisesRegex(ValueError, "effective_batch_size"):
                    experiment._configure_gradient_accumulation(self.config(target), gpus)

    def test_invalid_microbatch_and_counts_are_rejected(self):
        for key, value in (("batch_size", 0), ("batch_size", True), ("batch_size", 4.0),
                           ("accumulative_counts", 0), ("accumulative_counts", True),
                           ("accumulative_counts", 2.5)):
            with self.subTest(key=key, value=value):
                cfg = self.config()
                del cfg["effective_batch_size"]
                container = cfg["train_dataloader"] if key == "batch_size" else cfg["optim_wrapper"]
                container[key] = value
                with self.assertRaises(ValueError):
                    experiment._configure_gradient_accumulation(cfg, 4)

    def test_disabled_lr_scaling_preserves_optimizer_lr(self):
        cfg = self.config()
        cfg["auto_scale_lr"]["enable"] = False
        experiment._configure_gradient_accumulation(cfg, 4)
        self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 2e-4)
        self.assertNotIn("resolved_auto_scale_lr", cfg)

    def test_legacy_config_preserves_lr_scaling_and_no_accumulation(self):
        cfg = self.config()
        del cfg["effective_batch_size"]
        settings = experiment._configure_gradient_accumulation(cfg, 4)
        self.assertEqual(settings["accumulative_counts"], 1)
        self.assertEqual(settings["effective_batch_size"], 16)
        self.assertNotIn("accumulative_counts", cfg["optim_wrapper"])
        self.assertTrue(cfg["auto_scale_lr"]["enable"])
        self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 2e-4)

    def test_explicit_accumulation_counts_work_without_target(self):
        cfg = self.config()
        del cfg["effective_batch_size"]
        cfg["optim_wrapper"]["accumulative_counts"] = 4
        self.assertEqual(experiment._configure_gradient_accumulation(cfg, 4)["effective_batch_size"], 64)
        self.assertEqual(cfg["optim_wrapper"]["optimizer"]["lr"], 4e-4)


@unittest.skipUnless(importlib.util.find_spec("mmengine"), "MMEngine is Linux-only")
class MuSGDTests(unittest.TestCase):
    def test_muon_split_preserves_parameter_options_and_optimizer_state(self):
        import torch
        from ego_detection.mm_optim import MMDetectionMuSGD

        weight = torch.nn.Parameter(torch.randn(4, 3))
        bias = torch.nn.Parameter(torch.randn(4))
        conv = torch.nn.Parameter(torch.randn(3, 2, 3, 3))
        norm = torch.nn.Parameter(torch.ones(3))
        groups = [dict(params=[weight, bias], lr=0.001, weight_decay=0.0002),
                  dict(params=[conv, norm], lr=0.01, weight_decay=0.0001)]
        optimizer = MMDetectionMuSGD(groups)
        flags = {id(p): (g["use_muon"], g["lr"], g["weight_decay"])
                 for g in optimizer.param_groups for p in g["params"]}
        self.assertEqual(flags[id(weight)], (True, 0.001, 0.0002))
        self.assertEqual(flags[id(bias)], (False, 0.001, 0.0002))
        self.assertEqual(flags[id(conv)], (True, 0.01, 0.0001))
        self.assertEqual(flags[id(norm)], (False, 0.01, 0.0001))
        before = [p.detach().clone() for p in (weight, bias, conv, norm)]
        for p in (weight, bias, conv, norm):
            p.grad = torch.ones_like(p)
        optimizer.step()
        for p, previous in zip((weight, bias, conv, norm), before):
            self.assertTrue(torch.isfinite(p).all())
            self.assertFalse(torch.equal(p, previous))
            self.assertEqual("momentum_buffer_SGD" in optimizer.state[p], p.ndim in (2, 4))
        state = optimizer.state_dict()
        restored = MMDetectionMuSGD(groups)
        restored.load_state_dict(state)
        self.assertEqual(len(restored.state), 4)
        self.assertEqual([g["use_muon"] for g in restored.param_groups], [True, False, True, False])

    def test_mmengine_constructor_retains_backbone_lr_and_accumulation(self):
        import torch
        from mmengine.optim import build_optim_wrapper
        import ego_detection.mm_optim

        model = torch.nn.Module()
        model.backbone = torch.nn.Linear(3, 4)
        model.head = torch.nn.Linear(4, 2)
        wrapper = build_optim_wrapper(model, dict(
            optimizer=dict(type="MMDetectionMuSGD", lr=0.01), accumulative_counts=2,
            paramwise_cfg=dict(custom_keys={"backbone": dict(lr_mult=0.1)})))
        settings = {id(p): (g["lr"], g["use_muon"])
                    for g in wrapper.optimizer.param_groups for p in g["params"]}
        self.assertEqual(settings[id(model.backbone.weight)], (0.001, True))
        self.assertEqual(settings[id(model.backbone.bias)], (0.001, False))
        self.assertEqual(settings[id(model.head.weight)], (0.01, True))
        self.assertEqual(settings[id(model.head.bias)], (0.01, False))
        self.assertEqual(wrapper._accumulative_counts, 2)


class MMDetectionComparisonQueueTests(unittest.TestCase):
    def test_backbone_selection_preserves_four_experiment_order(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_mmdet_optimizer_comparison.py"
        specification = importlib.util.spec_from_file_location("mmdet_comparison", script)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        self.assertEqual(module.comparison_configs(50), module.CONFIGS)
        r101 = module.comparison_configs(101)
        self.assertEqual([path.replace("_r101_", "_r50_") for path in r101], module.CONFIGS)
        self.assertTrue(all("_r101_" in path for path in r101))
        with self.assertRaises(ValueError):
            module.comparison_configs(18)

    def test_completed_run_requires_full_budget_and_same_checkpoint(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_mmdet_optimizer_comparison.py"
        specification = importlib.util.spec_from_file_location("mmdet_comparison", script)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "logs").mkdir()
            best = run / "best.pth"
            best.write_bytes(b"checkpoint")
            manifest = dict(status="completed", infer_val_checkpoint=str(best), infer_test_checkpoint=str(best))
            (run / "manifest.json").write_text(json.dumps(manifest))
            metrics = {"bbox_mAP_50_95": 0.659}
            (run / "logs/metrics.json").write_text(json.dumps(metrics))
            log = run / "logs/train.log"
            log.write_text("".join(f"Epoch(val) [{i}][125/125] coco/bbox_mAP: 0.659\n" for i in range(1, 25)))
            with self.assertRaisesRegex(RuntimeError, "80 validation epochs"):
                module.validate_completed_run(run)
            log.write_text("".join(f"Epoch(val) [{i}][125/125] coco/bbox_mAP: 0.659\n" for i in range(1, 81)))
            self.assertEqual(module.validate_completed_run(run), metrics)
            manifest["infer_test_checkpoint"] = str(run / "other.pth")
            (run / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, "weights differ"):
                module.validate_completed_run(run)


class ConfigLayoutTests(unittest.TestCase):
    def test_mmdetection_base_references_resolve(self):
        root = Path(__file__).resolve().parents[1]
        paths = list((root / "configs/baseline").glob("*.py"))
        paths += list((root / "configs/experiments").rglob("*.py"))
        self.assertEqual(len(paths), 18)
        for path in paths:
            with self.subTest(config=path.name):
                assignments = [node for node in ast.parse(path.read_text()).body
                               if isinstance(node, ast.Assign)
                               and any(isinstance(target, ast.Name) and target.id == "_base_"
                                       for target in node.targets)]
                self.assertEqual(len(assignments), 1)
                for reference in ast.literal_eval(assignments[0].value):
                    self.assertTrue((path.parent / reference).is_file(), reference)

    def test_yolo_training_architectures_resolve(self):
        import yaml
        from ego_detection.yolo26 import load_config, _load_config_document

        root = Path(__file__).resolve().parents[1] / "configs"
        expected = {"yolo26s_20e.yaml", "yolo26m_20e.yaml",
                    "yolo26l_20e.yaml", "yolo26x_20e.yaml"}
        self.assertEqual({path.name for path in (root / "baseline").glob("*.yaml")}, expected)
        paths = [path for folder in ("baseline", "experiments")
                 for path in (root / folder).rglob("*.yaml")]
        for path in paths:
            raw = yaml.safe_load(path.read_text())
            if not isinstance(raw, dict) or not ({"train", "base"} & raw.keys()):
                continue
            with self.subTest(config=str(path.relative_to(root))):
                model = _load_config_document(path).get("model")
                official = {f"yolo26{scale}.pt" for scale in "nslmx"}
                if isinstance(model, str) and model.endswith(".pt") and model not in official:
                    checkpoint = Path(model)
                    checkpoint = checkpoint if checkpoint.is_absolute() else path.parent / checkpoint
                    if not checkpoint.is_file():
                        with self.assertRaisesRegex(ValueError, "existing .pt file"):
                            load_config(path)
                        continue
                config = load_config(path)
                if "architecture" in config:
                    self.assertTrue(Path(config["architecture"]).is_file())
                else:
                    # Finetuning inherits its topology from an existing checkpoint.
                    self.assertTrue(Path(config["model"]).is_file())

    def test_yolo_batch_size_configs_inherit_musgd(self):
        from ego_detection.yolo26 import load_config

        root = Path(__file__).resolve().parents[1] / "configs/experiments"
        base = load_config(root / "yolo26/yolo26x_80e_960p_p2_musgd.yaml")
        for nbs in (128, 256):
            path = root / f"batch_size/yolo26x_80e_960p_p2_musgd_nbs{nbs}.yaml"
            with self.subTest(nbs=nbs):
                actual = load_config(path)
                expected = {**base, "train": {**base["train"], "nbs": nbs}}
                self.assertEqual(actual, expected)

    def test_yolo_data_enhancement_configs_inherit_baseline(self):
        from ego_detection.yolo26 import load_config

        root = Path(__file__).resolve().parents[1] / "configs/experiments"
        base = load_config(root / "yolo26/yolo26x_80e_960p_p2_musgd.yaml")
        for suffix, parameter, value in (("mosaic_05", "mosaic", 0.5),
                                         ("scale_03", "scale", 0.3)):
            path = root / f"data_enhance/yolo26x_80e_960p_p2_{suffix}.yaml"
            with self.subTest(config=path.name):
                actual = load_config(path)
                expected = {**base, "train": {**base["train"], parameter: value}}
                self.assertEqual(actual, expected)

    def test_yolo_config_base_cycle_is_rejected(self):
        from ego_detection.yolo26 import load_config

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cycle.yaml"
            path.write_text("base: cycle.yaml\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "circular YOLO config base reference"):
                load_config(path)


@unittest.skipUnless(importlib.util.find_spec("mmengine"), "MMEngine is Linux-only in the root environment")
class MMDetectionAugmentationConfigTests(unittest.TestCase):
    def test_accumulated_adamw_matches_full_batches_and_flushes_remainder(self):
        import copy
        import torch
        from mmengine.optim import OptimWrapper

        # Simulate global microbatches of 16: two full updates of 64 images,
        # then a final partial update of 32 images at the end of training.
        with torch.random.fork_rng():
            torch.manual_seed(3407)
            model = torch.nn.Linear(3, 2)
            reference = copy.deepcopy(model)
            inputs, targets = torch.randn(160, 3), torch.randn(160, 2)
        cfg = GradientAccumulationTests().config()
        experiment._configure_gradient_accumulation(cfg, 4)
        lr = cfg["optim_wrapper"]["optimizer"]["lr"]
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=lr, weight_decay=1e-4)
        wrapper = OptimWrapper(optimizer, accumulative_counts=4,
                               clip_grad=cfg["optim_wrapper"]["clip_grad"])
        wrapper.initialize_count_status(model, init_counts=0, max_counts=10)
        for start in range(0, 160, 16):
            with wrapper.optim_context(model):
                loss = torch.nn.functional.mse_loss(model(inputs[start:start + 16]),
                                                    targets[start:start + 16])
            wrapper.update_params(loss)
        for start in range(0, 160, 64):
            expected_optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(reference(inputs[start:start + 64]),
                                                targets[start:start + 64])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm=0.1)
            expected_optimizer.step()
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        self.assertEqual(int(optimizer.state[model.weight]["step"]), 3)

    def test_deformable_detr_accum64_resolves_and_round_trips(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1]
        path = root / "configs/experiments/deformable_detr/deformable_detr_r50_tune_adamw_accum64.py"
        cfg = Config.fromfile(str(path), import_custom_modules=False)
        settings = experiment._configure_gradient_accumulation(cfg, 4)
        self.assertEqual(settings["effective_batch_size"], 64)
        self.assertEqual(cfg.optim_wrapper.accumulative_counts, 4)
        self.assertEqual(cfg.optim_wrapper.optimizer.lr, 4e-4)
        self.assertEqual(cfg.optim_wrapper.clip_grad.max_norm, 0.1)
        self.assertEqual(cfg.optim_wrapper.paramwise_cfg.custom_keys.backbone.lr_mult, 0.1)
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "config.py"
            cfg.dump(str(snapshot))
            restored = Config.fromfile(str(snapshot), import_custom_modules=False)
            self.assertEqual(restored.optim_wrapper, cfg.optim_wrapper)
            self.assertFalse(restored.auto_scale_lr.enable)
            self.assertEqual(restored.resolved_auto_scale_lr.factor, 2)

    def test_deformable_detr_80e_960_config_and_snapshot(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1]
        folder = root / "configs/experiments/deformable_detr"
        cfg = Config.fromfile(str(folder / "deformable_detr_r50_adamw_80e_960p_accum64_es5_aug.py"),
                              import_custom_modules=False)
        baseline = Config.fromfile(str(folder / "deformable_detr_r50_tune_adamw_accum64.py"),
                                   import_custom_modules=False)
        self.assertEqual(cfg.model, baseline.model)
        self.assertEqual(cfg.optim_wrapper, baseline.optim_wrapper)
        self.assertEqual(cfg.randomness.seed, 3407)
        self.assertIsNone(cfg.load_from)
        self.assertFalse(cfg.resume)
        self.assertEqual((cfg.max_epochs, cfg.train_cfg.max_epochs, cfg.train_cfg.val_interval), (80, 80, 1))
        self.assertEqual(cfg.param_scheduler[0].milestones, [64])
        self.assertEqual((cfg.param_scheduler[0].end, cfg.param_scheduler[0].gamma), (80, 0.1))
        self.assertEqual(cfg.train_dataloader.batch_size, 4)
        settings = experiment._configure_gradient_accumulation(cfg, 8)
        self.assertEqual((settings["global_batch_size"], settings["accumulative_counts"],
                          settings["effective_batch_size"]), (32, 2, 64))
        self.assertEqual(cfg.optim_wrapper.optimizer.lr, 4e-4)
        self.assertFalse(cfg.auto_scale_lr.enable)
        self.assertEqual([hook.type for hook in cfg.custom_hooks], ["CloseMosaicHook", "EarlyStoppingHook"])
        self.assertEqual(cfg.custom_hooks[0].num_last_epochs, 5)
        self.assertEqual(cfg.custom_hooks[0].switch_pipeline, cfg.final_train_pipeline)
        self.assertEqual(cfg.final_train_pipeline,
                         [t for t in cfg.train_pipeline if t.type != "CachedMosaic"])
        for pipeline in (cfg.train_pipeline, cfg.final_train_pipeline):
            resize = next(t for t in pipeline if t.type == "Resize")
            pad = next(t for t in pipeline if t.type == "Pad")
            affine = next(t for t in pipeline if t.type == "YOLO26RandomAffine")
            cutout = next(t for t in pipeline if t.type == "CutOut")
            self.assertEqual((resize.scale, pad.size, affine.output_size), ((960, 960),) * 3)
            self.assertEqual(pad.pad_val.img, (114, 114, 114))
            self.assertEqual((affine.max_rotate_degree, affine.max_shear_degree), (5.0, 2.0))
            self.assertEqual(cutout.n_holes, (0, 1))
            self.assertEqual(cutout.cutout_shape, [(48, 48), (72, 72), (96, 96)])
        self.assertEqual(next(t for t in cfg.train_pipeline if t.type == "CachedMosaic").img_scale,
                         (960, 960))
        for split in ("val", "test"):
            pipeline = cfg[f"{split}_dataloader"].dataset.pipeline
            expected = ["LoadImageFromFile"] + (["LoadAnnotations"] if split == "val" else [])
            self.assertEqual([t.type for t in pipeline], expected + ["Resize", "Pad", "PackDetInputs"])
            self.assertEqual(next(t for t in pipeline if t.type == "Resize").scale, (960, 960))
            self.assertEqual(next(t for t in pipeline if t.type == "Pad").size, (960, 960))
        with tempfile.TemporaryDirectory() as temporary:
            snapshot = Path(temporary) / "config.py"
            cfg.dump(str(snapshot))
            restored = Config.fromfile(str(snapshot), import_custom_modules=False)
            for key in ("train_pipeline", "val_pipeline", "test_pipeline", "custom_hooks", "optim_wrapper"):
                self.assertEqual(restored[key], cfg[key])

    def test_faster_rcnn_960_control_matches_deformable_detr(self):
        from mmengine.config import Config
        from ego_detection.experiment import _configure_gradient_accumulation

        root = Path(__file__).resolve().parents[1] / "configs/experiments"
        reference = Config.fromfile(str(root / "deformable_detr"
                                       / "deformable_detr_r50_adamw_80e_960p_accum64_es5_aug.py"),
                                   import_custom_modules=False)
        control = Config.fromfile(str(root / "faster_rcnn"
                                     / "faster_rcnn_r50_fpn_giou_adamw_80e_960p_accum64_es5_aug.py"),
                                 import_custom_modules=False)
        for key in ("train_dataloader", "val_dataloader", "test_dataloader", "train_cfg",
                    "param_scheduler", "randomness", "custom_hooks", "custom_imports", "default_hooks"):
            self.assertEqual(control[key], reference[key], key)
        self.assertEqual(_configure_gradient_accumulation(control, 8),
                         _configure_gradient_accumulation(reference, 8))
        for key in ("optimizer", "clip_grad", "accumulative_counts", "type"):
            self.assertEqual(control.optim_wrapper[key], reference.optim_wrapper[key], key)
        self.assertEqual(control.optim_wrapper.optimizer.lr, 4e-4)
        self.assertEqual(control.optim_wrapper.accumulative_counts, 2)
        self.assertFalse(control.auto_scale_lr.enable)
        self.assertEqual(control.optim_wrapper.paramwise_cfg.custom_keys,
                         {"backbone": {"lr_mult": 0.1}})
        self.assertEqual(control.model.type, "FasterRCNN")
        self.assertEqual(control.model.backbone.depth, 50)
        for key in ("frozen_stages", "norm_cfg", "norm_eval", "init_cfg"):
            self.assertEqual(control.model.backbone[key], reference.model.backbone[key], key)
        self.assertEqual(control.class_head_path, "model.roi_head.bbox_head.num_classes")
        self.assertIsNone(control.load_from)
        self.assertFalse(control.resume)

    def test_fixed_80e_optimizer_configs_preserve_matched_training(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1] / "configs/experiments"
        for family, stem in (("deformable_detr", "deformable_detr_r50"),
                             ("faster_rcnn", "faster_rcnn_r50_fpn_giou")):
            historical = Config.fromfile(str(root / family / f"{stem}_adamw_80e_960p_accum64_es5_aug.py"),
                                         import_custom_modules=False)
            configs = [Config.fromfile(str(root / family / f"{stem}_{optimizer}_80e_960p_accum64_aug.py"),
                                       import_custom_modules=False) for optimizer in ("adamw", "musgd")]
            for cfg in configs:
                for key in ("model", "train_dataloader", "val_dataloader", "test_dataloader",
                            "randomness", "param_scheduler", "train_cfg", "default_hooks"):
                    self.assertEqual(cfg[key], historical[key], (family, key))
                self.assertEqual([hook.type for hook in cfg.custom_hooks], ["CloseMosaicHook"])
                self.assertEqual(cfg.custom_hooks[0], historical.custom_hooks[0])
                self.assertEqual(cfg.train_cfg.max_epochs, 80)
                self.assertIsNone(cfg.load_from)
                self.assertFalse(cfg.resume)
                settings = experiment._configure_gradient_accumulation(cfg, 8)
                self.assertEqual(settings["effective_batch_size"], 64)
                self.assertEqual(settings["accumulative_counts"], 2)
                self.assertFalse(cfg.auto_scale_lr.enable)
            adam, musgd = configs
            self.assertEqual(adam.optim_wrapper.optimizer.lr, 4e-4)
            self.assertEqual(musgd.optim_wrapper.optimizer.lr, 0.01)
            self.assertEqual(musgd.optim_wrapper.optimizer.type, "MMDetectionMuSGD")
            self.assertEqual(musgd.optim_wrapper.optimizer.momentum, 0.9)
            self.assertEqual(musgd.optim_wrapper.clip_grad, adam.optim_wrapper.clip_grad)
            self.assertEqual(musgd.optim_wrapper.paramwise_cfg, adam.optim_wrapper.paramwise_cfg)

    def test_resnet101_changes_only_depth_and_pretrained_weights(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1] / "configs/experiments"
        for family, stem in (("deformable_detr", "deformable_detr_r50"),
                             ("faster_rcnn", "faster_rcnn_r50_fpn_giou")):
            for optimizer in ("adamw", "musgd"):
                name = f"{stem}_{optimizer}_80e_960p_accum64_aug.py"
                reference = Config.fromfile(str(root / family / name), import_custom_modules=False).to_dict()
                actual = Config.fromfile(str(root / family / name.replace("_r50_", "_r101_")),
                                         import_custom_modules=False).to_dict()
                reference["model"]["backbone"]["depth"] = 101
                reference["model"]["backbone"]["init_cfg"] = dict(
                    type="Pretrained", checkpoint="torchvision://resnet101")
                self.assertEqual(actual, reference, (family, optimizer))

    def test_deformable_detr_80e_early_stopping_semantics(self):
        from mmengine.config import Config
        from mmengine.hooks import EarlyStoppingHook
        from types import SimpleNamespace
        from unittest.mock import Mock

        root = Path(__file__).resolve().parents[1]
        cfg = Config.fromfile(str(root / "configs/experiments/deformable_detr"
                                  / "deformable_detr_r50_adamw_80e_960p_accum64_es5_aug.py"),
                              import_custom_modules=False)
        specification = dict(cfg.custom_hooks[1])
        specification.pop("type")
        self.assertEqual(specification, dict(monitor="coco/bbox_mAP", rule="greater", min_delta=1e-6,
                                            patience=5, strict=True, check_finite=True))
        hook = EarlyStoppingHook(**specification)
        runner = SimpleNamespace(train_loop=SimpleNamespace(stop_training=False), logger=Mock())
        hook.before_run(runner)
        for index, score in enumerate((0.1, 0.1, 0.1, 0.101, 0.101, 0.101, 0.101, 0.101, 0.101)):
            hook.after_val_epoch(runner, {"coco/bbox_mAP": score})
            self.assertEqual(runner.train_loop.stop_training, index == 8)
            if index == 3:
                self.assertEqual(hook.wait_count, 0)
        with self.assertRaises(RuntimeError):
            hook.after_val_epoch(runner, {})
        runner.train_loop.stop_training = False
        EarlyStoppingHook(**specification).after_val_epoch(runner, {"coco/bbox_mAP": float("nan")})
        self.assertTrue(runner.train_loop.stop_training)

    def test_all_detector_configs_inherit_common_augmentation(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1]
        shared = Config.fromfile(str(root / "configs/baseline/_base_/yolo26_augmentation.py"),
                                 import_custom_modules=False)
        paths = (list((root / "configs/baseline").glob("*.py"))
                 + list((root / "configs/experiments/faster_rcnn").glob("*.py"))
                 + list((root / "configs/experiments/deformable_detr").glob("*.py")))
        self.assertEqual(len(paths), 18)
        for path in paths:
            # The 960/80e experiments have dedicated assertions.
            if path.name.endswith(("_80e_960p_accum64_es5_aug.py", "_80e_960p_accum64_aug.py")):
                continue
            with self.subTest(config=path.name):
                cfg = Config.fromfile(str(path), import_custom_modules=False)
                self.assertEqual(cfg.train_dataloader.dataset.type, "CocoDataset")
                self.assertEqual(cfg.train_dataloader.dataset.pipeline, shared.yolo26_train_pipeline)
                self.assertEqual(cfg.custom_hooks, shared.custom_hooks)
                self.assertEqual(cfg.custom_imports, shared.custom_imports)
                for split in ("val", "test"):
                    pipeline = cfg[f"{split}_dataloader"].dataset.pipeline
                    types = [item.type for item in pipeline]
                    self.assertNotIn("CachedMosaic", types)
                    self.assertNotIn("YOLO26HSVRandomAug", types)
                    resize = next(item for item in pipeline if item.type == "Resize")
                    if cfg.model.type == "DeformableDETR":
                        expected_types = ["LoadImageFromFile"]
                        if split == "val":
                            expected_types.append("LoadAnnotations")
                        expected_types += ["Resize", "Pad", "PackDetInputs"]
                        self.assertEqual(types, expected_types)
                        self.assertEqual(resize, shared.yolo26_load_pipeline[2])
                        self.assertEqual(pipeline[-2], shared.yolo26_load_pipeline[3])
                        self.assertEqual(pipeline[-1].meta_keys,
                                         ("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))
                        self.assertEqual(pipeline, cfg[f"{split}_pipeline"])
                    else:
                        self.assertEqual(resize.scale, (1333, 800))
                self.assertEqual(cfg.model.data_preprocessor.mean, [123.675, 116.28, 103.53])
                self.assertEqual(cfg.train_cfg.max_epochs, 50 if "detr" in path.stem else 20)
                with tempfile.TemporaryDirectory() as temporary:
                    snapshot = Path(temporary) / "config.py"
                    cfg.dump(str(snapshot))
                    restored = Config.fromfile(str(snapshot), import_custom_modules=False)
                    self.assertEqual(restored.train_dataloader.dataset.pipeline,
                                     cfg.train_dataloader.dataset.pipeline)
                    self.assertEqual(restored.val_dataloader.dataset.pipeline,
                                     cfg.val_dataloader.dataset.pipeline)
                    self.assertEqual(restored.test_dataloader.dataset.pipeline,
                                     cfg.test_dataloader.dataset.pipeline)
                    self.assertEqual(restored.custom_hooks, cfg.custom_hooks)


@unittest.skipUnless(importlib.util.find_spec("mmdet"), "MMDetection is Linux-only in the root environment")
class MMDetectionAugmentationTests(unittest.TestCase):
    def test_deformable_detr_eval_preserves_square_canvas_and_original_coordinates(self):
        import numpy as np
        from mmcv.transforms import Compose
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        import ego_detection.mm_augmentation  # Register dataset transforms.

        root = Path(__file__).resolve().parents[1]
        cfg = Config.fromfile(str(root / "configs/baseline/deformable_detr_r50.py"))
        init_default_scope("mmdet")
        with tempfile.TemporaryDirectory() as directory:
            for height, width in ((480, 852), (852, 480)):
                path = Path(directory) / f"{height}x{width}.png"
                Image.new("RGB", (width, height), (80, 80, 80)).save(path)
                for split in ("val", "test"):
                    with self.subTest(shape=(height, width), split=split):
                        sample = dict(img_id=1, img_path=str(path))
                        original_box = np.array([[20, 40, 180, 240]], dtype=np.float32)
                        if split == "val":
                            sample["instances"] = [dict(bbox=original_box[0].tolist(),
                                                        bbox_label=0, ignore_flag=0)]
                        pipeline = Compose(cfg[f"{split}_dataloader"].dataset.pipeline)
                        result = pipeline(sample)
                        self.assertEqual(tuple(result["inputs"].shape), (3, 640, 640))
                        # Bottom-right lies in padding for both portrait and landscape.
                        self.assertEqual(result["inputs"][:, -1, -1].tolist(), [114, 114, 114])
                        meta = result["data_samples"].metainfo
                        self.assertEqual(meta["img_shape"], (640, 640))
                        self.assertEqual(meta["ori_shape"], (height, width))
                        scale_x, scale_y = meta["scale_factor"]
                        self.assertAlmostEqual(max(scale_x * width, scale_y * height), 640)
                        if split == "val":
                            # Exercise DETR's actual canvas normalization and inverse
                            # resize convention on boxes transformed by the pipeline.
                            boxes = result["data_samples"].gt_instances.bboxes.numpy()
                            scale = np.array([scale_x, scale_y, scale_x, scale_y])
                            canvas = np.array([640, 640, 640, 640])
                            restored = (boxes / canvas) * canvas / scale
                            np.testing.assert_allclose(restored, original_box, atol=1e-4)
                        else:
                            self.assertEqual(len(result["data_samples"].gt_instances), 0)

    def test_deformable_detr_960_eval_and_augmented_geometry(self):
        import copy
        import numpy as np
        from mmcv.transforms import Compose
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmdet.datasets.transforms import CutOut
        from mmdet.structures.bbox import HorizontalBoxes
        import ego_detection.mm_augmentation

        root = Path(__file__).resolve().parents[1]
        cfg = Config.fromfile(str(root / "configs/experiments/deformable_detr"
                                  / "deformable_detr_r50_adamw_80e_960p_accum64_es5_aug.py"))
        init_default_scope("mmdet")
        with tempfile.TemporaryDirectory() as temporary:
            for height, width in ((480, 852), (852, 480)):
                path = Path(temporary) / f"{height}x{width}.png"
                Image.new("RGB", (width, height), (80, 80, 80)).save(path)
                for split in ("val", "test"):
                    sample = dict(img_id=1, img_path=str(path))
                    box = np.array([[20, 40, 180, 240]], dtype=np.float32)
                    if split == "val":
                        sample["instances"] = [dict(bbox=box[0].tolist(), bbox_label=0, ignore_flag=0)]
                    result = Compose(cfg[f"{split}_dataloader"].dataset.pipeline)(sample)
                    self.assertEqual(tuple(result["inputs"].shape), (3, 960, 960))
                    self.assertEqual(result["inputs"][:, -1, -1].tolist(), [114, 114, 114])
                    meta = result["data_samples"].metainfo
                    self.assertEqual((meta["img_shape"], meta["ori_shape"]), ((960, 960), (height, width)))
                    sx, sy = meta["scale_factor"]
                    self.assertAlmostEqual(max(sx * width, sy * height), 960)
                    if split == "val":
                        transformed = result["data_samples"].gt_instances.bboxes.numpy()
                        np.testing.assert_allclose(transformed / np.array([sx, sy, sx, sy]), box, atol=1e-4)
                    else:
                        self.assertEqual(len(result["data_samples"].gt_instances), 0)
        original = dict(img=np.full((80, 100, 3), 80, dtype=np.uint8),
                        img_shape=(80, 100), ori_shape=(80, 100), img_id=1, img_path="synthetic.png",
                        gt_bboxes=HorizontalBoxes([[10, 10, 90, 70]]),
                        gt_bboxes_labels=np.array([1]), gt_ignore_flags=np.array([False]))
        state = np.random.get_state()
        try:
            np.random.seed(3407)
            for specification in (cfg.train_pipeline, cfg.final_train_pipeline):
                pipeline = Compose(specification[2:])
                for _ in range(8):
                    output = pipeline(copy.deepcopy(original))
                    self.assertIsNotNone(output)
                    self.assertEqual(tuple(output["inputs"].shape), (3, 960, 960))
                    instances = output["data_samples"].gt_instances
                    boxes = instances.bboxes.numpy()
                    self.assertTrue(np.isfinite(boxes).all())
                    self.assertTrue(((boxes >= 0) & (boxes <= 960)).all())
                    self.assertTrue((boxes[:, 2:] > boxes[:, :2]).all())
                    self.assertEqual(len(boxes), len(instances.labels))
            cutout = CutOut(n_holes=1, cutout_shape=[(48, 48), (72, 72), (96, 96)],
                            fill_in=(114, 114, 114))
            source = copy.deepcopy(original)
            result = cutout(source)
            np.testing.assert_array_equal(result["gt_bboxes"].numpy(), original["gt_bboxes"].numpy())
            np.testing.assert_array_equal(result["gt_bboxes_labels"], original["gt_bboxes_labels"])
        finally:
            np.random.set_state(state)

    def test_training_pipeline_handles_cache_warmup_mosaic_and_empty_boxes(self):
        import copy
        import numpy as np
        from mmcv.transforms import Compose
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from mmdet.structures.bbox import HorizontalBoxes
        import ego_detection.mm_augmentation  # Register the project transforms.

        root = Path(__file__).resolve().parents[1]
        cfg = Config.fromfile(str(root / "configs/baseline/_base_/yolo26_augmentation.py"))
        init_default_scope("mmdet")
        original = {"img": np.full((80, 100, 3), 128, dtype=np.uint8),
                    "img_shape": (80, 100), "ori_shape": (80, 100),
                    "img_id": 1, "img_path": "synthetic.png",
                    "gt_bboxes": HorizontalBoxes([[10, 10, 90, 70]]),
                    "gt_bboxes_labels": np.array([1]), "gt_ignore_flags": np.array([False])}
        for specification in (cfg.yolo26_train_pipeline, cfg.yolo26_final_train_pipeline):
            pipeline = Compose(specification[2:])  # Synthetic image/annotations are already loaded.
            for index in range(6):
                output = pipeline(copy.deepcopy(original))
                self.assertIsNotNone(output)
                self.assertEqual(tuple(output["inputs"].shape), (3, 640, 640))
                instances = output["data_samples"].gt_instances
                boxes = instances.bboxes.numpy()
                self.assertTrue(np.isfinite(boxes).all())
                self.assertTrue(((boxes >= 0) & (boxes <= 640)).all())
                self.assertEqual(len(boxes), len(instances.labels))
            empty = copy.deepcopy(original)
            empty["gt_bboxes"] = HorizontalBoxes([[10, 10, 10, 10]])
            # The final stage must retain a sample even if all boxes are filtered.
            if specification == cfg.yolo26_final_train_pipeline:
                output = pipeline(empty)
                self.assertIsNotNone(output)
                self.assertEqual(len(output["data_samples"].gt_instances), 0)

    def test_hsv_matches_locked_ultralytics_and_preserves_boxes(self):
        import numpy as np
        from ultralytics.data.augment import RandomHSV
        from ego_detection.mm_augmentation import YOLO26HSVRandomAug

        image = np.random.default_rng(3407).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        image[0, 0] = 255
        boxes = object()
        expected, actual = {"img": image.copy()}, {"img": image.copy(), "gt_bboxes": boxes}
        state = np.random.get_state()
        try:
            np.random.seed(3407)
            RandomHSV(hgain=0.015, sgain=0.7, vgain=0.4)(expected)
            np.random.seed(3407)
            YOLO26HSVRandomAug()(actual)
        finally:
            np.random.set_state(state)
        np.testing.assert_array_equal(actual["img"], expected["img"])
        self.assertIs(actual["gt_bboxes"], boxes)
        self.assertEqual(len(set(actual["img"][0, 0])), 1)

    def test_affine_centers_single_and_mosaic_images_and_boxes(self):
        import numpy as np
        from mmdet.structures.bbox import HorizontalBoxes
        from ego_detection.mm_augmentation import YOLO26RandomAffine

        affine = YOLO26RandomAffine(output_size=(64, 64), max_rotate_degree=0,
                                    max_translate_ratio=0, scaling_ratio_range=(1, 1),
                                    max_shear_degree=0)
        for size in (64, 128):
            with self.subTest(size=size):
                center = size // 2
                results = {"img": np.zeros((size, size, 3), dtype=np.uint8),
                           "gt_bboxes": HorizontalBoxes([[center - 5, center - 5, center + 5, center + 5]]),
                           "gt_bboxes_labels": np.array([1]), "gt_ignore_flags": np.array([False])}
                output = affine(results)
                self.assertEqual(output["img"].shape[:2], (64, 64))
                np.testing.assert_allclose(output["gt_bboxes"].numpy(), [[27, 27, 37, 37]])
                self.assertEqual(output["gt_bboxes_labels"].tolist(), [1])

    def test_close_mosaic_handles_long_runs_resume_and_workers(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.mm_augmentation import CloseMosaicHook

        for epochs, resumed in ((20, False), (50, False), (50, True), (80, False), (80, True)):
            with self.subTest(epochs=epochs, resumed=resumed):
                original = object()
                loader = SimpleNamespace(dataset=SimpleNamespace(pipeline=original),
                                         persistent_workers=True, _iterator=object(),
                                         _DataLoader__initialized=True)
                runner = SimpleNamespace(max_epochs=epochs, epoch=epochs - 6,
                                         train_dataloader=loader, logger=Mock())
                hook = CloseMosaicHook(5, [])
                hook.before_train_epoch(runner)
                self.assertIs(loader.dataset.pipeline, original)
                runner.epoch = epochs - 3 if resumed else epochs - 5
                hook.before_train_epoch(runner)
                self.assertIsNot(loader.dataset.pipeline, original)
                self.assertFalse(loader._DataLoader__initialized)
                self.assertIsNone(loader._iterator)
                pipeline = loader.dataset.pipeline
                runner.epoch += 1
                hook.before_train_epoch(runner)
                self.assertTrue(loader._DataLoader__initialized)
                self.assertIs(loader.dataset.pipeline, pipeline)


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "images").mkdir()
        categories = [{"id": 7, "name": "box"}, {"id": 3, "name": "pillow"}]
        for index, split in enumerate(("train", "val", "test"), start=1):
            (self.root / "images" / split).mkdir()
            (self.root / "images" / split / f"{index}.jpg").write_bytes(b"sample")
            data = {"images": [{"id": index, "file_name": f"{split}/{index}.jpg", "width": 100, "height": 80}],
                    "categories": categories,
                    "annotations": [] if split == "test" else [{"id": index, "image_id": index,
                    "category_id": 7, "bbox": [10, 20, 30, 40]}]}
            (self.root / f"{split}.json").write_text(json.dumps(data))
        (self.root / "dataset.yaml").write_text("names:\n  - pillow\n  - box\nnc: 2\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_category_mapping_and_dataset_schema(self):
        to_model, to_dataset = category_mapping([{"id": 7}, {"id": 3}])
        self.assertEqual(to_model, {3: 0, 7: 1})
        self.assertEqual(to_dataset, {0: 3, 1: 7})
        self.assertTrue(validate_dataset(self.root)["ok"])
        self.assertIsNone(validate_dataset(self.root)["preprocessing"])

    def test_invalid_annotation_is_rejected(self):
        path = self.root / "train.json"
        data = json.loads(path.read_text())
        data["annotations"][0]["bbox"][2] = 0
        path.write_text(json.dumps(data))
        self.assertFalse(validate_dataset(self.root)["ok"])
        clean = self.root / "derived/train.json"
        self.assertEqual(write_clean_train(path, clean), [1])
        self.assertEqual(json.loads(clean.read_text())["annotations"], [])
        self.assertEqual(json.loads(path.read_text())["annotations"][0]["bbox"][2], 0)

    def test_prediction_schema_and_bbox_conversion(self):
        self.assertEqual(xyxy_to_xywh([10, 20, 110, 220]), [10, 20, 100, 200])
        pred = self.root / "pred.json"
        pred.write_text(json.dumps([{"image_id": 2, "category_id": 7, "bbox": [10, 20, 30, 40], "score": 0.9}]))
        self.assertTrue(validate_predictions(self.root / "val.json", pred)["ok"])
        pred.write_text(json.dumps([{"image_id": 2, "category_id": 1, "bbox": [10, 20, -1, 40], "score": 1.2}]))
        self.assertFalse(validate_predictions(self.root / "val.json", pred)["ok"])

    def test_official_metric_output_parser(self):
        text = """Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.759
Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.900
Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.800
                 box: 0.7000
              pillow: 0.6000
"""
        result = parse_official_metrics(text, [{"name": "box"}, {"name": "pillow"}])
        self.assertEqual(result["bbox_mAP_50_95"], 0.759)
        self.assertEqual(result["bbox_AP50"], 0.9)
        self.assertEqual(result["bbox_AP75"], 0.8)
        self.assertEqual(result["per_class"], {"box": 0.7, "pillow": 0.6})

    def test_config_declares_class_head(self):
        config = {"model": {"bbox_head": {"num_classes": 80}}}
        set_head_classes(config, "model.bbox_head.num_classes", 10)
        self.assertEqual(config["model"]["bbox_head"]["num_classes"], 10)

    @unittest.skipUnless(importlib.util.find_spec("mmengine"), "MMEngine is Linux-only in the root environment")
    def test_prepare_saves_resolved_accumulation_and_lr(self):
        from mmengine.config import Config
        from unittest.mock import Mock

        path = (Path(__file__).resolve().parents[1] / "configs/experiments/deformable_detr"
                / "deformable_detr_r50_tune_adamw_accum64.py")
        cfg = Config.fromfile(str(path), import_custom_modules=False)
        run_dir = self.root / "accum-run"
        with patch.dict(os.environ), \
             patch("ego_detection.experiment._require_mm", return_value=Mock(fromfile=lambda _: cfg)), \
             patch("ego_detection.experiment.environment_text", return_value="test\n"), \
             patch("ego_detection.experiment.subprocess.run") as command:
            command.return_value.stdout = "test packages\n"
            prepare(path, run_dir, 4, self.root)
        for name in ("parameters.json", "manifest.json"):
            saved = json.loads((run_dir / name).read_text())
            self.assertEqual(saved["per_gpu_batch_size"], 4)
            self.assertEqual(saved["global_batch_size"], 16)
            self.assertEqual(saved["accumulative_counts"], 4)
            self.assertEqual(saved["effective_batch_size"], 64)
        parameters = json.loads((run_dir / "parameters.json").read_text())
        self.assertEqual(parameters["optimizer"]["lr"], 4e-4)
        self.assertEqual(parameters["resolved_auto_scale_lr"]["factor"], 2)
        self.assertFalse(parameters["auto_scale_lr"]["enable"])
        snapshot = Config.fromfile(str(run_dir / "config.py"), import_custom_modules=False)
        self.assertEqual(snapshot.optim_wrapper.accumulative_counts, 4)
        self.assertEqual(snapshot.optim_wrapper.optimizer.lr, 4e-4)
        self.assertFalse(snapshot.auto_scale_lr.enable)

    def test_baseline_sets_cublas_workspace_before_cuda_preflight(self):
        with patch.dict(os.environ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            with patch("ego_detection.experiment.check_training_environment") as check, \
                 patch("ego_detection.experiment.prepare", side_effect=RuntimeError("stop")):
                check.side_effect = lambda *_: self.assertEqual(
                    os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    run_baseline(self.root / "config.py", self.root / "run", 1, self.root)

    def test_baseline_enables_trusted_checkpoint_loading(self):
        with patch.dict(os.environ):
            os.environ.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
            with patch("ego_detection.experiment.check_training_environment"), \
                 patch("ego_detection.experiment.prepare", side_effect=RuntimeError("stop")):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    run_baseline(self.root / "config.py", self.root / "run", 1, self.root)
            self.assertEqual(os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"], "1")

    def test_baseline_pipeline_smoke(self):
        """Exercise the full orchestration contract without CUDA training."""
        run_dir = self.root / "smoke-run"
        prediction = self.root / "test_predictions.json"
        submission = run_dir / "submission.csv"
        events = []
        metrics = {"bbox_mAP_50_95": 0.5, "dataset_preprocessing": None}

        def prepare(config, path, gpus, data_root):
            events.append("prepare")
            path.mkdir()
            (path / "manifest.json").write_text(json.dumps({"status": "prepared"}))
            for folder in ("logs", "predictions", "evaluation", "checkpoints"):
                (path / folder).mkdir()
            return path

        def mark(path, **updates):
            events.append(updates["status"])
            experiment_manifest(path, **updates)

        experiment_manifest = experiment._manifest
        with patch.dict(os.environ), \
             patch("ego_detection.experiment.check_training_environment",
                   side_effect=lambda *_: events.append("preflight")) as preflight, \
             patch("ego_detection.experiment.prepare", side_effect=prepare), \
             patch("ego_detection.experiment.train", side_effect=lambda *_: events.append("train")), \
             patch("ego_detection.experiment.infer", side_effect=lambda _run, split, checkpoint=None: (
                 events.append(f"infer_{split}") or (prediction if split == "test" else self.root / "val.json"))), \
             patch("ego_detection.experiment.evaluate", side_effect=lambda *_: (
                 events.append("evaluate") or metrics)), \
             patch("ego_detection.experiment.export_submission", side_effect=lambda *_: (
                 events.append("export_submission") or submission)), \
             patch("ego_detection.experiment._manifest", side_effect=mark):
            result = run_baseline(self.root / "config.py", run_dir, 1, self.root)

        preflight.assert_called_once_with(self.root / "config.py", 1)
        self.assertEqual(events, ["preflight", "prepare", "train", "infer_val", "evaluate",
                                  "infer_test", "export_submission", "completed"])
        self.assertEqual(result["run_dir"], str(run_dir.resolve()))
        self.assertEqual(result["metrics"], metrics)
        self.assertEqual(result["submission"], str(submission.resolve()))
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["submission"], str(submission.resolve()))
        self.assertEqual(manifest["history"][-1]["status"], "completed")
        self.assertIn("finished_at", manifest)

    def test_baseline_uses_same_best_checkpoint_for_validation_and_submission(self):
        run_dir = self.root / "run"
        with patch("ego_detection.experiment.check_training_environment"), \
             patch("ego_detection.experiment.prepare"), \
             patch("ego_detection.experiment.train"), \
             patch("ego_detection.experiment.infer") as inference, \
             patch("ego_detection.experiment.evaluate", return_value={"dataset_preprocessing": None}), \
             patch("ego_detection.experiment.export_submission"), \
             patch("ego_detection.experiment._manifest"):
            run_baseline(self.root / "config.py", run_dir, 1, self.root)

        self.assertEqual(inference.call_count, 2)
        self.assertEqual(inference.call_args_list[0].args, (run_dir, "val"))
        best_checkpoint = run_dir / "checkpoints/best.pth"
        self.assertEqual(inference.call_args_list[0].kwargs, {"checkpoint": best_checkpoint})
        inference.assert_called_with(run_dir, "test", checkpoint=best_checkpoint)

    def test_submission_contains_every_test_image(self):
        metadata = self.root / "test.json"
        data = json.loads(metadata.read_text())
        data["images"].append({"id": 4, "file_name": "test/4.jpg", "width": 100, "height": 80})
        metadata.write_text(json.dumps(data))
        predictions = self.root / "test_bbox.json"
        predictions.write_text(json.dumps([{"image_id": 3, "category_id": 7,
                                            "bbox": [10, 20, 30, 40], "score": 0.9}]))
        output = self.root / "submission.csv"
        result = export_submission(metadata, predictions, output)
        self.assertEqual((result["rows"], result["detections"]), (2, 1))
        self.assertTrue(validate_submission(metadata, output)["ok"])
        self.assertIn('4,[]', output.read_text())

    def test_submission_rejects_empty_model_output(self):
        predictions = self.root / "test_bbox.json"
        predictions.write_text("[]")
        output = self.root / "submission.csv"
        with self.assertRaisesRegex(ValueError, "no detections"):
            export_submission(self.root / "test.json", predictions, output)
        self.assertFalse(output.exists())

    def test_timestamped_pipeline_directory_and_record(self):
        moment = datetime.now().astimezone().replace(year=2026, month=9, day=23,
                                                      hour=19, minute=30, second=0)
        first = new_run_dir("faster_rcnn", at=moment, output_root=self.root)
        self.assertEqual(first, self.root / "20260923/faster_rcnn/202609231930")
        first.mkdir(parents=True)
        second = new_run_dir("faster_rcnn", at=moment, output_root=self.root)
        self.assertEqual(second.name, "202609231930-02")
        record = write_record(first, pipeline="faster_rcnn", parameters={"gpus": 4},
                              outputs={"submission": "submission.csv"}, status="completed",
                              started_at={"local": moment.isoformat(), "utc": moment.isoformat()})
        saved = json.loads(record.read_text())
        self.assertEqual(saved["parameters"]["gpus"], 4)
        self.assertEqual(saved["status"], "completed")
        self.assertIn("finished_at", saved)


class ImagePreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.output = self.root / "processed"
        (self.source / "images").mkdir(parents=True)
        (self.source / "dataset.yaml").write_text("names:\n  - box\nnc: 1\npath: ../data\n")
        categories = [{"id": 7, "name": "box"}]
        for index, (split, size) in enumerate((("train", (300, 400)),
                                               ("val", (1000, 900)),
                                               ("test", (600, 800))), start=1):
            name = f"{split}/{index}.png"
            path = self.source / "images" / name
            path.parent.mkdir(parents=True)
            image = Image.new("RGB", size, (100, 40, 20))
            image.putpixel((0, 0), (200, 150, 100))
            image.save(path)
            annotations = [] if split == "test" else [{"id": index, "image_id": index,
                "category_id": 7, "bbox": [10, 20, 30, 40], "area": 1200,
                "segmentation": [], "iscrowd": 0}]
            data = {"images": [{"id": index, "file_name": name,
                                "width": size[0], "height": size[1]}],
                    "categories": categories, "annotations": annotations}
            (self.source / f"{split}.json").write_text(json.dumps(data))

    def tearDown(self):
        self.temp.cleanup()

    def test_upscale_geometry_and_baseline_data_contract(self):
        record = preprocess_images(self.source, self.output)
        self.assertEqual(record["splits"]["train"]["upscaled_images"], 1)
        self.assertEqual(record["splits"]["val"]["upscaled_images"], 0)
        self.assertEqual((record["brightness"], record["contrast"], record["saturation"]),
                         (1.0, 1.0, 1.0))
        self.assertEqual((self.output / "images/val/2.png").read_bytes(),
                         (self.source / "images/val/2.png").read_bytes())
        for split, expected in (("train", (600, 800)), ("val", (1000, 900)),
                                ("test", (800, 1067))):
            data = json.loads((self.output / f"{split}.json").read_text())
            self.assertEqual(data["info"]["preprocessing"], {
                "method": "lanczos", "min_short_side": 800, "max_upscale": 2.0,
                "brightness": 1.0, "contrast": 1.0, "saturation": 1.0})
            image = data["images"][0]
            self.assertEqual((image["width"], image["height"]), expected)
            with Image.open(self.output / "images" / image["file_name"]) as processed:
                self.assertEqual(processed.size, expected)
        train = json.loads((self.output / "train.json").read_text())
        self.assertEqual(train["annotations"][0]["bbox"], [20, 40, 60, 80])
        self.assertEqual(train["annotations"][0]["area"], 4800)
        self.assertTrue(validate_dataset(self.output)["ok"])
        self.assertEqual(validate_dataset(self.output)["preprocessing"],
                         json.loads((self.output / "train.json").read_text())["info"]["preprocessing"])
        self.assertIn("path: .", (self.output / "dataset.yaml").read_text())
        self.assertEqual(json.loads((self.output / "preprocessing_record.json").read_text()), record)

    def test_color_adjustment_and_invalid_factor(self):
        with self.assertRaisesRegex(ValueError, "brightness"):
            preprocess_images(self.source, self.output, brightness=float("nan"))
        self.assertFalse(self.output.exists())
        record = preprocess_images(self.source, self.output, brightness=0,
                                   contrast=1.2, saturation=0.8)
        self.assertEqual((record["brightness"], record["contrast"], record["saturation"]),
                         (0, 1.2, 0.8))
        with Image.open(self.output / "images/val/2.png") as processed:
            self.assertEqual(processed.getpixel((0, 0)), (0, 0, 0))
        self.assertTrue(validate_dataset(self.output)["ok"])

        second_output = self.root / "color_adjusted"
        preprocess_images(self.source, second_output, contrast=1.2, saturation=0.8)
        with Image.open(second_output / "images/val/2.png") as processed:
            self.assertNotEqual(processed.getpixel((0, 0)), (200, 150, 100))

    def test_known_invalid_box_is_left_for_baseline_cleanup(self):
        path = self.source / "train.json"
        data = json.loads(path.read_text())
        data["annotations"][0]["bbox"][2] = 0
        data["annotations"][0]["area"] = 0
        path.write_text(json.dumps(data))
        record = preprocess_images(self.source, self.output)
        self.assertEqual(record["validation_errors"],
                         ["train: invalid annotation 1: bbox width and height must be positive"])
        derived = self.root / "derived_train.json"
        self.assertEqual(write_clean_train(self.output / "train.json", derived), [1])
        self.assertEqual(json.loads(derived.read_text())["annotations"], [])

    def test_baseline_cli_accepts_processed_data_root(self):
        preprocess_images(self.source, self.output)
        with patch.object(sys, "argv", ["ego-detection", "run-baseline", "--data-root",
                                        str(self.output)]), \
             patch("ego_detection.__main__.run_baseline", return_value={}) as baseline, \
             patch("builtins.print"):
            main()
        self.assertEqual(baseline.call_args.args[3], self.output)

    def test_failed_image_does_not_publish_dataset(self):
        (self.source / "images/test/3.png").write_bytes(b"invalid image")
        with self.assertRaises(Exception):
            preprocess_images(self.source, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".processed.tmp-*")), [])

    def test_inconsistent_preprocessing_metadata_is_rejected(self):
        preprocess_images(self.source, self.output)
        path = self.output / "val.json"
        data = json.loads(path.read_text())
        data["info"]["preprocessing"]["contrast"] = 1.2
        path.write_text(json.dumps(data))
        self.assertIn("preprocessing metadata differs across splits",
                      validate_dataset(self.output)["errors"])

    def test_prepared_experiment_and_metrics_keep_preprocessing(self):
        preprocessing = preprocess_images(self.source, self.output)
        expected = {key: preprocessing[key] for key in (
            "method", "min_short_side", "max_upscale", "brightness", "contrast", "saturation")}

        class AttrDict(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        class FakeConfig(AttrDict):
            @classmethod
            def fromfile(cls, _path):
                def dataloader():
                    return AttrDict(batch_size=1, num_workers=0, dataset=AttrDict(
                        data_prefix=AttrDict(img=""), metainfo=AttrDict(classes=())))
                return cls(class_head_path="model.bbox_head.num_classes",
                           model=AttrDict(bbox_head=AttrDict(num_classes=80)),
                           randomness=AttrDict(seed=3407, deterministic=False),
                           train_dataloader=dataloader(), val_dataloader=dataloader(),
                           test_dataloader=dataloader(), val_evaluator=AttrDict(ann_file=""),
                           test_evaluator=AttrDict(ann_file="", outfile_prefix=""),
                           train_cfg=AttrDict(max_epochs=1),
                           optim_wrapper=AttrDict(optimizer={"type": "SGD"}),
                           param_scheduler=[])

            def dump(self, path):
                Path(path).write_text("# test config\n")

        run_dir = self.root / "run"
        with patch("ego_detection.experiment._require_mm", return_value=FakeConfig), \
             patch("ego_detection.experiment.environment_text", return_value="test\n"), \
             patch("ego_detection.experiment.subprocess.run") as command:
            command.return_value.stdout = "test packages\n"
            prepare(self.root / "model.py", run_dir, 1, self.output)
        parameters = json.loads((run_dir / "parameters.json").read_text())
        manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(parameters["dataset_preprocessing"], expected)
        self.assertEqual(manifest["dataset_preprocessing"], expected)
        self.assertEqual(json.loads((run_dir / "data_validation.json").read_text())["preprocessing"],
                         expected)

        metric_text = ("Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.700\n"
                       "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.800\n"
                       "Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.600\n"
                       "box: 0.700\n")
        with patch("ego_detection.experiment.validate_predictions",
                   return_value={"ok": True, "detections": 1, "errors": []}), \
             patch("ego_detection.experiment.subprocess.run") as command:
            command.return_value.returncode = 0
            command.return_value.stdout = metric_text
            command.return_value.stderr = ""
            metrics = evaluate(run_dir, self.output)
        self.assertEqual(metrics["dataset_preprocessing"], expected)
        self.assertEqual(json.loads((run_dir / "logs/metrics.json").read_text())
                         ["dataset_preprocessing"], expected)
        val_path = self.output / "val.json"
        val_data = json.loads(val_path.read_text())
        val_data["info"]["preprocessing"]["contrast"] = 1.4
        val_path.write_text(json.dumps(val_data))
        with self.assertRaisesRegex(ValueError, "differs from the prepared experiment"):
            evaluate(run_dir, self.output)


class Yolo26Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.data = self.root / "data"
        self.run = self.root / "run"
        self.config = Path(__file__).resolve().parents[1] / "configs/baseline/yolo26s_20e.yaml"
        self.ids = {split: 2**53 + i for i, split in enumerate(("train", "val", "test"), 1)}
        self.data.mkdir()
        for split, image_id in self.ids.items():
            images = self.data / "images" / split
            images.mkdir(parents=True)
            Image.new("RGB", (100, 80), "white").save(images / f"{image_id}.png")
            coco = {"images": [{"id": image_id, "file_name": f"{split}/{image_id}.png",
                                 "width": 100, "height": 80}],
                    "categories": [{"id": 7, "name": "box"}, {"id": 3, "name": "pillow"}],
                    "annotations": [] if split == "test" else [
                        {"id": image_id, "image_id": image_id, "category_id": 7,
                         "bbox": [10, 20, 30, 40]}]}
            (self.data / f"{split}.json").write_text(json.dumps(coco))
            if split != "test":
                folder = self.data / "labels" / split
                folder.mkdir(parents=True)
                (folder / f"{image_id}.txt").write_text("1 0.25 0.5 0.3 0.5\n")
        (self.data / "dataset.yaml").write_text("path: ../data\nnames:\n  - pillow\n  - box\nnc: 2\n")

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, gpus=1, data=None):
        from ego_detection.yolo26 import prepare_yolo

        return prepare_yolo(self.config, self.run, gpus, data or self.data)

    def test_yolo_p2_architecture_has_four_detection_scales(self):
        from ultralytics import YOLO

        self.prepare()
        params = json.loads((self.run / "parameters.json").read_text())
        model = YOLO(params["architecture"], task="detect")
        self.assertEqual(model.model.stride.tolist(), [4.0, 8.0, 16.0, 32.0])
        self.assertEqual(model.model.model[-1].nl, 4)

    def test_yolo_labels_clip_drop_and_reject_mismatch(self):
        from ego_detection.yolo26_data import clean_labels

        rows = [[1, 0.05, 0.5, 0.2, 0.5], [0, 0.5, 0.5, 0, 0.5], [1, 1.3, 0.5, 0.02, 0.1]]
        text = "\n".join(" ".join(map(str, row)) for row in rows)
        cleaned, stats = clean_labels(text, rows, 2)
        self.assertEqual(stats["retained_boxes"], 1)
        self.assertEqual(stats["dropped_boxes"], 2)
        self.assertEqual(stats["clipped_boxes"], 2)
        self.assertEqual(list(map(float, cleaned.split())), [1, 0.075, 0.5, 0.15, 0.5])
        self.assertEqual(clean_labels("", [], 2)[0], "")
        with self.assertRaisesRegex(ValueError, "differ"):
            clean_labels("1 0.2 0.5 0.3 0.5", [[1, 0.25, 0.5, 0.3, 0.5]], 2)
        for bad in ("1 nan 0.5 0.3 0.5", "2 0.25 0.5 0.3 0.5", "0.5 0.25 0.5 0.3 0.5"):
            with self.assertRaises(ValueError):
                clean_labels(bad, [], 2)

    def test_yolo_prepare_keeps_source_and_records_mapping_and_batches(self):
        import yaml

        before = {str(p): p.read_bytes() for p in self.data.rglob("*") if p.is_file()}
        self.prepare(4)
        params = json.loads((self.run / "parameters.json").read_text())
        configured_batch = yaml.safe_load(self.config.read_text())["per_gpu_batch_size"]
        self.assertEqual((params["per_gpu_batch_size"], params["global_batch_size"]),
                         (configured_batch, configured_batch * 4))
        architecture = Path(params["architecture"])
        self.assertEqual(architecture, self.run / "yolo26s-p2.yaml")
        self.assertEqual(architecture.read_bytes(),
                         (self.config.parent / "_base_/yolo26-p2.yaml").read_bytes())
        fingerprints = json.loads((self.run / "dataset_fingerprint.json").read_text())
        self.assertIn(architecture.name, fingerprints)
        manifest = json.loads((self.run / "manifest.json").read_text())
        for record in (params, manifest):
            self.assertIs(record["p2_enabled"], True)
            self.assertEqual(record["detection_strides"], [4, 8, 16, 32])
        mapping = json.loads((self.run / "category_mapping.json").read_text())
        self.assertEqual(mapping["to_dataset"], {"0": 3, "1": 7})
        dataset = yaml.safe_load((self.run / "derived_data/dataset.yaml").read_text())
        self.assertEqual(dataset["path"], str(self.run / "derived_data"))
        self.assertEqual(dataset["names"], ["pillow", "box"])
        links = list((self.run / "derived_data/images").rglob("*.png"))
        self.assertEqual(len(links), 3)
        self.assertTrue(all(p.is_symlink() for p in links))
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.data.rglob("*") if p.is_file()})
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_yolo_legacy_architecture_records_no_p2(self):
        import yaml
        from ego_detection.yolo26 import prepare_yolo

        config = yaml.safe_load(self.config.read_text())
        config.pop("architecture")
        legacy = self.root / "legacy.yaml"
        legacy.write_text(yaml.safe_dump(config))
        prepare_yolo(legacy, self.run, 1, self.data)
        for name in ("parameters.json", "manifest.json"):
            record = json.loads((self.run / name).read_text())
            self.assertIs(record["p2_enabled"], False)
            self.assertEqual(record["detection_strides"], [8, 16, 32])

    def test_yolo_local_checkpoint_preserves_p2_metadata_and_initialization(self):
        import yaml
        from unittest.mock import Mock
        from ego_detection.yolo26 import _train_worker, prepare_yolo
        from ego_detection.egoobjects_data import file_sha256
        from types import SimpleNamespace

        checkpoint = self.root / "best.pt"
        checkpoint.write_bytes(b"trained P2 checkpoint")
        config = yaml.safe_load(self.config.read_text())
        config.pop("architecture")
        config["model"] = str(checkpoint)
        local = self.root / "finetune.yaml"
        local.write_text(yaml.safe_dump(config))
        fake = Mock()
        fake.names = {0: "pillow", 1: "box"}
        fake.model.stride.tolist.return_value = [4.0, 8.0, 16.0, 32.0]
        fake.model.yaml = {"nc": 2, "scale": "s"}
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=fake))}):
            prepare_yolo(local, self.run, 1, self.data)
        for filename in ("parameters.json", "manifest.json"):
            record = json.loads((self.run / filename).read_text())
            self.assertTrue(record["p2_enabled"])
            self.assertEqual(record["detection_strides"], [4, 8, 16, 32])
            self.assertIsNone(record["architecture"])
        initialized = json.loads((self.run / "initialization_checkpoint.json").read_text())
        self.assertEqual(initialized["sha256"], file_sha256(checkpoint))
        params = json.loads((self.run / "parameters.json").read_text())
        constructor = Mock(return_value=fake)
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=constructor)}), \
             patch("ego_detection.yolo26.cached_pretrained_checkpoint") as cache:
            _train_worker(self.run, params)
        constructor.assert_called_once_with(str(checkpoint), task="detect")
        cache.assert_not_called()
        self.assertNotIn("pretrained", fake.train.call_args.kwargs)
        checkpoint.write_bytes(b"replaced checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            _train_worker(self.run, params)

    def test_yolo_checkpoint_metadata_rejects_unsupported_scales(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import _checkpoint_detection_metadata

        fake = Mock()
        fake.model.stride.tolist.return_value = [8.0, 16.0, 64.0]
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: fake)}):
            with self.assertRaisesRegex(ValueError, "unsupported.*strides"):
                _checkpoint_detection_metadata(self.root / "best.pt")

    def test_yolo_prepare_cleans_invalid_train_annotation_only_in_run(self):
        path = self.data / "train.json"
        data = json.loads(path.read_text())
        data["annotations"].append({"id": 482256, "image_id": self.ids["train"],
                                    "category_id": 3, "bbox": [-10, 0, 0, 80]})
        path.write_text(json.dumps(data))
        label = self.data / f"labels/train/{self.ids['train']}.txt"
        label.write_text(label.read_text() + "0 -0.1 0.5 0 1\n")
        before = path.read_bytes(), label.read_bytes()
        self.prepare()
        self.assertEqual((path.read_bytes(), label.read_bytes()), before)
        cleaned = json.loads((self.run / "derived_data/train.json").read_text())
        self.assertEqual(len(cleaned["annotations"]), 1)
        manifest = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual(manifest["dropped_train_annotation_ids"], [482256])

    def test_yolo_prepare_records_missing_labels_failure(self):
        (self.data / f"labels/val/{self.ids['val']}.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing YOLO labels"):
            self.prepare()
        manifest = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual((manifest["status"], manifest["failed_stage"]), ("failed", "prepare"))

    def test_yolo_preprocessed_labels_and_metadata(self):
        processed = self.root / "processed"
        result = preprocess_images(self.data, processed, brightness=1.1)
        self.assertEqual(result["copied_yolo_label_files"], 2)
        for split in ("train", "val"):
            relative = f"labels/{split}/{self.ids[split]}.txt"
            self.assertEqual((processed / relative).read_bytes(), (self.data / relative).read_bytes())
        self.prepare(data=processed)
        params = json.loads((self.run / "parameters.json").read_text())
        self.assertEqual(params["dataset_preprocessing"]["brightness"], 1.1)

    def test_yolo_legacy_preprocessing_can_reuse_checked_original_labels(self):
        import shutil
        from ego_detection.yolo26_data import label_root

        processed = self.root / "processed"
        preprocess_images(self.data, processed)
        shutil.rmtree(processed / "labels")
        self.assertEqual(label_root(processed), self.data / "labels")
        self.prepare(data=processed)

    def test_yolo_predictions_preserve_large_ids_and_category_ids(self):
        from types import SimpleNamespace
        from ego_detection.yolo26 import result_predictions

        def tensor(values):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))

        result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=tensor([[10., 20., 40., 60.], [1., 2., 1., 3.], [10., 20., 40., 60.]]),
            cls=tensor([1., 0., 1.]), conf=tensor([0.9, 0.8, 0.9])))
        items = result_predictions(result, self.ids["val"], {0: 3, 1: 7})
        self.assertEqual(items, [{"image_id": self.ids["val"], "category_id": 7,
                                 "bbox": [10., 20., 30., 40.], "score": 0.9}])
        self.assertIs(type(items[0]["image_id"]), int)
        result.boxes.cls = tensor([2., 0., 1.])
        with self.assertRaisesRegex(ValueError, "unknown predicted class"):
            result_predictions(result, self.ids["val"], {0: 3, 1: 7})

    def test_yolo_worker_multi_gpu_uses_global_batch(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import _train_worker

        self.prepare(4)
        params = json.loads((self.run / "parameters.json").read_text())
        checkpoint = self.root / "trusted.pt"
        checkpoint.write_bytes(b"checkpoint")
        params["model"] = str(checkpoint)
        model = Mock()
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            _train_worker(self.run, params)
        kwargs = model.train.call_args.kwargs
        self.assertEqual(kwargs["batch"], params["per_gpu_batch_size"] * 4)
        self.assertEqual(kwargs["device"], [0, 1, 2, 3])
        self.assertEqual(kwargs["epochs"], 20)
        self.assertEqual(kwargs["name"], "ultralytics")
        self.assertEqual(kwargs["pretrained"], str(checkpoint.resolve()))

    def test_yolo_pretrained_cache_reused_across_runs(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import _train_worker

        self.prepare(1)
        params = json.loads((self.run / "parameters.json").read_text())
        cache = self.root / "shared_weights"
        second_run = self.root / "second_run"
        second_run.mkdir()

        def download(path):
            Path(path).write_bytes(b"complete checkpoint")
            return path

        downloader = Mock(side_effect=download)
        constructor = Mock(return_value=Mock())
        with patch.dict(os.environ, {"EGO_YOLO_WEIGHTS_DIR": str(cache)}), \
             patch.dict(sys.modules, {
                 "ultralytics": SimpleNamespace(YOLO=constructor),
                 "ultralytics.utils.downloads": SimpleNamespace(attempt_download_asset=downloader)}):
            _train_worker(self.run, params)
            _train_worker(second_run, params)
        self.assertEqual(downloader.call_count, 1)
        checkpoint = cache / params["model"]
        self.assertEqual(checkpoint.read_bytes(), b"complete checkpoint")
        self.assertEqual(constructor.call_args.args[0], str(self.run / "yolo26s-p2.yaml"))
        self.assertEqual(constructor.return_value.train.call_args.kwargs["pretrained"], str(checkpoint))
        first = json.loads((self.run / "pretrained_checkpoint.json").read_text())
        second = json.loads((second_run / "pretrained_checkpoint.json").read_text())
        self.assertEqual(first, second)
        self.assertEqual(first["path"], str(checkpoint))

    def test_yolo_pretrained_cache_does_not_publish_failed_download(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import cached_pretrained_checkpoint

        cache = self.root / "shared_weights"

        def fail(path):
            Path(path).write_bytes(b"partial")
            raise ConnectionError("download interrupted")

        def succeed(path):
            Path(path).write_bytes(b"complete checkpoint")
            return path

        downloader = Mock(side_effect=fail)
        with patch.dict(os.environ, {"EGO_YOLO_WEIGHTS_DIR": str(cache)}), \
             patch.dict(sys.modules, {"ultralytics.utils.downloads":
                                     SimpleNamespace(attempt_download_asset=downloader)}):
            with self.assertRaisesRegex(ConnectionError, "interrupted"):
                cached_pretrained_checkpoint("yolo26m.pt")
            self.assertFalse((cache / "yolo26m.pt").exists())
            self.assertEqual(list(cache.glob(".yolo26m.pt-*")), [])
            downloader.side_effect = succeed
            checkpoint = cached_pretrained_checkpoint("yolo26m.pt")
            self.assertEqual(checkpoint.read_bytes(), b"complete checkpoint")

    def test_yolo_pretrained_cache_serializes_concurrent_downloads(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import cached_pretrained_checkpoint

        barrier = Barrier(2)

        def download(path):
            Path(path).write_bytes(b"complete checkpoint")
            return path

        def resolve():
            barrier.wait(timeout=5)
            return cached_pretrained_checkpoint("yolo26x.pt")

        downloader = Mock(side_effect=download)
        with patch.dict(os.environ, {"EGO_YOLO_WEIGHTS_DIR": str(self.root / "shared_weights")}), \
             patch.dict(sys.modules, {"ultralytics.utils.downloads":
                                     SimpleNamespace(attempt_download_asset=downloader)}), \
             ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(resolve) for _ in range(2)]
            checkpoints = [future.result(timeout=10) for future in futures]
        self.assertEqual(checkpoints[0], checkpoints[1])
        self.assertEqual(downloader.call_count, 1)

    def test_yolo_train_and_infer_default_to_best_checkpoint(self):
        from ego_detection.yolo26 import train_yolo, infer_yolo

        self.prepare()

        def train_command(command, log_path, cwd):
            folder = self.run / "ultralytics/weights"
            folder.mkdir(parents=True)
            for name in ("best", "last"):
                (folder / f"{name}.pt").write_bytes(name.encode())
            log_path.write_text("optimizer: AdamW(lr=0.001)\n")

        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=train_command):
            best = train_yolo(self.run, 1)
        self.assertEqual(best.name, "best.pt")
        self.assertEqual(best.read_bytes(), b"best")
        with self.assertRaisesRegex(FileExistsError, "training outputs already exist"):
            train_yolo(self.run, 1)
        with self.assertRaisesRegex(ValueError, "GPU count"):
            train_yolo(self.run, 2)

        def infer_command(command, log_path, cwd):
            self.assertEqual(command[-1], str(best))
            (self.run / "predictions/val.bbox.json").write_text("[]")

        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=infer_command):
            infer_yolo(self.run, "val")
        manifest = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "val_predicted")

    def test_yolo_infer_override_preserves_saved_parameters_and_records_effective_predict(self):
        from ego_detection.yolo26 import infer_yolo

        self.prepare()
        checkpoint = self.run / "checkpoints/best.pt"
        checkpoint.write_bytes(b"best")
        original = (self.run / "parameters.json").read_bytes()

        def infer_command(command, log_path, cwd):
            self.assertEqual(command[command.index("--split") + 1], "test")
            predict_path = Path(command[command.index("--predict-json") + 1])
            predict = json.loads(predict_path.read_text())
            self.assertEqual(predict["imgsz"], 1280)
            self.assertEqual(predict["conf"], 0.05)
            self.assertEqual(predict["batch"], 64)
            (self.run / "predictions/test.bbox.json").write_text("[]")

        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=infer_command):
            infer_yolo(self.run, "test", predict_overrides={"imgsz": 1280, "conf": 0.05})
        self.assertEqual((self.run / "parameters.json").read_bytes(), original)
        manifest = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual(manifest["infer_test_predict"]["imgsz"], 1280)
        self.assertIn("--predict-json", manifest["infer_test_command"])
        with patch("ego_detection.yolo26.check_yolo_environment") as check:
            with self.assertRaisesRegex(ValueError, "runner-owned"):
                infer_yolo(self.run, "test", predict_overrides={"device": 1})
            with self.assertRaisesRegex(ValueError, "positive integer"):
                infer_yolo(self.run, "test", predict_overrides={"imgsz": 0})
            check.assert_not_called()

    def test_yolo_train_inference_is_isolated_and_preserves_source_run(self):
        from ego_detection.yolo26 import infer_yolo

        self.prepare()
        checkpoint = self.run / "checkpoints/best.pt"
        checkpoint.write_bytes(b"best")
        before = {name: (self.run/name).read_bytes() for name in ("manifest.json", "parameters.json")}
        out = self.root / "train-diagnostics"
        detection = {"names": {0: "pillow", 1: "box"}, "detection_strides": [4,8,16,32]}
        def worker(command, log_path, cwd):
            self.assertEqual(command[command.index("--split")+1], "train")
            self.assertEqual(Path(command[command.index("--output-dir")+1]), out)
            (out/"predictions/train.bbox.json").write_text("[]")
            log_path.write_text("inference only")
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._checkpoint_detection_metadata", return_value=detection), \
             patch("ego_detection.yolo26._run_logged", side_effect=worker):
            result = infer_yolo(self.run, "train", out_dir=out)
        self.assertEqual(result, out/"predictions/train.bbox.json")
        self.assertTrue(all((self.run/name).read_bytes()==content for name,content in before.items()))
        self.assertEqual(json.loads((out/"manifest.json").read_text())["status"], "completed")
        with self.assertRaisesRegex(ValueError, "independent"):
            infer_yolo(self.run, "train")
        with self.assertRaises(FileExistsError):
            infer_yolo(self.run, "train", out_dir=out)

    def test_yolo_isolated_inference_rejects_stale_metadata_and_bad_output(self):
        from ego_detection.yolo26 import infer_yolo

        self.prepare()
        (self.run/"checkpoints/best.pt").write_bytes(b"best")
        with self.assertRaisesRegex(ValueError, "outside"):
            infer_yolo(self.run, "train", out_dir=self.run/"new-output")
        metadata=self.data/"train.json"
        metadata.write_text(metadata.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            infer_yolo(self.run, "train", out_dir=self.root/"stale")
        self.assertFalse((self.root/"stale").exists())

    def test_yolo_train_inference_cli_passes_independent_output(self):
        out = self.root/"independent"
        with patch.object(sys, "argv", ["ego-detection", "infer-yolo26", "--run-dir", str(self.run),
                                         "--split", "train", "--out-dir", str(out)]), \
             patch("ego_detection.yolo26.infer_yolo") as inference, patch("builtins.print"):
            main()
        inference.assert_called_once_with(self.run, "train", None, {}, out_dir=out)

    def test_yolo_pipeline_exports_real_submission_and_records_failure(self):
        from ego_detection.yolo26 import run_yolo

        events = []

        def infer(run, split):
            events.append(f"infer_{split}")
            path = run / f"predictions/{split}.bbox.json"
            path.write_text(json.dumps([{"image_id": self.ids[split], "category_id": 7,
                                         "bbox": [10, 20, 30, 40], "score": 0.9}]))
            return path

        metrics = {"bbox_mAP_50_95": 0.5, "dataset_preprocessing": None}
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26.train_yolo", side_effect=lambda *_: events.append("train")), \
             patch("ego_detection.yolo26.infer_yolo", side_effect=infer), \
             patch("ego_detection.yolo26.evaluate", side_effect=lambda *_: events.append("evaluate") or metrics):
            result = run_yolo(self.config, self.run, 1, self.data)
        self.assertEqual(events, ["train", "infer_val", "evaluate", "infer_test"])
        self.assertTrue(validate_submission(self.data / "test.json", Path(result["submission"]))["ok"])
        self.assertEqual(json.loads((self.run / "manifest.json").read_text())["status"], "completed")
        failed_run = self.root / "failed-run"
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26.train_yolo", side_effect=RuntimeError("training failed")):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                run_yolo(self.config, failed_run, 1, self.data)
        state = json.loads((failed_run / "manifest.json").read_text())
        self.assertEqual((state["status"], state["failed_stage"]), ("failed", "train"))

    def test_yolo_cli_passes_config_and_data_root(self):
        with patch.object(sys, "argv", ["ego-detection", "run-yolo26", "--data-root", str(self.data),
                                      "--gpus", "4"]), \
             patch("ego_detection.yolo26.run_yolo", return_value={}) as run, patch("builtins.print"):
            main()
        self.assertEqual(run.call_args.args, (self.config, None, 4, self.data))

    def test_yolo_submission_cli_defaults_and_overrides(self):
        from ego_detection.experiment import DATA_ROOT

        with patch.object(sys, "argv", ["ego-detection", "submit-yolo26", "--run-dir", str(self.run)]), \
             patch("ego_detection.yolo26.submit_yolo", return_value={}) as submit, patch("builtins.print"):
            main()
        submit.assert_called_once_with(self.run, DATA_ROOT, None, {})
        out = self.root / "submission"
        with patch.object(sys, "argv", ["ego-detection", "submit-yolo26", "--run-dir", str(self.run),
                                      "--data-root", str(self.data), "--out-dir", str(out),
                                      "--predict.imgsz=1280", "--predict.conf", "0.01"]), \
             patch("ego_detection.yolo26.submit_yolo", return_value={}) as submit, patch("builtins.print"):
            main()
        submit.assert_called_once_with(self.run, self.data, out, {"imgsz": 1280, "conf": 0.01})

    def test_yolo_submission_preflight_rejects_bad_inputs(self):
        from ego_detection.yolo26 import submit_yolo

        self.prepare()
        with self.assertRaisesRegex(FileNotFoundError, "best.pt"):
            submit_yolo(self.run, self.data)
        weights = self.run / "ultralytics/weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"best")
        metadata = self.data / "test.json"
        original = metadata.read_text()
        for kind in ("category", "duplicate_id", "unsafe_path", "missing_image"):
            with self.subTest(kind=kind):
                data = json.loads(original)
                if kind == "category":
                    data["categories"][0]["name"] = "wrong"
                elif kind == "duplicate_id":
                    data["images"].append(data["images"][0])
                else:
                    data["images"][0]["file_name"] = "../escape.png" if kind == "unsafe_path" else "missing.png"
                metadata.write_text(json.dumps(data))
                with patch("ego_detection.yolo26.check_yolo_environment") as check:
                    with self.assertRaises(ValueError):
                        submit_yolo(self.run, self.data)
                    check.assert_not_called()
                self.assertFalse((self.run / "competition_submission").exists())
        metadata.write_text(original)
        with patch("ego_detection.yolo26.check_yolo_environment") as check:
            with self.assertRaisesRegex(ValueError, "runner-owned"):
                submit_yolo(self.run, self.data, predict_overrides={"device": "cpu"})
            with self.assertRaisesRegex(ValueError, "must not contain"):
                submit_yolo(self.run, self.data, self.run)
            with self.assertRaisesRegex(ValueError, "outside the competition dataset"):
                submit_yolo(self.run, self.data, self.data / "submission")
            check.assert_not_called()

    def test_yolo_submission_records_failures_without_publishing_csv(self):
        from ego_detection.yolo26 import submit_yolo

        self.prepare()
        (self.run / "checkpoints/best.pt").write_bytes(b"best")
        original_manifest = (self.run / "manifest.json").read_bytes()
        for kind, stage in (("worker", "infer_test"), ("unknown_image", "validate_predictions"),
                            ("empty", "export_submission")):
            out = self.root / kind
            def infer(command, log_path, cwd):
                if kind == "worker":
                    raise RuntimeError("inference failed")
                records = [] if kind == "empty" else [
                    {"image_id": -1, "category_id": 7, "bbox": [1, 2, 3, 4], "score": 0.9}]
                (out / "predictions/test.bbox.json").write_text(json.dumps(records))
            with self.subTest(kind=kind), patch("ego_detection.yolo26.check_yolo_environment"), \
                 patch("ego_detection.yolo26._run_logged", side_effect=infer):
                with self.assertRaises((ValueError, RuntimeError)):
                    submit_yolo(self.run, self.data, out)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual((summary["status"], summary["failed_stage"]), ("failed", stage))
            self.assertFalse((out / "submission.csv").exists())
        self.assertEqual((self.run / "manifest.json").read_bytes(), original_manifest)

    def test_yolo_submission_reserves_output_directory_exclusively(self):
        from ego_detection.yolo26 import submit_yolo

        self.prepare()
        (self.run / "checkpoints/best.pt").write_bytes(b"best")
        out = self.root / "racing-submission"
        def competing_run(*_):
            out.mkdir()
            (out / "predict.json").write_text('{"owner": "other run"}')
        with patch("ego_detection.yolo26.check_yolo_environment", side_effect=competing_run), \
             patch("ego_detection.yolo26._run_logged") as infer:
            with self.assertRaises(FileExistsError):
                submit_yolo(self.run, self.data, out)
        infer.assert_not_called()
        self.assertEqual((out / "predict.json").read_text(), '{"owner": "other run"}')

    def test_yolo_submission_rejects_inputs_changed_during_inference(self):
        from ego_detection.yolo26 import submit_yolo

        self.prepare()
        checkpoint = self.run / "checkpoints/best.pt"
        checkpoint.write_bytes(b"best")
        metadata = self.data / "test.json"
        original = metadata.read_text()
        for kind in ("metadata", "checkpoint"):
            with self.subTest(kind=kind):
                metadata.write_text(original)
                checkpoint.write_bytes(b"best")
                out = self.root / f"changed-{kind}"
                def infer(command, log_path, cwd):
                    prediction = [{"image_id": self.ids["test"], "category_id": 7,
                                   "bbox": [10, 20, 30, 40], "score": 0.9}]
                    (out / "predictions/test.bbox.json").write_text(json.dumps(prediction))
                    if kind == "metadata":
                        metadata.write_text(original + "\n")
                    else:
                        checkpoint.write_bytes(b"new best")
                with patch("ego_detection.yolo26.check_yolo_environment"), \
                     patch("ego_detection.yolo26._run_logged", side_effect=infer):
                    with self.assertRaisesRegex(ValueError, "changed during inference"):
                        submit_yolo(self.run, self.data, out)
                self.assertFalse((out / "submission.csv").exists())
                state = json.loads((out / "summary.json").read_text())
                self.assertEqual((state["status"], state["failed_stage"]), ("failed", "validate_inputs"))

    def test_yolo_infer_cli_parses_prediction_overrides(self):
        with patch.object(sys, "argv", ["ego-detection", "infer-yolo26", "--run-dir",
                                      str(self.run), "--split", "test", "--predict.imgsz=1280",
                                      "--predict.conf", "0.05"]), \
             patch("ego_detection.yolo26.infer_yolo", return_value=self.run / "predictions/test.bbox.json") as infer, \
             patch("builtins.print"):
            main()
        infer.assert_called_once_with(self.run, "test", None, {"imgsz": 1280, "conf": 0.05})
        with patch.object(sys, "argv", ["ego-detection", "infer-yolo26", "--run-dir",
                                      str(self.run), "--split", "test", "--predict.imgsz=640",
                                      "--predict.imgsz=1280"]), \
             self.assertRaises(SystemExit):
            main()

    def test_yolo_sweep_config_inherits_predict_and_rejects_bad_variants(self):
        from ego_detection.yolo26 import load_inference_sweep

        path = self.root / "sweep.yaml"
        path.write_text("variants:\n  - name: p640\n    predict: {imgsz: 640}\n"
                        "  - name: p960\n    predict: {imgsz: 960}\n")
        variants = load_inference_sweep(path, {"imgsz": 640, "batch": 8,
                                               "conf": 0.001, "max_det": 100})
        self.assertEqual([item["predict"]["imgsz"] for item in variants], [640, 960])
        self.assertEqual(variants[1]["predict"]["conf"], 0.001)
        self.assertEqual(variants[1]["predict"]["max_det"], 100)
        path.write_text("variants:\n  - name: repeat\n    predict: {imgsz: 640}\n"
                        "  - name: repeat\n    predict: {imgsz: 960}\n")
        with self.assertRaisesRegex(ValueError, "duplicate variant"):
            load_inference_sweep(path, {"batch": 8})
        path.write_text("variants:\n  - name: unsafe\n    predict: {device: 1}\n")
        with self.assertRaisesRegex(ValueError, "runner-owned"):
            load_inference_sweep(path, {"batch": 8})

    def test_yolo_sweep_cli_passes_paths(self):
        config, out = self.root / "variants.yaml", self.root / "sweep"
        with patch.object(sys, "argv", ["ego-detection", "sweep-yolo26", "--run-dir",
                                      str(self.run), "--sweep-config", str(config),
                                      "--data-root", str(self.data), "--out-dir", str(out)]), \
             patch("ego_detection.yolo26.sweep_yolo", return_value={}) as sweep, \
             patch("builtins.print"):
            main()
        sweep.assert_called_once_with(self.run, config, self.data, out)

    def test_yolo_sweep_course_evaluator_writes_isolated_size_metrics(self):
        from types import SimpleNamespace
        from ego_detection.experiment import evaluate_prediction_file

        self.prepare()
        out = self.root / "variant"
        (out / "logs").mkdir(parents=True)
        (out / "evaluation").mkdir()
        (out / "predictions").mkdir()
        prediction = out / "predictions/val.bbox.json"
        prediction.write_text(json.dumps([{"image_id": self.ids["val"], "category_id": 7,
                                           "bbox": [10, 20, 30, 40], "score": 0.9}]))
        lines = [
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.874",
            "Average Precision  (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.977",
            "Average Precision  (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.940",
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.719",
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.742",
            "Average Precision  (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.891",
            "pillow: 0.8867", "box: 0.8653",
        ]
        with patch("ego_detection.experiment.subprocess.run",
                   return_value=SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr="")):
            metrics = evaluate_prediction_file(self.data / "val.json", prediction, out)
        self.assertEqual((metrics["bbox_AP_small"], metrics["bbox_AP_medium"],
                          metrics["bbox_AP_large"]), (0.719, 0.742, 0.891))
        self.assertTrue((out / "evaluation/val_metrics.txt").is_file())
        self.assertEqual(json.loads((out / "logs/metrics.json").read_text())["bbox_AP75"], 0.94)
        self.assertIn("box", (out / "evaluation/per_class_ap.csv").read_text())
        self.assertFalse((self.run / "evaluation/val_metrics.txt").exists())

    def test_yolo_sweep_isolates_outputs_and_reuses_local_best(self):
        from ego_detection.yolo26 import sweep_yolo

        self.prepare()
        weights = self.run / "ultralytics/weights"
        weights.mkdir(parents=True)
        best = weights / "best.pt"
        best.write_bytes(b"saved best")
        (self.run / "checkpoints/best.pt").symlink_to(self.root / "missing-server-best.pt")
        original = {name: (self.run / name).read_bytes() for name in
                    ("manifest.json", "parameters.json", "predictions/val.bbox.json")
                    if (self.run / name).is_file()}
        config = self.root / "sweep.yaml"
        config.write_text("variants:\n  - name: p640\n    predict: {imgsz: 640}\n"
                          "  - name: p800\n    predict: {imgsz: 800}\n")
        out = self.root / "sweep"
        metric = {"bbox_mAP_50_95": 0.8, "bbox_AP50": 0.9, "bbox_AP75": 0.7,
                  "bbox_AP_small": 0.6, "bbox_AP_medium": 0.7, "bbox_AP_large": 0.9,
                  "per_class": {"pillow": 0.8, "box": 0.8}}

        def infer(command, log_path, cwd):
            self.assertEqual(command[command.index("--checkpoint") + 1], str(best))
            directory = Path(command[command.index("--output-dir") + 1])
            self.assertEqual(command[command.index("--data-root") + 1], str(self.data))
            pred = [{"image_id": self.ids["val"], "category_id": 7,
                     "bbox": [10, 20, 30, 40], "score": 0.9}]
            (directory / "predictions/val.bbox.json").write_text(json.dumps(pred))
            log_path.write_text("mock inference\n")

        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=infer), \
             patch("ego_detection.yolo26.evaluate_prediction_file", return_value=metric) as evaluate_variant:
            summary = sweep_yolo(self.run, config, self.data, out)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual([item["name"] for item in summary["variants"]], ["p640", "p800"])
        self.assertEqual(evaluate_variant.call_count, 2)
        self.assertTrue((out / "summary.csv").is_file())
        self.assertEqual(json.loads((out / "p800/predict.json").read_text())["conf"], 0.001)
        self.assertEqual(original, {name: (self.run / name).read_bytes() for name in original})
        with self.assertRaises(FileExistsError):
            sweep_yolo(self.run, config, self.data, out)
        (self.data / "val.json").write_text((self.data / "val.json").read_text() + " ")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            sweep_yolo(self.run, config, self.data, self.root / "new-sweep")
        self.assertFalse((self.root / "new-sweep").exists())

    def test_yolo_sweep_failure_leaves_source_run_unchanged(self):
        from ego_detection.yolo26 import sweep_yolo

        self.prepare()
        weights = self.run / "ultralytics/weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"saved best")
        config = self.root / "sweep.yaml"
        config.write_text("variants:\n  - name: p640\n    predict: {imgsz: 640}\n")
        before = (self.run / "manifest.json").read_bytes()
        out = self.root / "failed-sweep"
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=RuntimeError("inference failed")):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                sweep_yolo(self.run, config, self.data, out)
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "failed")
        self.assertEqual((self.run / "manifest.json").read_bytes(), before)

    def test_yolo_sweep_worker_uses_local_images_with_historical_paths(self):
        from types import SimpleNamespace
        from ego_detection.yolo26 import _predict_worker

        self.prepare()
        (self.root / "best.pt").write_bytes(b"test weights")
        params = json.loads((self.run / "parameters.json").read_text())
        params["dataset_yaml"] = "/missing-training-host/dataset.yaml"
        out = self.root / "variant"
        (out / "predictions").mkdir(parents=True)
        (out / "evaluation").mkdir()

        class EmptyBoxes:
            def __len__(self):
                return 0

            def cpu(self):
                return self

            def tolist(self):
                return []

        boxes = EmptyBoxes()
        boxes.xyxy = boxes.cls = boxes.conf = boxes

        class Predictor:
            names = {0: "pillow", 1: "box"}

            def predict(self, **kwargs):
                self.assert_not_used = kwargs
                return iter([SimpleNamespace(path=p, boxes=boxes) for p in kwargs["source"]])

        model = Predictor()
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            _predict_worker(self.run, params, "val", self.root / "best.pt", out,
                            {"imgsz": 800, "batch": 8}, self.data)
        self.assertEqual(model.assert_not_used["imgsz"], 800)
        self.assertEqual(model.assert_not_used["source"],
                         [str(self.data / f"images/val/{self.ids['val']}.png")])
        self.assertEqual((out / "predictions/val.bbox.json").read_text().strip(), "[]")
        self.assertFalse((self.run / "predictions/val.bbox.json").exists())

    def test_yolo_sweep_worker_keeps_framework_settings_in_variant(self):
        from types import SimpleNamespace
        from ego_detection.yolo26 import worker_main

        self.prepare()
        out = self.root / "variant"
        out.mkdir()
        predict = out / "predict.json"
        predict.write_text('{"imgsz": 800, "batch": 8}')
        args = ["yolo26-worker", "predict", "--run-dir", str(self.run), "--split", "val",
                "--checkpoint", str(self.root / "best.pt"), "--data-root", str(self.data),
                "--predict-json", str(predict), "--output-dir", str(out)]
        with patch.object(sys, "argv", args), patch.dict(os.environ, {}, clear=False), \
             patch.dict(sys.modules, {"ultralytics": SimpleNamespace(settings=SimpleNamespace(update=lambda _: None))}), \
             patch("ego_detection.yolo26._predict_worker") as worker:
            worker_main()
            self.assertEqual(Path(os.environ["YOLO_CONFIG_DIR"]), out / "ultralytics_settings")
            self.assertEqual(Path(os.environ["MPLCONFIGDIR"]), out / "matplotlib_cache")
        self.assertEqual(worker.call_args.args[:4],
                         (self.run, json.loads((self.run / "parameters.json").read_text()),
                          "val", self.root / "best.pt"))

    def test_yolo_predict_worker_checks_image_coverage(self):
        from types import SimpleNamespace
        from ego_detection.yolo26 import _predict_worker

        self.prepare()
        (self.root / "best.pt").write_bytes(b"test weights")
        params = json.loads((self.run / "parameters.json").read_text())

        class EmptyBoxes:
            def __len__(self):
                return 0

            def cpu(self):
                return self

            def tolist(self):
                return []

        boxes = EmptyBoxes()
        boxes.xyxy = boxes.cls = boxes.conf = boxes

        class Predictor:
            names = {0: "pillow", 1: "box"}

            def predict(self, **kwargs):
                return iter([SimpleNamespace(path=p, boxes=boxes) for p in kwargs["source"]])

        model = Predictor()
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            _predict_worker(self.run, params, "test", self.root / "best.pt")
        summary = json.loads((self.run / "evaluation/test_inference_summary.json").read_text())
        self.assertEqual((summary["images"], summary["detections"]), (1, 0))
        from ego_detection.egoobjects_data import file_sha256
        self.assertEqual(summary["checkpoint_sha256"], file_sha256(self.root / "best.pt"))
        self.assertEqual(summary["metadata_sha256"], file_sha256(self.data / "test.json"))
        self.assertEqual(summary["prediction_sha256"],
                         file_sha256(self.run / "predictions/test.bbox.json"))
        self.assertEqual((self.run / "predictions/test.bbox.json").read_text().strip(), "[]")
        with patch.object(model, "predict", return_value=iter([])), \
             patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            with self.assertRaisesRegex(ValueError, "every split image"):
                _predict_worker(self.run, params, "test", self.root / "best.pt")
        model.names = {0: "box", 1: "pillow"}
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            with self.assertRaisesRegex(ValueError, "checkpoint class names/order"):
                _predict_worker(self.run, params, "test", self.root / "best.pt")
        model.names = {0: "pillow", 1: "box"}
        original_summary = (self.run / "evaluation/test_inference_summary.json").read_bytes()

        def changed_checkpoint(**kwargs):
            (self.root / "best.pt").write_bytes(b"changed during prediction")
            return iter(SimpleNamespace(path=p, boxes=boxes) for p in kwargs["source"])

        with patch.object(model, "predict", side_effect=changed_checkpoint), \
             patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
            with self.assertRaisesRegex(ValueError, "changed during inference"):
                _predict_worker(self.run, params, "test", self.root / "best.pt")
        self.assertEqual((self.run / "evaluation/test_inference_summary.json").read_bytes(), original_summary)

    def test_yolo_rejects_corrupt_jpeg_without_repairing_source(self):
        from ego_detection.yolo26_data import verify_source_image

        path = self.root / "truncated.jpg"
        Image.new("RGB", (100, 80)).save(path)
        path.write_bytes(path.read_bytes()[:-2])
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "refusing source image repair"):
            verify_source_image(path, 100, 80)
        self.assertEqual(path.read_bytes(), before)


class EgoObjectsYoloTests(unittest.TestCase):
    def setUp(self):
        from ego_detection.egoobjects_data import COURSE_CATEGORIES

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "raw"
        (self.source / "data").mkdir(parents=True)
        (self.source / "images").mkdir()
        self.run = self.root / "run"
        self.config = (Path(__file__).resolve().parents[1] /
                       "configs/experiments/yolo26/yolo26x_80e_960p_p2_musgd.yaml")
        self.ids = {s: 2**53 + n for n, s in enumerate(("train", "val", "test", "empty", "invalid"), 1)}
        self.documents = {"train": {"images": [], "annotations": []},
                          "eval": {"images": [], "annotations": []},
                          "metadata": {"categories": [{"id": i, "name": name}
                                                       for i, name in COURSE_CATEGORIES] +
                                                      [{"id": 999, "name": "other"}]}}
        for split, image_id in self.ids.items():
            Image.new("RGB", (100, 80), "white").save(self.source / "images" / f"{split}.jpg")
            image = {"id": image_id, "url": f"{split}.jpg", "width": 100, "height": 80,
                     "group_id": "eval_group" if split in {"val", "test"} else split}
            if split in {"val", "test"}:
                image["subset"] = split
            document = self.documents["eval" if split in {"val", "test"} else "train"]
            document["images"].append(image)
        for n, (category_id, _) in enumerate(COURSE_CATEGORIES):
            self.documents["train"]["annotations"].append({
                "id": n + 1, "image_id": self.ids["train"], "category_id": category_id,
                "bbox": [10, 20, 30, 40]})
        self.documents["train"]["annotations"] += [
            {"id": 20, "image_id": self.ids["empty"], "category_id": 999, "bbox": [1, 1, 5, 5]},
            {"id": 21, "image_id": self.ids["invalid"], "category_id": 413, "bbox": [1, 1, 0, 5]},
            {"id": 22, "image_id": self.ids["train"], "category_id": 413, "bbox": [-10, 0, 30, 20]},
            {"id": 23, "image_id": self.ids["train"], "category_id": 413, "bbox": [100, 0, 20, 20]},
            {"id": 24, "image_id": self.ids["train"], "category_id": 413, "bbox": [10, 20, 30, 40]}]
        self.documents["eval"]["annotations"] = [
            {"id": 30, "image_id": self.ids["val"], "_category_id": 72, "bbox": [1, 2, 30, 20]},
            {"id": 31, "image_id": self.ids["test"], "category_id": 67,
             "_category_id": 72, "bbox": [1, 2, 30, 20]}]
        self.write_sources()

    def write_sources(self):
        for name, document in self.documents.items():
            (self.source / f"data/EgoObjectsV1_unified_{name}.json").write_text(json.dumps(document))

    def prepare(self):
        from ego_detection.yolo26 import prepare_yolo

        with patch("builtins.print"):
            return prepare_yolo(self.config, self.run, 4, self.source, dataset_format="egoobjects-course10")

    def test_egoobjects_mapping_split_cleanup_and_source_preservation(self):
        import yaml
        from ego_detection.egoobjects_data import COURSE_CATEGORIES, file_sha256

        before = {str(p): file_sha256(p) for p in self.source.rglob("*") if p.is_file()}
        self.prepare()
        self.assertEqual(before, {str(p): file_sha256(p) for p in self.source.rglob("*") if p.is_file()})
        params = json.loads((self.run / "parameters.json").read_text())
        derived = self.run / "derived_data"
        self.assertEqual(params["data_root"], str(derived))
        self.assertEqual(params["global_batch_size"], 16)
        self.assertEqual(params["train"]["optimizer"], "MuSGD")
        self.assertEqual(params["train"]["epochs"], 80)
        self.assertEqual(params["detection_strides"], [4, 8, 16, 32])
        dataset = yaml.safe_load((derived / "dataset.yaml").read_text())
        self.assertEqual(dataset["names"], [name for _, name in COURSE_CATEGORIES])
        self.assertEqual(dataset["path"], str(derived))
        mapping = json.loads((self.run / "category_mapping.json").read_text())
        self.assertEqual(mapping["raw_to_model"]["413"], 0)
        self.assertEqual(mapping["raw_to_model"]["516"], 9)
        for split in ("train", "val", "test"):
            coco = json.loads((derived / f"{split}.json").read_text())
            self.assertEqual([i["id"] for i in coco["images"]], [self.ids[split]])
            image = derived / "images" / coco["images"][0]["file_name"]
            self.assertTrue(image.is_symlink())
            self.assertEqual(image.resolve(), self.source / "images" / f"{split}.jpg")
            label = derived / "labels" / split / f"{self.ids[split]}.txt"
            for row in label.read_text().splitlines():
                cls, *box = map(float, row.split())
                self.assertIn(cls, range(10))
                self.assertTrue(all(0 <= x <= 1 for x in box))
        train = json.loads((derived / "train.json").read_text())
        self.assertEqual(len(train["annotations"]), 11)
        self.assertEqual(train["annotations"][-1]["bbox"], [0.0, 0.0, 20.0, 20.0])
        self.assertEqual(json.loads((derived / "val.json").read_text())["annotations"][0]["category_id"], 1)
        self.assertEqual(json.loads((derived / "test.json").read_text())["annotations"][0]["category_id"], 3)
        report = json.loads((self.run / "data_validation.json").read_text())
        self.assertEqual(report["splits"]["train"]["dropped_boxes"], 2)
        self.assertEqual(report["splits"]["train"]["duplicate_boxes"], 1)
        self.assertEqual(report["splits"]["train"]["excluded_images"], 2)
        self.assertEqual(report["splits"]["val"]["category_id_fallbacks"], 1)
        self.assertEqual(report["group_overlap_counts"]["val/test"], 1)
        self.assertEqual(len(json.loads((self.run / "source_dataset_fingerprint.json").read_text())), 3)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_egoobjects_best_infers_competition_images_and_exports_complete_csv(self):
        import csv
        from types import SimpleNamespace
        from ego_detection.egoobjects_data import COURSE_CATEGORIES, file_sha256
        from ego_detection.yolo26 import submit_yolo, _predict_worker

        self.prepare()
        # A moved run must use the competition paths rather than historical raw paths.
        params = json.loads((self.run / "parameters.json").read_text())
        params["data_root"] = "/historical/server/derived_data"
        (self.run / "parameters.json").write_text(json.dumps(params))
        (self.run / "image_map.json").write_text('{}')
        (self.run / "checkpoints/best.pt").symlink_to(self.root / "missing-old-server-best.pt")
        weights = self.run / "ultralytics/weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"best")
        (weights / "last.pt").write_bytes(b"last")
        competition = self.root / "competition"
        (competition / "images/test").mkdir(parents=True)
        images = []
        for name, image_id in (("target", 2**53 + 102), ("background", 2**53 + 101)):
            Image.new("RGB", (100, 80)).save(competition / f"images/test/{name}.png")
            images.append({"id": image_id, "file_name": f"test/{name}.png", "width": 100, "height": 80})
        (competition / "test.json").write_text(json.dumps({
            "images": images, "annotations": [],
            "categories": [{"id": i, "name": name} for i, (_, name) in enumerate(COURSE_CATEGORIES)]}))
        snapshot = {str(p): file_sha256(p) for p in self.run.rglob("*") if p.is_file()}
        paths_seen = []
        class Values:
            def __init__(self, values):
                self.values = values
            def cpu(self):
                return self
            def tolist(self):
                return self.values
        class Boxes:
            def __init__(self, target):
                self.xyxy = Values([[10, 20, 40, 60]] if target else [])
                self.cls = Values([9.0] if target else [])
                self.conf = Values([0.9] if target else [])
            def __len__(self):
                return len(self.cls.values)
        class Predictor:
            names = dict(enumerate(name for _, name in COURSE_CATEGORIES))
            def predict(self, **kwargs):
                paths_seen.extend(kwargs["source"])
                self.kwargs = kwargs
                return iter(SimpleNamespace(path=p, boxes=Boxes(Path(p).stem == "target"))
                            for p in kwargs["source"])
        model = Predictor()
        out = self.run / "competition_submission"
        def worker(command, log_path, cwd):
            self.assertEqual(command[command.index("--checkpoint") + 1], str(weights / "best.pt"))
            self.assertEqual(command[command.index("--data-root") + 1], str(competition))
            predict = json.loads((out / "predict.json").read_text())
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
                _predict_worker(self.run, params, "test", weights / "best.pt", out, predict, competition)
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=worker):
            result = submit_yolo(self.run, competition, predict_overrides={"imgsz": 1280, "conf": 0.01})
        self.assertEqual(paths_seen, [str(competition / "images" / i["file_name"]) for i in images])
        self.assertEqual(model.kwargs["imgsz"], 1280)
        self.assertEqual((result["status"], result["rows"], result["detections"]), ("completed", 2, 1))
        self.assertEqual(result["checkpoint_sha256"], file_sha256(weights / "best.pt"))
        with (out / "submission.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["id"]) for r in rows], [i["id"] for i in images])
        self.assertEqual(json.loads(rows[0]["predictions"])[0]["category_id"], 9)
        self.assertEqual(json.loads(rows[0]["predictions"])[0]["bbox"], [10, 20, 30, 40])
        self.assertEqual(json.loads(rows[1]["predictions"]), [])
        self.assertTrue(validate_submission(competition / "test.json", out / "submission.csv")["ok"])
        self.assertEqual(snapshot, {name: file_sha256(Path(name)) for name in snapshot})
        with self.assertRaises(FileExistsError):
            submit_yolo(self.run, competition)

    def test_egoobjects_rejects_invalid_metadata_and_records_prepare_failure(self):
        cases = {
            "unsafe url": lambda d: d["train"]["images"][0].update(url="../escape.jpg"),
            "absolute url": lambda d: d["train"]["images"][0].update(url="/tmp/escape.jpg"),
            "duplicate image ID": lambda d: d["eval"]["images"][0].update(id=self.ids["train"]),
            "duplicate image file": lambda d: d["eval"]["images"][0].update(url="train.jpg"),
            "unknown image_id": lambda d: d["train"]["annotations"][0].update(image_id=123),
            "unknown category": lambda d: d["train"]["annotations"][0].update(category_id=123456),
            "duplicate annotation ID": lambda d: d["eval"]["annotations"][0].update(id=1),
            "unknown subset": lambda d: d["eval"]["images"][0].update(subset="other"),
            "category name": lambda d: d["metadata"]["categories"][0].update(name="wrong"),
            "nonfinite bbox": lambda d: d["train"]["annotations"][0].update(bbox=[0, 0, float("nan"), 1]),
        }
        original = json.dumps(self.documents)
        for n, (name, mutate) in enumerate(cases.items()):
            with self.subTest(name=name):
                self.documents = json.loads(original)
                mutate(self.documents)
                self.write_sources()
                self.run = self.root / f"invalid-{n}"
                with self.assertRaises(ValueError):
                    self.prepare()
                manifest = json.loads((self.run / "manifest.json").read_text())
                self.assertEqual((manifest["status"], manifest["failed_stage"]), ("failed", "prepare"))

    def test_egoobjects_missing_corrupt_and_mismatched_images_fail(self):
        source = self.source / "images/train.jpg"
        original = source.read_bytes()
        for n, kind in enumerate(("missing", "truncated", "dimensions")):
            with self.subTest(kind=kind):
                source.write_bytes(original)
                self.run = self.root / f"image-{n}"
                if kind == "missing":
                    source.unlink()
                elif kind == "truncated":
                    source.write_bytes(original[:-2])
                else:
                    Image.new("RGB", (50, 50)).save(source)
                before = source.read_bytes() if source.exists() else None
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.prepare()
                self.assertEqual(source.read_bytes() if source.exists() else None, before)

    def test_egoobjects_rejects_symlink_escape_and_empty_split(self):
        outside = self.root / "outside.jpg"
        Image.new("RGB", (100, 80)).save(outside)
        source = self.source / "images/train.jpg"
        original = source.read_bytes()
        source.unlink()
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "unsafe image path"):
            self.prepare()
        source.unlink()
        source.write_bytes(original)
        self.documents["eval"]["annotations"][0]["_category_id"] = 999
        self.write_sources()
        self.run = self.root / "empty-val"
        with self.assertRaisesRegex(ValueError, "val: no positive images"):
            self.prepare()

    def test_egoobjects_worker_verifies_checkpoints_after_training(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from ego_detection.yolo26 import _train_worker

        self.prepare()
        params = json.loads((self.run / "parameters.json").read_text())
        checkpoint = self.root / "pretrained.pt"
        checkpoint.write_bytes(b"pretrained")
        events = []
        model = Mock()
        model.train.side_effect = lambda **kwargs: events.append("train")
        with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}), \
             patch("ego_detection.yolo26.cached_pretrained_checkpoint", return_value=checkpoint), \
             patch("ego_detection.yolo26.verify_yolo_checkpoints", side_effect=lambda *_: events.append("verify")) as verify:
            _train_worker(self.run, params)
        self.assertEqual(events, ["train", "verify"])
        verify.assert_called_once_with(self.run, params)
        self.assertEqual(model.train.call_args.kwargs["batch"], 16)
        self.assertEqual(model.train.call_args.kwargs["data"], str(self.run / "derived_data/dataset.yaml"))

    def test_egoobjects_pipeline_trains_without_course_submission(self):
        from ego_detection.yolo26 import run_egoobjects_yolo

        events = []
        from ego_detection.yolo26 import prepare_yolo

        def prepare(*args, **kwargs):
            events.append("prepare")
            return prepare_yolo(*args, **kwargs)

        def train(*args):
            events.append("train")
            return self.run / "checkpoints/best.pt"

        with patch("builtins.print"), patch("ego_detection.yolo26.check_yolo_environment", side_effect=lambda *_: events.append("check")), \
             patch("ego_detection.yolo26.prepare_yolo", side_effect=prepare), \
             patch("ego_detection.yolo26.train_yolo", side_effect=train), \
             patch("ego_detection.yolo26.infer_yolo") as infer, \
             patch("ego_detection.yolo26.export_submission") as export:
            result = run_egoobjects_yolo(self.config, self.run, 4, self.source)
        self.assertEqual(events, ["check", "prepare", "train"])
        self.assertEqual(result["best_checkpoint"], str(self.run / "checkpoints/best.pt"))
        self.assertEqual(json.loads((self.run / "manifest.json").read_text())["status"], "completed")
        infer.assert_not_called()
        export.assert_not_called()
        self.run = self.root / "failed-train"
        with patch("builtins.print"), patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26.train_yolo", side_effect=RuntimeError("training failed")):
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                run_egoobjects_yolo(self.config, self.run, 4, self.source)
        manifest = json.loads((self.run / "manifest.json").read_text())
        self.assertEqual((manifest["status"], manifest["failed_stage"]), ("failed", "train"))

    def test_egoobjects_cli_defaults_and_preparation_format(self):
        with patch.object(sys, "argv", ["ego-detection", "run-egoobjects-yolo26", "--data-root", str(self.source),
                                      "--gpus", "4"]), \
             patch("ego_detection.yolo26.run_egoobjects_yolo", return_value={}) as run, patch("builtins.print"):
            main()
        self.assertEqual(run.call_args.args, (self.config, None, 4, self.source))
        with patch.object(sys, "argv", ["ego-detection", "prepare-yolo26", "--data-root", str(self.source),
                                      "--dataset-format", "egoobjects-course10", "--config", str(self.config)]), \
             patch("ego_detection.yolo26.prepare_yolo") as prepare, patch("builtins.print"):
            main()
        self.assertEqual(prepare.call_args.kwargs, {"dataset_format": "egoobjects-course10"})
        self.assertTrue(prepare.call_args.args[1].parent.name.startswith("egoobjects_course10_"))

    def test_egoobjects_checkpoint_loading_validation_and_hashes(self):
        from types import SimpleNamespace
        from ego_detection.egoobjects_data import COURSE_CATEGORIES, file_sha256
        from ego_detection.yolo26 import verify_yolo_checkpoints, train_yolo

        self.prepare()
        params = json.loads((self.run / "parameters.json").read_text())
        names = dict(enumerate(name for _, name in COURSE_CATEGORIES))
        stride = SimpleNamespace(tolist=lambda: [4.0, 8.0, 16.0, 32.0])
        model = SimpleNamespace(names=names, model=SimpleNamespace(stride=stride))
        def worker(command, log_path, cwd):
            weights = self.run / "ultralytics/weights"
            weights.mkdir(parents=True)
            for name in ("best", "last"):
                (weights / f"{name}.pt").write_bytes(name.encode())
            log_path.write_text("optimizer: MuSGD(lr=0.01)\n")
            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: model)}):
                verify_yolo_checkpoints(self.run, params)
        with patch("ego_detection.yolo26.check_yolo_environment"), \
             patch("ego_detection.yolo26._run_logged", side_effect=worker):
            best = train_yolo(self.run, 4)
        self.assertTrue(best.is_file())
        self.assertFalse(best.readlink().is_absolute())
        summary = json.loads((self.run / "training_summary.json").read_text())
        self.assertEqual(summary["checkpoint_sha256"]["best"], file_sha256(best))
        self.assertTrue(json.loads((self.run / "checkpoint_validation.json").read_text())["last"]["loadable"])
        for wrong in ("names", "strides", "empty"):
            with self.subTest(wrong=wrong):
                bad_model = SimpleNamespace(names={} if wrong == "names" else names,
                                            model=SimpleNamespace(stride=SimpleNamespace(
                                                tolist=lambda: [8, 16, 32] if wrong == "strides" else [4, 8, 16, 32])))
                if wrong == "empty":
                    (self.run / "ultralytics/weights/last.pt").write_bytes(b"")
                with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=lambda *a, **k: bad_model)}):
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        verify_yolo_checkpoints(self.run, params)


class AnnotationGovernanceTests(unittest.TestCase):
    def test_empty_predictions_produce_miss_candidates(self):
        from ego_detection.annotation_governance import error_candidates

        try:
            import pycocotools.cocoeval
        except ImportError:
            self.skipTest("optional pycocotools absent")
        predictions = self.root / "empty.json"
        predictions.write_text("[]")
        result = error_candidates(self.source / "train.json", predictions, "train", "empty")
        self.assertEqual(result["event_counts"], {"miss_or_low_confidence": 10})
        self.assertEqual(result["metrics"]["AP"], 0.0)

    def test_category_correction_updates_original_category_mapping(self):
        from ego_detection.annotation_governance import build_derived_dataset
        from ego_detection.data import dataset_fingerprint

        self.train["categories"].append({"id": 1, "name": "box"})
        self.train["annotations"][1].update(category_id=1, _category_id=72)
        (self.source / "train.json").write_text(json.dumps(self.train))
        for split in ("val", "test"):
            path = self.source / f"{split}.json"
            data = json.loads(path.read_text())
            data["categories"] = self.train["categories"]
            path.write_text(json.dumps(data))
        (self.source / "dataset.yaml").write_text(
            "names: [pillow, box]\nnc: 2\ntrain: images/train\nval: images/val\ntest: images/test\n")
        self.manifest["source_fingerprints"] = dataset_fingerprint(self.source)
        before = self.train["annotations"][0]
        self.manifest["corrections"] = [dict(
            split="train", image_id=before["image_id"], annotation_id=before["id"],
            operation="replace", before=before, after={**before, "category_id": 1},
            status="approved", reason="visually confirmed class", evidence=["review.jpg"])]
        record = build_derived_dataset(self.source, self.root / "reclassified", self.manifest, "labels")
        self.assertEqual(record["applied_corrections"][0]["after"]["_category_id"], 72)

    def setUp(self):
        from ego_detection.data import dataset_fingerprint

        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.source=self.root/"source"
        categories=[{"id":0,"name":"pillow"}]
        for split,count in (("train",10),("val",1),("test",1)):
            images=[]; annotations=[]
            (self.source/f"images/{split}").mkdir(parents=True)
            if split!='test': (self.source/f"labels/{split}").mkdir(parents=True)
            for index in range(count):
                image_id=2**54+index+{"train":0,"val":100,"test":200}[split]
                image={"id":image_id,"file_name":f"{split}/{image_id}.jpg","width":20,"height":20,
                       "group_id":str(index//5) if split=='train' else split,"neg_category_ids":[]}
                Image.new('RGB',(20,20),'white').save(self.source/'images'/image['file_name'])
                images.append(image)
                if split!='test':
                    annotations.append({"id":image_id,"image_id":image_id,"category_id":0,
                                        "_category_id":413,"bbox":[5,5,10,10],"area":100,"iscrowd":0})
                    (self.source/'labels'/Path(image['file_name']).with_suffix('.txt')).write_text('0 0.5 0.5 0.5 0.5\n')
            (self.source/f'{split}.json').write_text(json.dumps(dict(images=images,annotations=annotations,categories=categories)))
        (self.source/'dataset.yaml').write_text('names:\n  - pillow\nnc: 1\ntrain: images/train\nval: images/val\ntest: images/test\n')
        self.manifest={"source_fingerprints":dataset_fingerprint(self.source),"reviews":[],"corrections":[]}
        self.train=json.loads((self.source/'train.json').read_text())

    def test_only_approved_train_corrections_are_applied(self):
        from ego_detection.annotation_governance import build_derived_dataset
        from ego_detection.yolo26_data import prepare_yolo_data

        before=self.train['annotations'][0]; after={**before,'bbox':[4,4,12,12]}
        self.manifest['corrections']=[dict(split='train',image_id=before['image_id'],annotation_id=before['id'],
            operation='replace',before=before,after=after,status='approved',reason='visually confirmed',evidence=['review.jpg']),
            dict(split='train',image_id=before['image_id'],annotation_id=before['id'],operation='delete',status='pending')]
        result=build_derived_dataset(self.source,self.root/'labels',self.manifest,'labels')
        changed=json.loads((self.root/'labels/train.json').read_text())['annotations'][0]
        self.assertEqual(changed['bbox'],[4,4,12,12]); self.assertEqual(changed['area'],144)
        self.assertTrue(result['val_test_bytes_preserved'])
        self.assertEqual(json.loads((self.source/'train.json').read_text())['annotations'][0],before)
        prepared=prepare_yolo_data(self.root/'labels',self.root/'run')
        self.assertTrue(prepared['validation']['ok'])

    def test_validation_edits_and_stale_reviews_are_rejected(self):
        from ego_detection.annotation_governance import build_derived_dataset

        before=self.train['annotations'][0]
        self.manifest['corrections']=[dict(split='val',image_id=before['image_id'],annotation_id=before['id'],
            status='approved',reason='must not alter evaluation',evidence=['review.jpg'])]
        with self.assertRaisesRegex(ValueError,'original training'):
            build_derived_dataset(self.source,self.root/'invalid',self.manifest,'labels')
        self.assertFalse((self.root/'invalid').exists())
        self.manifest['corrections']=[]; self.manifest['source_fingerprints']['train.json']='stale'
        with self.assertRaisesRegex(ValueError,'fingerprints'):
            build_derived_dataset(self.source,self.root/'stale',self.manifest,'baseline')

    def test_added_annotation_gets_global_integer_id_and_traceable_after_state(self):
        from ego_detection.annotation_governance import build_derived_dataset

        image_id=self.train['images'][0]['id']
        self.manifest['corrections']=[dict(split='train',image_id=image_id,annotation_id=None,
            operation='add',before=None,after=dict(category_id=0,bbox=[1,1,3,4]),
            status='approved',reason='separate visible object',evidence=['review.jpg'])]
        record=build_derived_dataset(self.source,self.root/'added',self.manifest,'labels')
        after=record['applied_corrections'][0]['after']
        annotations=json.loads((self.root/'added/train.json').read_text())['annotations']
        self.assertIn(after,annotations)
        self.assertIs(type(after['id']),int)
        self.assertEqual(record['applied_corrections'][0]['resolved_annotation_id'],after['id'])
        self.assertGreater(after['id'],max(a['id'] for a in self.train['annotations']))
        self.assertEqual(after['area'],12)
        self.assertEqual(after['_category_id'],413)
        self.assertNotIn('instance_id',after)

    def test_hard_and_random_sampling_match_strata_and_preserve_large_ids(self):
        from ego_detection.annotation_governance import build_derived_dataset

        image_id=self.train['images'][0]['id']
        self.manifest['reviews']=[dict(split='train',image_id=image_id,focus_category=0,status='verified_hard')]
        hard=build_derived_dataset(self.source,self.root/'hard',self.manifest,'hard')
        control=build_derived_dataset(self.source,self.root/'random',self.manifest,'random')
        self.assertEqual(hard['train_images'],11); self.assertEqual(control['train_images'],11)
        self.assertEqual(hard['sampling_pairs'],control['sampling_pairs'])
        self.assertNotEqual(hard['lineage'][0]['source_image_id'],control['lineage'][0]['source_image_id'])
        derived=json.loads((self.root/'hard/train.json').read_text())
        self.assertTrue(all(type(i['id']) is int for i in derived['images']))
        self.assertEqual(len({i['id'] for i in derived['images']}),11)
        self.assertTrue(hard['validation']['ok'])

    def test_review_candidates_respect_shared_capture_group_cap(self):
        from ego_detection.annotation_governance import select_review_images

        events=[dict(split='train',image_id=i['id'],category_id=0,type='candidate',priority=1)
                for i in self.train['images']]
        rows=select_review_images(self.source,events)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(sum(r['group_id']==group for r in rows)<=2 for group in ['0','1']))


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        self.image_id = 2 ** 54 + 7
        self.images = [{"id": self.image_id, "width": 200, "height": 100}]

    def item(self, category=1, x=20, score=0.9):
        return {"image_id": self.image_id, "category_id": category,
                "bbox": [x, 10, 40, 20], "score": score}

    def test_nms_preserves_distinct_classes_and_large_integer_ids(self):
        from ego_detection.ensemble import fuse_predictions

        items = fuse_predictions(self.images, [[self.item()], [self.item(), self.item(2)]],
                                 weights=[1, 1], method="nms")
        self.assertEqual(len(items), 2)
        self.assertEqual({p["category_id"] for p in items}, {1, 2})
        self.assertTrue(all(p["image_id"] == self.image_id for p in items))
        self.assertEqual(items[0]["bbox"], [20, 10, 40, 20])

    def test_detection_cap_applies_across_classes(self):
        from ego_detection.ensemble import fuse_predictions

        result = fuse_predictions(self.images, [[self.item(1), self.item(2, score=0.8)]],
                                  weights=[1], method="nms", max_det=1)
        self.assertEqual([p["category_id"] for p in result], [1])

    @unittest.skipUnless(importlib.util.find_spec("ensemble_boxes"), "optional ensemble-boxes absent")
    def test_wbf_weighted_geometry_and_missing_model_support(self):
        from ego_detection.ensemble import fuse_predictions

        items = fuse_predictions(self.images, [[self.item(x=20)], [self.item(x=24)]],
                                 weights=[3, 1], iou_thr=0.7)
        self.assertEqual(len(items), 1)
        self.assertAlmostEqual(items[0]["bbox"][0], 21, places=4)
        missing = fuse_predictions(self.images, [[self.item()], []], weights=[1, 1])
        self.assertAlmostEqual(missing[0]["score"], 0.45, places=6)
        self.assertEqual(missing[0]["image_id"], self.image_id)

    @unittest.skipUnless(importlib.util.find_spec("ensemble_boxes"), "optional ensemble-boxes absent")
    def test_wbf_same_model_duplicates_cannot_inflate_confidence(self):
        from ego_detection.ensemble import fuse_predictions

        predictions = [[self.item(x=20), self.item(x=20.1), self.item(x=20.2)], []]
        result = fuse_predictions(self.images, predictions, weights=[1, 0.25])
        self.assertAlmostEqual(result[0]["score"], 0.72, places=5)
        with self.assertRaisesRegex(ValueError, "confidence outside"):
            fuse_predictions(self.images, predictions, weights=[1, 0.25], conf_type="avg")

    def test_group_split_never_separates_capture_groups(self):
        from ego_detection.ensemble import split_image_groups

        images = [{"id": group * 10 + frame, "group_id": group}
                  for group in range(10) for frame in range(3)]
        result = split_image_groups(images)
        reverse = split_image_groups(images[::-1])
        self.assertEqual(result, reverse)
        self.assertFalse(set(result["search"]["groups"]) & set(result["confirm"]["groups"]))
        self.assertEqual(len(result["search"]["image_ids"]), 18)
        self.assertEqual(set(result["search"]["image_ids"]) | set(result["confirm"]["image_ids"]),
                         {i["id"] for i in images})

    def test_invalid_fusion_settings_fail_early(self):
        from ego_detection.ensemble import fuse_predictions

        for options in ({"weights": [0]}, {"weights": [float("nan")]},
                        {"weights": []}, {"weights": [1], "max_det": 0},
                        {"weights": [1], "iou_thr": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                fuse_predictions(self.images, [[self.item()]], method="nms", **options)


    @unittest.skipUnless(importlib.util.find_spec("ensemble_boxes"), "optional ensemble-boxes absent")
    def test_wbf_zero_scores_and_empty_sources_produce_valid_geometry(self):
        import math
        from ego_detection.ensemble import fuse_predictions

        zeros = [self.item(score=0), self.item(x=21, score=0)]
        self.assertEqual(fuse_predictions(self.images, [zeros, []], weights=[1, 1],
                                         skip_box_thr=0), [])
        self.assertEqual(fuse_predictions(self.images, [[], []], weights=[1, 1]), [])
        self.assertEqual(fuse_predictions(self.images, [[self.item()]], weights=[1],
                                         skip_box_thr=1), [])
        positive = fuse_predictions(self.images, [[self.item()]], weights=[1], skip_box_thr=0)
        mixed = fuse_predictions(self.images, [[*zeros, self.item()]], weights=[1], skip_box_thr=0)
        self.assertEqual(mixed, positive)
        self.assertTrue(all(math.isfinite(v) for p in mixed for v in p["bbox"]))

    def test_fusion_rejects_invalid_output_geometry(self):
        import numpy as np
        from types import SimpleNamespace
        from ego_detection.ensemble import fuse_predictions

        for box in ([float("nan"), 0, 1, 1], [0.5, 0, 0.5, 1]):
            result = (np.array([box]), np.array([0.9]), np.array([1]))
            fake = SimpleNamespace(weighted_boxes_fusion=lambda *a, **kw: result)
            with self.subTest(box=box), patch.dict(sys.modules, {"ensemble_boxes": fake}):
                with self.assertRaisesRegex(ValueError, "box geometry"):
                    fuse_predictions(self.images, [[self.item()]], weights=[1])


class EnsemblePipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        script = Path(__file__).resolve().parents[1] / "scripts/explore_model_ensemble.py"
        spec = importlib.util.spec_from_file_location("ensemble_exploration", script)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.metadata = self.root / "val.json"
        images = [{"id": i, "width": 100, "height": 100, "group_id": str(i)} for i in (1, 2)]
        self.document = {"info": {}, "images": images,
                         "categories": [{"id": 1, "name": "object"}],
                         "annotations": [{"id": i, "image_id": i, "category_id": 1,
                                          "bbox": [10, 10, 20, 20], "area": 400,
                                          "iscrowd": 0} for i in (1, 2)]}
        self.metadata.write_text(json.dumps(self.document))
        self.items = [{"image_id": i, "category_id": 1, "bbox": [10, 10, 20, 20],
                       "score": 0.9} for i in (1, 2)]
        self.source = self.root / "source"
        (self.source / "predictions").mkdir(parents=True)
        (self.source / "evaluation").mkdir()
        for split in ("val", "test"):
            (self.source / f"predictions/{split}.bbox.json").write_text(json.dumps(self.items))
        self.module.write_json(self.source / "dataset_fingerprint.json", {
            "val.json": self.module.sha256(self.metadata), "test.json": self.module.sha256(self.metadata)})
        self.metadata_paths = {"val": self.metadata, "test": self.metadata}
        self.config = {"sources": {"A": str(self.source), "B": str(self.root / "other")},
                       "combinations": [{"name": "AB", "family": "pair", "sources": ["A", "B"],
                                         "weights": [1, 1]}],
                       "conf_types": ["box_and_model_avg"], "iou_thresholds": [0.7],
                       "skip_box_thr": 1, "max_det": 100,
                       "metadata": str(self.metadata), "test_metadata": str(self.metadata),
                       "seed": 3407, "search_fraction": 0.5}

    def write_summaries(self, directory=None):
        directory = directory or self.source
        for split in ("val", "test"):
            self.module.write_json(directory / f"evaluation/{split}_inference_summary.json", {
                "checkpoint": f"/{split}/best.pt", "checkpoint_sha256": "a" * 64,
                "metadata_sha256": self.module.sha256(self.metadata),
                "prediction_sha256": self.module.sha256(directory / f"predictions/{split}.bbox.json"),
                "predict": {"conf": 0.001, "imgsz": 960}})

    def test_candidates_reject_duplicate_unknown_empty_sources_and_bad_weights(self):
        import copy

        for sources, weights in ((["A", "A", "B"], [1, 1, 1]), (["unknown"], [1]),
                                 ([], []), (["A", "B"], [1]),
                                 (["A", "B"], [1, float("nan")])):
            config = copy.deepcopy(self.config)
            config["combinations"][0].update(sources=sources, weights=weights)
            with self.subTest(sources=sources, weights=weights), self.assertRaises(ValueError):
                self.module.candidates(config)
        self.assertEqual(len(self.module.candidates(self.config)), 3)

    def test_inference_audit_requires_both_complete_summaries(self):
        with self.assertRaisesRegex(ValueError, "unverified inference source"):
            self.module.audit_inference(self.source, self.metadata_paths)
        self.write_summaries()
        path = self.source / "evaluation/test_inference_summary.json"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "test: missing inference summary"):
            self.module.audit_inference(self.source, self.metadata_paths)
        self.write_summaries()
        self.module.write_json(path, {"checkpoint": "/val/best.pt",
                                      "predict": {"conf": 0.001, "imgsz": 960}})
        with self.assertRaisesRegex(ValueError, "missing checkpoint_sha256"):
            self.module.audit_inference(self.source, self.metadata_paths)

    def test_legacy_override_records_unverified_and_never_hides_conflicts(self):
        with self.assertWarnsRegex(RuntimeWarning, "unverified inference source"):
            record = self.module.audit_inference(self.source, self.metadata_paths, allow_unverified=True)
        self.assertEqual(record["status"], "unverified")
        self.assertEqual(len(record["issues"]), 2)
        self.write_summaries()
        path = self.source / "evaluation/test_inference_summary.json"
        original = json.loads(path.read_text())
        for changed in ({"checkpoint_sha256": "b" * 64}, {"predict": {"conf": 0.5}},
                        {"metadata_sha256": "b" * 64}, {"prediction_sha256": "b" * 64}):
            self.module.write_json(path, {**original, **changed})
            for compatibility in (False, True):
                with self.subTest(changed=changed, compatibility=compatibility), self.assertRaises(ValueError):
                    self.module.audit_inference(self.source, self.metadata_paths,
                                                 allow_unverified=compatibility)

    def test_inference_audit_uses_content_hashes_and_binds_predictions(self):
        self.write_summaries()
        record = self.module.audit_inference(self.source, self.metadata_paths)
        self.assertEqual(record["status"], "verified")  # Different paths, identical weights.
        path = self.source / "predictions/val.bbox.json"
        path.write_text("[]")
        with self.assertRaisesRegex(ValueError, "prediction_sha256 mismatch"):
            self.module.audit_inference(self.source, self.metadata_paths)

    def test_single_export_cannot_bypass_inference_audit(self):
        self.module.STATE["output"] = self.root / "export"
        selected = {"spec": {"name": "single_A", "sources": ["A"], "method": "single"}}
        with self.assertRaisesRegex(ValueError, "unverified inference source"):
            self.module.export_test(self.config, selected)
        self.assertFalse((self.root / "export/selected/submission.csv").exists())
        self.write_summaries()
        result = self.module.export_test(self.config, selected)
        self.assertTrue(result["inference_verified"])
        self.assertTrue(result["validation"]["ok"])

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "optional pycocotools absent")
    def test_empty_predictions_use_normal_coco_metrics(self):
        from pycocotools.coco import COCO

        self.module.STATE["coco"] = COCO(str(self.metadata))
        result = self.module.evaluate([], [1, 2], self.root / "metrics.json")
        self.assertEqual(result["AP"], 0)
        self.assertEqual(result["AR100"], 0)
        self.assertEqual(result["AP_large"], -1)
        self.assertEqual(result["per_class"]["object"], 0)
        self.assertTrue(all(value == 0 for value in result["AP_by_IoU"].values()))

    @unittest.skipUnless(importlib.util.find_spec("pycocotools") and importlib.util.find_spec("ensemble_boxes"),
                         "optional analysis dependencies absent")
    def test_search_completes_with_empty_single_and_filtered_fusion(self):
        import subprocess

        for name, directory_name in self.config["sources"].items():
            directory = Path(directory_name)
            (directory / "predictions").mkdir(parents=True, exist_ok=True)
            for split in ("val", "test"):
                (directory / f"predictions/{split}.bbox.json").write_text(
                    json.dumps(self.items if name == "A" else []))
            self.module.write_json(directory / "dataset_fingerprint.json", {
                "val.json": self.module.sha256(self.metadata),
                "test.json": self.module.sha256(self.metadata)})
            self.module.write_json(directory / "parameters.json", {})
            self.write_summaries(directory)
        config_path = self.root / "config.json"
        self.module.write_json(config_path, self.config)
        output = self.root / "output"
        process = subprocess.run([sys.executable, str(Path(self.module.__file__)), "--config", str(config_path),
                                  "--output-dir", str(output), "--workers", "1"],
                                 capture_output=True, text=True, timeout=60)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertEqual(json.loads((output / "status.json").read_text())["status"], "completed")
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["exported"]["spec"]["name"], "single_A")
        self.assertTrue(summary["exported"]["inference_verified"])
        self.assertEqual(summary["proposed"]["detections"], 0)
        skipped = output / "candidates/single_B/course_evaluator.json"
        self.assertEqual(json.loads(skipped.read_text())["status"], "skipped")


if __name__ == "__main__":
    unittest.main()


class FederatedSupervisionTests(unittest.TestCase):
    def test_adapter_preserves_raw_negative_coverage_with_model_ids(self):
        fixture = EgoObjectsYoloTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.documents['eval']['images'][0]['neg_category_ids'] = [413, 67, 999]
        fixture.write_sources()
        fixture.prepare()
        derived = json.loads((fixture.run / 'derived_data/val.json').read_text())
        self.assertEqual(derived['info']['supervision'], 'egoobjects-federated-v1')
        self.assertEqual(derived['images'][0]['neg_category_ids'], [0, 3])
        from ego_detection.federated_yolo import load_known_classes
        self.assertEqual(load_known_classes(fixture.run / 'derived_data/val.json', 10)
                         [str(fixture.ids['val'])].tolist(),
                         [True, True, False, True, False, False, False, False, False, False])

    def test_unknown_negatives_have_zero_gradient_and_positives_are_preserved(self):
        import torch
        from ego_detection.federated_yolo import UnknownMaskedBCE

        logits = torch.zeros(1, 2, 3, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 1, 2] = 0.8  # even an inconsistent/missing positive mask must not erase a GT
        loss = UnknownMaskedBCE()
        loss.known_classes = torch.tensor([[True, False, False]])
        result = loss(logits, targets)
        result.sum().backward()
        self.assertTrue(torch.equal(logits.grad[0, :, 1], torch.zeros(2)))
        self.assertEqual(float(logits.grad[0, 0, 2]), 0.0)
        self.assertGreater(float(logits.grad[0, 0, 0]), 0.0)
        self.assertLess(float(logits.grad[0, 1, 2]), 0.0)
        with self.assertRaisesRegex(ValueError, 'requires known_classes'):
            UnknownMaskedBCE()(logits, targets)

    def test_federated_filter_ignores_unknown_predictions_not_ground_truth(self):
        import torch
        from ego_detection.federated_yolo import filter_unknown_predictions

        original = {'cls': torch.tensor([0., 1., 2.]), 'conf': torch.tensor([0.9, 0.8, 0.7]),
                    'bboxes': torch.zeros(3, 4), 'extra': torch.zeros(3, 0)}
        filtered = filter_unknown_predictions([original], torch.tensor([[True, False, True]]))[0]
        self.assertEqual(filtered['cls'].tolist(), [0., 2.])
        self.assertEqual(len(original['cls']), 3)

    def test_federated_metadata_cannot_silently_fall_back_to_all_negatives(self):
        from ego_detection.federated_yolo import load_known_classes

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.json'
            document = {'info': {'supervision': 'egoobjects-federated-v1'},
                        'images': [{'id': 2**53+1, 'file_name': 'train/a.jpg',
                                    'neg_category_ids': [2], 'not_exhaustive_category_ids': []}],
                        'annotations': [{'image_id': 2**53+1, 'category_id': 0}]}
            path.write_text(json.dumps(document))
            self.assertEqual(load_known_classes(path, 3)['a'].tolist(), [True, False, True])
            document['images'][0]['not_exhaustive_category_ids'] = [0]
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'non-exhaustive'):
                load_known_classes(path, 3)
            document['info'] = {}
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'prepare this run again'):
                load_known_classes(path, 3)

    def test_both_yolo26_loss_branches_match_native_loss_when_all_classes_known(self):
        import torch
        from types import SimpleNamespace
        from ultralytics.utils import DEFAULT_CFG_DICT
        from ultralytics.utils.loss import E2ELoss
        from ego_detection.federated_yolo import FederatedDetectionModel, FederatedDetectionLoss

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = FederatedDetectionModel('yolo26n.yaml', nc=3, verbose=False)
            model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, 'epochs': 10})
            criterion = model.init_criterion()
            self.assertIsInstance(criterion.one2many, FederatedDetectionLoss)
            self.assertIsInstance(criterion.one2one, FederatedDetectionLoss)
            preds = model(torch.randn(2, 3, 64, 64))
            batch = {'batch_idx': torch.tensor([0., 1.]), 'cls': torch.tensor([[0.], [1.]]),
                     'bboxes': torch.tensor([[.5, .5, .25, .25], [.5, .5, .25, .25]]),
                     'known_classes': torch.ones(2, 3, dtype=torch.bool)}
            masked = criterion(preds, batch)
            native = E2ELoss(model)(preds, batch)
            torch.testing.assert_close(masked[0], native[0])
            for key in native[1]:
                torch.testing.assert_close(masked[1][key], native[1][key])
            batch['known_classes'] = torch.tensor([[True, False, False], [False, True, False]])
            partial = criterion(preds, batch)
            self.assertLess(float(partial[1]['cls_loss']), float(native[1]['cls_loss']))
            torch.testing.assert_close(partial[1]['box_loss'], native[1]['box_loss'])
            partial[0].sum().backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
            self.assertIsNone(criterion.one2one.bce.known_classes)
        finally:
            torch.set_num_threads(old_threads)

    def test_comparison_configs_change_only_supervision(self):
        from ego_detection.yolo26 import load_config
        from ego_detection.federated_yolo import validate_federated_train_options

        root = Path(__file__).resolve().parents[1] / 'configs/experiments/egoobjects'
        control = load_config(root / 'yolo26x_p2_10e_control.yaml')
        masked = load_config(root / 'yolo26x_p2_10e_masked.yaml')
        self.assertEqual(control.pop('supervision'), 'standard')
        self.assertEqual(masked.pop('supervision'), 'federated')
        self.assertEqual(control, masked)
        self.assertEqual(control['train']['epochs'], 10)
        with self.assertRaisesRegex(ValueError, 'mosaic'):
            validate_federated_train_options({})


class TestStrategyExplorationGeometry(unittest.TestCase):
    """Real coordinate/ranking invariants for the server strategy pipeline."""

    @staticmethod
    def module():
        import importlib.util
        from pathlib import Path
        path = Path(__file__).resolve().parents[1] / "scripts/strategy_exploration.py"
        spec = importlib.util.spec_from_file_location("strategy_exploration_tests", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_horizontal_flip_round_trip_and_boundary(self):
        m = self.module()
        for box in ([0, 0, 640, 480], [17.25, 11.5, 100.75, 29.5]):
            np = __import__("numpy")
            np.testing.assert_allclose(m.unflip_xywh(m.unflip_xywh(box, 640), 640), box)
        self.assertEqual(m.unflip_xywh([0, 2, 10, 20], 640), [630, 2, 10, 20])

    def test_reranking_preserves_geometry_and_penalizes_missing_support(self):
        m = self.module()
        supported = dict(image_id=1, category_id=0, bbox=[0, 0, 10, 10], score=0.8)
        isolated = dict(image_id=1, category_id=1, bbox=[20, 0, 10, 10], score=0.9)
        result = m.rerank([isolated, supported], [[supported], [supported]], [2, 1])
        self.assertEqual(result[0], supported)
        self.assertEqual(result[1]["bbox"], isolated["bbox"])
        self.assertEqual(result[1]["category_id"], isolated["category_id"])
        self.assertEqual(result[1]["score"], 0)
        self.assertEqual(isolated["score"], 0.9)

    def test_topk_is_per_image_stable_and_reranks_full_pool(self):
        m = self.module()
        p = lambda im, x, s: dict(image_id=im, category_id=0, bbox=[x,0,1,1], score=s)
        items = [p(1,0,0.9),p(1,10,0.8),p(2,0,0.7),p(2,10,0.7)]
        result = m.topk(items, 1)
        self.assertEqual([v["bbox"][0] for v in result], [0,0])
        reranked = m.rerank(items[:2], [[items[1]]], [1])
        self.assertEqual(reranked[0]["bbox"],items[1]["bbox"])

    def test_iou_and_invalid_weights(self):
        m=self.module()
        self.assertEqual(m.ious([0,0,10,10], [[0,0,10,10],[10,0,10,10]]).tolist(), [1.0,0.0])
        for weights in ([0],[-1],[float("nan")]):
            with self.assertRaises(ValueError):
                m.rerank([], [[]], weights)


    def test_source_relocation_preserves_catalog_and_other_split(self):
        import copy
        import importlib.util
        import json
        import sys
        import tempfile
        from pathlib import Path
        from unittest import mock
        scripts=Path(__file__).resolve().parents[1]/"scripts"
        with mock.patch.object(sys,"path",[str(scripts)]+sys.path):
            spec=importlib.util.spec_from_file_location("strategy_runner_resolution",scripts/"run_strategy_exploration.py")
            runner=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
        source={"framework":"yolo","predictions":{"val":"old_val.json","test":"old_test.json"}}
        before=copy.deepcopy(source)
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            (output/"source_path_overrides.json").write_text(json.dumps({"X1":{"test":"strict_fresh_test.json"}}))
            with mock.patch.object(runner,"OUT",output),mock.patch.object(runner.S,"all_sources",return_value={"X1":source}):
                actual=runner.resolved_source("X1")
            self.assertEqual(actual["predictions"],{"val":"old_val.json","test":"strict_fresh_test.json"})
            self.assertEqual(source,before)

    def test_strict_source_audit_rejects_changed_prediction(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        m=self.module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            metadata=root/"resource/data/test.json"
            metadata.parent.mkdir(parents=True)
            metadata.write_text("{}")
            checkpoint=root/"model.pt"
            checkpoint.write_bytes(b"trusted test checkpoint")
            prediction=root/"fresh/predictions/test.bbox.json"
            prediction.parent.mkdir(parents=True)
            prediction.write_text("[]")
            summary=prediction.parent.parent/"evaluation/test_inference_summary.json"
            summary.parent.mkdir()
            summary.write_text(json.dumps(dict(checkpoint=str(checkpoint),
                checkpoint_sha256=m.sha(checkpoint),metadata_sha256=m.sha(metadata),
                prediction_sha256=m.sha(prediction),predict={"imgsz":960})))
            row={"predictions":{"test":str(prediction)}}
            with mock.patch.object(m,"ROOT",root):
                self.assertEqual(m.audit_source("X1",row,"test")["prediction"],str(prediction))
                prediction.write_text('[{"changed":true}]')
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    m.audit_source("X1",row,"test")


class RepositoryCleanupTests(unittest.TestCase):
    def test_invalid_prediction_id_types_report_errors(self):
        from ego_detection.predictions import validate_prediction_items
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory)/'test.json'
            metadata.write_text(json.dumps({'images': [{'id': 1}], 'categories': [{'id': 0}]}))
            for image_id in ([], {}, True, None):
                result = validate_prediction_items(metadata, [dict(
                    image_id=image_id, category_id=0, bbox=[0, 0, 1, 1], score=0.5)])
                self.assertFalse(result['ok'])
                self.assertEqual(result['images_with_detections'], 0)

    def test_failed_json_publication_preserves_previous_artifact(self):
        from ego_detection.artifacts import write_json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'status.json'
            write_json(path, {'status': 'completed'})
            previous = path.read_bytes()
            with self.assertRaises(ValueError):
                write_json(path, {'score': float('nan')})
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_shared_suppression_is_class_aware_and_validates_parameters(self):
        from ego_detection.postprocessing import suppress, rerank, ious
        import numpy as np
        first = dict(image_id=1, category_id=0, bbox=[0, 0, 10, 10], score=0.9)
        second = dict(first, score=0.8)
        other = dict(first, category_id=1, score=0.7)
        predictions = [first, second, other]
        self.assertEqual(suppress(predictions, {'kind': 'hard_nms', 'iou': 0.5}), [first, other])
        softened = suppress(predictions, {'kind': 'soft_nms', 'mode': 'gaussian', 'sigma': 0.5})
        self.assertEqual(len(softened), 3)
        self.assertLess(softened[-1]['score'], second['score'])
        self.assertEqual(second['score'], 0.8)
        np.testing.assert_array_equal(ious(first['bbox'], np.array([first['bbox']])), [1])
        for spec in ({'kind': 'soft_nms', 'mode': 'gaussian', 'sigma': 0},
                     {'kind': 'hard_nms', 'iou': float('nan')}, {'kind': 'unknown'}):
            with self.assertRaises(ValueError): suppress([], spec)
        with self.assertRaises(ValueError): rerank([], [[]], [1], power=float('inf'))
        self.assertEqual(rerank([first], [[first], [first]], [1e308, 1e308]), [first])

    def test_rfdetr_preparation_preserves_source_and_validation(self):
        from ego_detection.egoobjects_data import COURSE_CATEGORIES
        from ego_detection.rfdetr_data import prepare_rfdetr_data
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data = root/'data'; (data/'images').mkdir(parents=True)
            Image.new('RGB', (20, 10)).save(data/'images/1.jpg')
            categories = [{'id': i, 'name': name} for i, (_, name) in enumerate(COURSE_CATEGORIES)]
            source = {'images': [dict(id=1, width=20, height=10, file_name='1.jpg')],
                      'categories': categories, 'annotations': [dict(
                          id=1, image_id=1, category_id=0, bbox=[-2, 0, 10, 5], area=50, iscrowd=0)]}
            train = json.loads(json.dumps(source))
            train['annotations'] += [dict(id=2, image_id=1, category_id=0, bbox=[30, 0, 1, 1]),
                                     dict(id=3, image_id=1, category_id=0, bbox=[1, 0, 0, 1])]
            for split, document in [('train', train), ('val', source)]:
                (data/f'{split}.json').write_text(json.dumps(document))
            original = {p.name: p.read_bytes() for p in data.glob('*.json')}
            report = prepare_rfdetr_data(data, root/'derived')
            self.assertEqual(report['splits']['train']['dropped_annotation_ids'], [2, 3])
            self.assertEqual(report['splits']['train']['clipped_box_count'], 1)
            derived = json.loads((root/'derived/train/_annotations.coco.json').read_text())
            self.assertEqual(derived['annotations'][0]['bbox'], [0, 0, 8, 5])
            self.assertEqual(json.loads((root/'derived/valid/_annotations.coco.json').read_text())['annotations'], source['annotations'])
            self.assertFalse(report['test_split_included'])
            self.assertEqual({p.name: p.read_bytes() for p in data.glob('*.json')}, original)
            with self.assertRaises(FileExistsError): prepare_rfdetr_data(data, root/'derived')
            source['images'][0]['file_name'] = '../outside.jpg'
            (data/'val.json').write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, 'unsafe'): prepare_rfdetr_data(data, root/'unsafe')
            self.assertFalse((root/'unsafe').exists())

    def test_label_export_uses_metadata_order_and_keeps_empty_rows(self):
        from ego_detection.label_predictions import organize, convert_label
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); labels=root/'labels'; labels.mkdir()
            images = root/'images'; images.mkdir()
            Image.new('RGB', (20, 10)).save(images/'1.jpg')
            (labels/'1.txt').write_text('0 0.5 0.5 0.5 0.5 0.9\n')
            data = dict(images=[dict(id=i, file_name=f'test/{i}.jpg', width=20, height=10) for i in [2,1]], categories=[dict(id=0, name='pillow')])
            metadata = root/'test.json'; metadata.write_text(json.dumps(data))
            output = root/'submission.csv'
            self.assertTrue(organize(labels, images, output, metadata)['ok'])
            with output.open() as stream: rows=list(csv.DictReader(stream))
            self.assertEqual([r['id'] for r in rows], ['2', '1'])
            self.assertEqual(rows[0]['predictions'], '[]')
            self.assertEqual(json.loads(rows[1]['predictions'])[0]['bbox'], [5, 2.5, 10, 5])
            with self.assertRaises(FileExistsError): organize(labels, images, output, metadata)
            (labels/'1.txt').write_text('0 nan 0.5 0.5 0.5\n')
            with self.assertRaises(ValueError): convert_label(labels/'1.txt', images/'1.jpg')

    def test_submission_comparison_preserves_multiset_semantics(self):
        from ego_detection.submission_comparison import parse_submission, compare_predictions
        import csv
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'submission.csv'
            detection=dict(image_id=1, category_id=0, bbox=[0,0,2,2], score=0.8)
            with path.open('w') as stream:
                writer=csv.writer(stream);writer.writerow(['id','predictions'])
                writer.writerow([1,json.dumps([detection,detection])])
            rows, warnings=parse_submission(path)
            self.assertFalse(warnings)
            result=compare_predictions(rows,{1:[detection]},6,10)
            self.assertEqual(result['detections_only_a'],1)
            self.assertEqual(result['changed_rows'],1)

    def test_path_relocation_keeps_fingerprints_and_unrelated_paths(self):
        from ego_detection.paths import relocate
        original={'path':'/home/sujunhang/ego_detection/outputs/run/best.pt','sha256':'abcdef',
                  'others':['/tmp/example','/home/sujunhang/ego_detection_other/data']}
        result=relocate(original, Path('/temporary/project'))
        self.assertEqual(result['path'],'/temporary/project/outputs/run/best.pt')
        self.assertEqual(result['sha256'],original['sha256'])
        self.assertEqual(result['others'],original['others'])
        self.assertTrue(original['path'].startswith('/home/'))


class MaintenanceWorkflowTests(unittest.TestCase):
    def load_script(self, name):
        script = Path(__file__).resolve().parents[1]/'scripts'/f'{name}.py'
        spec = importlib.util.spec_from_file_location(name+'_test', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_actual_rsync_skips_pt_variants_and_keeps_local_files(self):
        import shutil
        import subprocess
        if shutil.which('rsync') is None:
            self.skipTest('rsync is not installed')
        module = self.load_script('sync_outputs')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.mkdir();dest=root/'dest';dest.mkdir()
            for name in ['best.pt','best.pth','best.pt.download','epoch.ckpt',
                         'predictions.json','config.yaml','train.log']:
                (source/name).write_text('test fixture')
            (dest/'local_only.json').write_text('preserve')
            command=module.command('unused',str(source),dest,root/'backup',apply=True,lightweight=True)
            command[-2]=str(source)+'/'
            subprocess.run(command,check=True,capture_output=True,text=True)
            self.assertEqual({p.name for p in dest.iterdir()},
                             {'predictions.json','config.yaml','train.log','local_only.json'})

    def test_environment_move_repairs_paths_and_preserves_compatibility(self):
        module=self.load_script('relocate_environment')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'outputs/env';(source/'bin').mkdir(parents=True)
            (source/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
            (source/'bin/tool').write_text(f'#!{source}/bin/python\n')
            site=source/'lib/python3.10/site-packages';site.mkdir(parents=True)
            (site/'own.pth').write_text(str(source/'lib')+'\n')
            destination=root/'.venvs/analysis'
            module.relocate_environment(source,destination)
            self.assertTrue(source.is_symlink())
            self.assertEqual(source.resolve(),destination.resolve())
            self.assertIn(str(destination),(destination/'bin/tool').read_text())
            self.assertIn(str(destination),(destination/'lib/python3.10/site-packages/own.pth').read_text())

    def test_archive_deduplicates_and_excludes_installed_environments(self):
        module=self.load_script('archive_reproduction_code')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'outputs';source.mkdir()
            for name in ['a.py','b.py']:(source/name).write_text('print("same source")\n')
            env=source/'odd_environment';env.mkdir();(env/'pyvenv.cfg').touch();(env/'installed.py').touch()
            records=module.archive_sources(source,root/'archive','example')
            self.assertEqual(len(records),2)
            self.assertEqual(records[0]['archive'],records[1]['archive'])
            self.assertEqual(module.check_archive(root/'archive'),2)
            (root/'archive'/records[0]['archive']).write_text('changed')
            with self.assertRaises(ValueError):module.check_archive(root/'archive')


class RelocatedConfigurationTests(unittest.TestCase):
    def test_saved_server_model_path_resolves_inside_current_project(self):
        import ego_detection.yolo26 as yolo
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=root/'outputs/run/best.pt'
            checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'test checkpoint')
            config=root/'config.yaml'
            config.write_text(yaml.safe_dump(dict(
                model='/home/sujunhang/ego_detection/outputs/run/best.pt',
                per_gpu_batch_size=1,train={'epochs':1},predict={'batch':1})))
            with patch.object(yolo,'PROJECT_ROOT',root):
                actual=yolo.load_config(config)
            self.assertEqual(actual['model'],str(checkpoint.resolve()))
            self.assertIn('/home/sujunhang/ego_detection/',config.read_text())


class ContinuationConfigTests(unittest.TestCase):
    def test_inherited_variants_change_only_the_declared_training_factor(self):
        from ego_detection.yolo26 import _load_config_document
        directory=Path(__file__).resolve().parents[1]/'configs/experiments/strategy_enhance'
        baseline=_load_config_document(directory/'continue15_control.yaml')
        for branch,expected in [('cosine',{'cos_lr':True}),('multi_scale',{'multi_scale':0.2}),
                                ('weak_augmentation',{'mosaic':0.0,'mixup':0.0,'copy_paste':0.0,'close_mosaic':0})]:
            variant=_load_config_document(directory/f'continue15_{branch}.yaml')
            self.assertEqual({k:v for k,v in baseline.items() if k!='train'},
                             {k:v for k,v in variant.items() if k!='train'})
            changes={k:variant['train'].get(k) for k in set(baseline['train'])|set(variant['train'])
                     if baseline['train'].get(k)!=variant['train'].get(k)}
            self.assertEqual(changes,expected)


class CompletedExportAuditTests(unittest.TestCase):
    def test_completed_export_is_read_only_and_rejects_tampering(self):
        from ego_detection.artifacts import file_sha256
        from ego_detection.submission import audit_submission_pair
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);metadata=root/'test.json';predictions=root/'test.bbox.json';csv=root/'submission.csv'
            metadata.write_text(json.dumps(dict(images=[dict(id=1)],categories=[dict(id=0)])))
            items=[dict(image_id=1,category_id=0,bbox=[0,0,1,1],score=0.9)]
            predictions.write_text(json.dumps(items));export_submission(metadata,predictions,csv)
            digest=file_sha256(csv);before={p.name:p.read_bytes() for p in root.iterdir()}
            for _ in range(2):self.assertTrue(audit_submission_pair(metadata,predictions,csv,digest)['csv_json_equivalent'])
            self.assertEqual({p.name:p.read_bytes() for p in root.iterdir()},before)
            items[0]['score']=0.8;predictions.write_text(json.dumps(items))
            with self.assertRaisesRegex(ValueError,'differs from saved predictions'):
                audit_submission_pair(metadata,predictions,csv,digest)
            csv.write_text('changed')
            with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
                audit_submission_pair(metadata,predictions,csv,digest)

    def test_strategy_resume_audits_existing_export_without_overwriting(self):
        from ego_detection.artifacts import file_sha256
        scripts=Path(__file__).resolve().parents[1]/'scripts'
        with patch.object(sys,'path',[str(scripts)]+sys.path):
            spec=importlib.util.spec_from_file_location('strategy_completed_test',scripts/'run_strategy_exploration.py')
            runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'outputs/study';selected=output/'selected';selected.mkdir(parents=True)
            metadata=root/'resource/data/test.json';metadata.parent.mkdir(parents=True)
            metadata.write_text(json.dumps(dict(images=[dict(id=1)],categories=[dict(id=0)])))
            predictions=selected/'test.bbox.json'
            predictions.write_text(json.dumps([dict(image_id=1,category_id=0,bbox=[0,0,1,1],score=0.9)]))
            csv=selected/'submission.csv';export_submission(metadata,predictions,csv)
            (output/'phase4_training_integration').mkdir()
            (output/'phase4_training_integration/selected_context.json').write_text('{}')
            (output/'frozen_final_recipe.json').write_text('{}')
            (output/'summary.json').write_text(json.dumps(dict(status='completed',submission_sha256=file_sha256(csv))))
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch.object(runner,'ROOT',root),patch.object(runner,'OUT',output),patch.object(runner,'status') as status:
                self.assertEqual(runner.run_all(4)['status'],'completed')
            status.assert_not_called()
            self.assertEqual({str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()},before)


class ArtifactLinkRelocationTests(unittest.TestCase):
    def test_imported_external_and_project_links_become_local(self):
        import os
        script=Path(__file__).resolve().parents[1]/'scripts/sync_outputs.py'
        spec=importlib.util.spec_from_file_location('sync_links_test',script)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();outputs=root/'outputs';outputs.mkdir()
            project_file=root/'resource/data/test.json';project_file.parent.mkdir(parents=True);project_file.write_text('{}')
            external=outputs/'external/inference_optimization/run';external.mkdir(parents=True)
            (outputs/'metadata').symlink_to('/home/sujunhang/ego_detection/resource/data/test.json')
            (outputs/'artifacts').symlink_to('/mnt/public/sujunhang/ego_detection/inference_optimization/run')
            (outputs/'relative').symlink_to('metadata')
            changes=module.relocate_links(outputs,root)
            self.assertEqual(len(changes),2)
            self.assertEqual((outputs/'metadata').resolve(),project_file)
            self.assertEqual((outputs/'artifacts').resolve(),external)
            self.assertFalse(os.path.isabs(os.readlink(outputs/'metadata')))
            self.assertEqual((outputs/'relative').resolve(),project_file)
            self.assertEqual(module.relocate_links(outputs,root),[])


class RFDETRTestViewReplayTests(unittest.TestCase):
    def test_test_view_leaf_reads_fresh_prediction_and_reuses_only_its_cache(self):
        directory = Path(__file__).resolve().parents[1] / 'research/rfdetr_inference'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.dict(os.environ, {'EGO_RFDETR_ANALYSIS_DIR': str(root)}):
                common_spec = importlib.util.spec_from_file_location('common', directory/'common.py')
                common = importlib.util.module_from_spec(common_spec)
                common_spec.loader.exec_module(common)
                with patch.dict(sys.modules, {'common': common}):
                    search_spec = importlib.util.spec_from_file_location('rfdetr_test_leaf', directory/'search.py')
                    replay = importlib.util.module_from_spec(search_spec)
                    search_spec.loader.exec_module(replay)
            path = root/'artifacts/fresh/example/test/predictions.bbox.json'
            path.parent.mkdir(parents=True)
            image_id = 9007199254741017
            low = dict(image_id=image_id, category_id=0, bbox=[0, 0, 2, 2], score=0.4)
            high = dict(image_id=image_id, category_id=0, bbox=[3, 0, 2, 2], score=0.9)
            path.write_text(json.dumps([low, high]))
            cache = {}
            with patch.object(replay, 'audit_view') as audit:
                result = replay.get('@example', 'test', cache)
                self.assertEqual(result, [high, low])
                self.assertEqual(result[0]['image_id'], image_id)
                audit.assert_called_once_with('example', 'test')
                path.write_text('must not reload an already cached leaf')
                self.assertEqual(replay.get('@example', 'test', cache), result)
                audit.assert_called_once()
