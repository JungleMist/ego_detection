import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ego_detection.__main__ import main
from ego_detection.data import category_mapping, validate_dataset, write_clean_train
from ego_detection.experiment import evaluate, parse_official_metrics, prepare, run_baseline, set_head_classes
from ego_detection.image_preprocessing import preprocess_images
from ego_detection.predictions import validate_predictions, xyxy_to_xywh
from ego_detection.runs import new_run_dir, write_record
from ego_detection.submission import export_submission, validate_submission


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

    def test_baseline_uses_best_checkpoint_for_test_inference(self):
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
        self.assertEqual(inference.call_args_list[0].kwargs, {})
        inference.assert_called_with(run_dir, "test", checkpoint=run_dir / "checkpoints/best.pth")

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


if __name__ == "__main__":
    unittest.main()
