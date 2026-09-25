import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from ego_detection.data import category_mapping, validate_dataset, write_clean_train
from ego_detection.experiment import parse_official_metrics, run_baseline, set_head_classes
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


if __name__ == "__main__":
    unittest.main()
