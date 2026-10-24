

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
