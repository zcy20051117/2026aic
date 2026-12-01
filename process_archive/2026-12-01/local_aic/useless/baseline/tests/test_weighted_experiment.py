import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from baseline.weighted_experiment import (
    BARREN_CLASS_WEIGHTS, EarlyStopper, barren_precision_recall,
    configure_class_weights, load_model_only,
    finetune_lr_factor,
)


class WeightedExperimentTests(unittest.TestCase):
    def test_barren_weight_applies_to_both_heads(self):
        model = nn.Module()
        model.decode_head = nn.Module()
        model.auxiliary_head = nn.Module()
        model.decode_head.loss_decode = nn.Module()
        model.auxiliary_head.loss_decode = nn.Module()
        model.decode_head.loss_decode.class_weight = None
        model.auxiliary_head.loss_decode.class_weight = None
        configure_class_weights(model)
        self.assertEqual(BARREN_CLASS_WEIGHTS, [1, 1, 1, 1, 2, 1, 1, 1])
        self.assertEqual(model.decode_head.loss_decode.class_weight, BARREN_CLASS_WEIGHTS)
        self.assertEqual(model.auxiliary_head.loss_decode.class_weight, BARREN_CLASS_WEIGHTS)

    def test_load_model_only_ignores_optimizer_and_epoch_state(self):
        source = nn.Linear(2, 1)
        target = nn.Linear(2, 1)
        with torch.no_grad():
            source.weight.fill_(3)
            source.bias.fill_(4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pth"
            torch.save({"model": source.state_dict(), "optimizer": "not-an-optimizer-state",
                        "epoch": 42, "best_miou": 0.78136}, path)
            metadata = load_model_only(target, path)
        self.assertTrue(torch.equal(target.weight, source.weight))
        self.assertTrue(torch.equal(target.bias, source.bias))
        self.assertEqual(metadata["source_epoch"], 42)
        self.assertAlmostEqual(metadata["source_best_miou"], 0.78136)

    def test_early_stop_uses_miou_and_four_nonimproving_epochs(self):
        stopper = EarlyStopper(patience=4)
        self.assertEqual(stopper.update(0.7), (True, False))
        for score in (0.69, 0.7, 0.68):
            self.assertEqual(stopper.update(score), (False, False))
        self.assertEqual(stopper.update(0.69), (False, True))
        self.assertEqual(stopper.update(0.71), (True, False))

    def test_finetune_lr_reaches_tenth_of_start(self):
        self.assertEqual(finetune_lr_factor(0, 100), 1.0)
        self.assertAlmostEqual(finetune_lr_factor(50, 100), 0.55)
        self.assertAlmostEqual(finetune_lr_factor(100, 100), 0.1)

    def test_barren_precision_recall_ignore_other_classes(self):
        confusion = [[0] * 8 for _ in range(8)]
        confusion[4][4] = 6
        confusion[4][5] = 4
        confusion[5][4] = 2
        result = barren_precision_recall({"confusion_matrix": confusion})
        self.assertAlmostEqual(result["barren_precision"], 0.75)
        self.assertAlmostEqual(result["barren_recall"], 0.6)


if __name__ == "__main__":
    unittest.main()
