import unittest

import torch
from torch import nn

from baseline.dice_copypaste_train import SOURCE, DualBest, attach_barren_dice


class DiceCopyPasteTrainTests(unittest.TestCase):
    def test_source_is_highest_plain_miou_weighted_checkpoint(self):
        self.assertEqual(SOURCE.as_posix(),
            "/root/autodl-tmp/aic/code4/baseline/outputs/barren_weight2_from_best/best.pth")

    def test_two_best_scores_are_tracked_independently(self):
        selector = DualBest(patience=4)
        self.assertEqual(selector.update(.78, .46), (True, True, False))
        self.assertEqual(selector.update(.79, .45), (True, False, False))
        self.assertEqual(selector.update(.77, .47), (False, True, False))
        for _ in range(3):
            self.assertEqual(selector.update(.77, .46), (False, False, False))
        self.assertEqual(selector.update(.77, .46), (False, False, True))
        self.assertEqual(selector.best_miou, .79)
        self.assertEqual(selector.best_barren_iou, .47)

    def test_dice_is_added_only_to_main_head(self):
        model = nn.Module()
        model.decode_head = nn.Module()
        model.auxiliary_head = nn.Module()
        model.decode_head.loss_decode = nn.Identity()
        model.auxiliary_head.loss_decode = nn.Identity()
        attach_barren_dice(model, coefficient=0.5)
        self.assertIsInstance(model.decode_head.loss_decode, nn.ModuleList)
        self.assertEqual(len(model.decode_head.loss_decode), 2)
        self.assertEqual(model.decode_head.loss_decode[1].loss_name, "loss_barren_dice")
        self.assertIsInstance(model.auxiliary_head.loss_decode, nn.Identity)


if __name__ == "__main__":
    unittest.main()
