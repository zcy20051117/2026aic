import unittest

from torch import nn

from baseline.focal_dice_train import SOURCE, OUTPUT, attach_focal_dice
from baseline.focal_ce import FocalCrossEntropyLoss
from baseline.barren_dice import BarrenDiceLoss


class FocalDiceTrainTests(unittest.TestCase):
    def test_isolated_source_and_output(self):
        self.assertEqual(SOURCE.name, "best.pth")
        self.assertEqual(SOURCE.parent.name, "barren_weight2_from_best")
        self.assertEqual(OUTPUT.name, "barren_focalce_dice_from_weight2")

    def test_main_focal_and_dice_aux_focal(self):
        model = nn.Module()
        model.decode_head = nn.Module()
        model.auxiliary_head = nn.Module()
        model.decode_head.loss_decode = nn.Identity()
        model.auxiliary_head.loss_decode = nn.Identity()
        attach_focal_dice(model)
        self.assertIsInstance(model.decode_head.loss_decode, nn.ModuleList)
        main_focal, dice = model.decode_head.loss_decode
        self.assertIsInstance(main_focal, FocalCrossEntropyLoss)
        self.assertIsInstance(dice, BarrenDiceLoss)
        self.assertEqual(main_focal.class_weight[4], 2)
        self.assertEqual(dice.loss_weight, 0.5)
        self.assertIsInstance(model.auxiliary_head.loss_decode, FocalCrossEntropyLoss)
        self.assertEqual(model.auxiliary_head.loss_decode.loss_weight, 0.4)


if __name__ == "__main__":
    unittest.main()
