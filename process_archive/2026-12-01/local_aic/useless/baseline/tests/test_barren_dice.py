import unittest

import torch

from baseline.barren_dice import BarrenDiceLoss


class BarrenDiceTests(unittest.TestCase):
    def test_perfect_barren_prediction_has_near_zero_loss(self):
        logits = torch.full((1, 8, 2, 2), -20.0)
        logits[:, 4] = 20.0
        target = torch.full((1, 2, 2), 4)
        self.assertLess(BarrenDiceLoss()(logits, target).item(), 1e-5)

    def test_ignore_pixels_do_not_affect_loss(self):
        logits = torch.zeros((1, 8, 1, 2))
        target = torch.tensor([[[4, 255]]])
        loss = BarrenDiceLoss()(logits, target)
        logits[:, :, :, 1] = torch.tensor([100., -100., 0., 0., -100., 0., 0., 0.]).view(1, 8, 1)
        self.assertAlmostEqual(loss.item(), BarrenDiceLoss()(logits, target).item(), places=6)

    def test_non_barren_image_has_zero_dice_and_positive_image_backpropagates(self):
        logits = torch.zeros((2, 8, 2, 2), requires_grad=True)
        target = torch.tensor([[[0, 0], [0, 0]], [[4, 4], [0, 0]]])
        loss = BarrenDiceLoss(loss_weight=0.5)(logits, target)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertEqual(logits.grad[0].abs().sum().item(), 0.0)
        self.assertGreater(logits.grad[1].abs().sum().item(), 0.0)

    def test_loss_has_mmseg_interface(self):
        criterion = BarrenDiceLoss(loss_weight=0.5)
        self.assertEqual(criterion.loss_name, "loss_barren_dice")
        logits = torch.zeros((1, 8, 1, 1))
        target = torch.tensor([[[4]]])
        self.assertAlmostEqual(criterion(logits, target, weight=None, ignore_index=255).item(),
                               0.5 * (1 - (2 * .125 + 1) / (.125 + 1 + 1)))


if __name__ == "__main__":
    unittest.main()
