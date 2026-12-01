import unittest

import torch
import torch.nn.functional as F

from baseline.focal_ce import FocalCrossEntropyLoss


class FocalCrossEntropyTests(unittest.TestCase):
    def test_gamma_zero_matches_weighted_ce_and_ignores_255(self):
        logits = torch.tensor([[[[2.0, 0.0, 1.0]], [[0.0, 2.0, 0.0]]]], requires_grad=True)
        labels = torch.tensor([[[0, 1, 255]]])
        loss = FocalCrossEntropyLoss(gamma=0, class_weight=[1, 2])(logits, labels[:, None])
        expected = F.cross_entropy(logits[:, :, :, :2], labels[:, :, :2],
                                   weight=torch.tensor([1.0, 2.0]), reduction="sum") / 2
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertEqual(logits.grad[0, :, 0, 2].abs().sum().item(), 0)

    def test_hard_example_gets_larger_focal_factor(self):
        logits = torch.tensor([[[[3.0, -3.0]], [[-3.0, 3.0]]]])
        labels = torch.zeros((1, 1, 2), dtype=torch.long)
        gamma0 = FocalCrossEntropyLoss(gamma=0, class_weight=[1, 1])(logits, labels)
        gamma2 = FocalCrossEntropyLoss(gamma=2, class_weight=[1, 1])(logits, labels)
        self.assertLess(gamma2.item(), gamma0.item())
        self.assertGreater(gamma2.item(), 0)

    def test_all_ignored_is_zero_and_auxiliary_scale(self):
        logits = torch.randn(1, 8, 2, 2, requires_grad=True)
        labels = torch.full((1, 2, 2), 255, dtype=torch.long)
        main = FocalCrossEntropyLoss(class_weight=[1, 1, 1, 1, 2, 1, 1, 1])
        self.assertEqual(main(logits, labels).item(), 0)
        main(logits, labels).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        labels[0, 0, 0] = 4
        aux = FocalCrossEntropyLoss(class_weight=[1, 1, 1, 1, 2, 1, 1, 1],
                                    loss_weight=0.4)
        self.assertTrue(torch.allclose(aux(logits, labels), 0.4 * main(logits, labels)))


if __name__ == "__main__":
    unittest.main()
