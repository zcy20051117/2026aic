import unittest

import torch
from torch import nn

from baseline.engine import accumulation_steps, forward_loss, lr_factor
from baseline.model import freeze_backbone


class FakeSegmentor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 4, 1)
        self.decode_head = nn.Conv2d(4, 8, 1)
        self.auxiliary_head = nn.Conv2d(4, 8, 1)
        self.with_auxiliary_head = True

    def extract_feat(self, image):
        return self.backbone(image)

    def _decode_head_forward_train(self, features, metas, target):
        return {"decode.loss_ce": self.decode_head(features).square().mean()}

    def _auxiliary_head_forward_train(self, features, metas, target):
        return {"aux.loss_ce": self.auxiliary_head(features).square().mean() * 0.4}


class EngineTests(unittest.TestCase):
    def test_frozen_backbone_has_no_gradient_after_loss(self):
        model = FakeSegmentor()
        freeze_backbone(model)
        loss, components = forward_loss(
            model, torch.ones(2, 3, 4, 4), torch.zeros(2, 1, 4, 4),
            [{}, {}],
        )
        loss.backward()
        self.assertIsNone(model.backbone.weight.grad)
        self.assertIsNotNone(model.decode_head.weight.grad)
        self.assertIsNotNone(model.auxiliary_head.weight.grad)
        self.assertEqual(set(components), {"decode.loss_ce", "aux.loss_ce"})

    def test_schedule_and_accumulation(self):
        self.assertEqual(accumulation_steps(4, 8), 2)
        self.assertEqual(accumulation_steps(2, 8), 4)
        self.assertAlmostEqual(lr_factor(99, 1000, 100), 1.0)
        self.assertAlmostEqual(lr_factor(999, 1000, 100), 1 / 900)


if __name__ == "__main__":
    unittest.main()
