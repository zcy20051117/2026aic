import unittest

import torch
from torch import nn

from baseline.model import CLASSIFIER_KEYS, freeze_backbone, select_pretrained_tensors


class ModelTests(unittest.TestCase):
    def test_only_task_classifiers_are_excluded(self):
        source = {"backbone.weight": torch.ones(2), "decode_head.weight": torch.ones(2)}
        source.update({key: torch.ones(150) for key in CLASSIFIER_KEYS})
        selected, skipped = select_pretrained_tensors(source)
        self.assertEqual(set(selected), {"backbone.weight", "decode_head.weight"})
        self.assertEqual(set(skipped), CLASSIFIER_KEYS)

    def test_freeze_backbone_keeps_both_heads_trainable(self):
        model = nn.Module()
        model.backbone = nn.Linear(2, 2)
        model.decode_head = nn.Linear(2, 2)
        model.auxiliary_head = nn.Linear(2, 2)
        freeze_backbone(model)
        self.assertFalse(any(p.requires_grad for p in model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.decode_head.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.auxiliary_head.parameters()))


if __name__ == "__main__":
    unittest.main()
