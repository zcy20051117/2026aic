import torch
from torch import nn

from sam3_lora_v2.frozen_backbone import (
    forward_backbone_no_grad,
    lock_vision_backbone_eval,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.vision_backbone = nn.Module()
        self.backbone.vision_backbone.trunk = nn.Sequential(nn.Dropout(0.5), nn.Linear(3, 3))


def test_lock_vision_backbone_eval_after_model_train():
    model = TinyModel().train()
    lock_vision_backbone_eval(model)
    assert model.training is True
    assert model.backbone.vision_backbone.trunk.training is False


def test_no_grad_backbone_output_is_detached_and_numerically_equal():
    model = TinyModel().eval()
    trunk = model.backbone.vision_backbone.trunk
    inputs = torch.randn(2, 3)
    expected = trunk(inputs)
    actual = forward_backbone_no_grad(trunk, inputs)
    assert torch.equal(actual, expected)
    assert actual.requires_grad is False
