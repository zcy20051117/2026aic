import torch
from torch import nn

from sam3_lora_v2.frozen_backbone import (
    forward_backbone_no_grad,
    install_no_grad_vision_trunk,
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


def test_install_no_grad_vision_trunk_is_idempotent_and_relocks_eval():
    model = TinyModel().train()
    trunk = install_no_grad_vision_trunk(model)
    original = trunk._sam3_lora_v2_original_forward
    first_function = trunk.forward.__func__

    model.train()
    same_trunk = install_no_grad_vision_trunk(model)

    assert same_trunk is trunk
    assert same_trunk._sam3_lora_v2_original_forward is original
    assert same_trunk.forward.__func__ is first_function
    assert same_trunk.training is False
