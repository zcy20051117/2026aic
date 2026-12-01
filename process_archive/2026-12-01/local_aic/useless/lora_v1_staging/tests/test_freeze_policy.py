import torch

from sam3_lora_v1.lora import LoRALinear
from sam3_lora_v1.training import build_optimizer, configure_trainability


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.language_backbone = torch.nn.Linear(2, 2)
        self.backbone.vision_backbone = torch.nn.Module()
        self.backbone.vision_backbone.trunk = torch.nn.Module()
        self.backbone.vision_backbone.trunk.adapt = LoRALinear(torch.nn.Linear(2, 2), 2, 4)
        self.backbone.vision_backbone.neck = torch.nn.Linear(2, 2)
        self.transformer = torch.nn.Linear(2, 2)


def test_freeze_policy_and_optimizer_exclude_base_parameters():
    model = TinyModel()
    configure_trainability(model)
    assert not model.backbone.language_backbone.weight.requires_grad
    assert not model.backbone.vision_backbone.trunk.adapt.base.weight.requires_grad
    assert model.backbone.vision_backbone.trunk.adapt.lora_a.requires_grad
    assert model.backbone.vision_backbone.neck.weight.requires_grad
    optimizer = build_optimizer(model)
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group['params']}
    assert id(model.backbone.language_backbone.weight) not in optimized
    assert id(model.backbone.vision_backbone.trunk.adapt.base.weight) not in optimized
    assert id(model.backbone.vision_backbone.trunk.adapt.lora_a) in optimized
