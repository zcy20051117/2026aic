"""Safe instance-level controls for the frozen SAM3 vision trunk."""
from __future__ import annotations

from typing import Any

import torch
import types
from torch import nn

from .nested import detach_nested


def vision_trunk(model: nn.Module) -> nn.Module:
    """Return the trainable-boundary predecessor: SAM3's ViT trunk only."""
    try:
        return model.backbone.vision_backbone.trunk
    except AttributeError as error:
        raise RuntimeError("SAM3 vision trunk path backbone.vision_backbone.trunk is unavailable") from error


def lock_vision_backbone_eval(model: nn.Module) -> nn.Module:
    """Keep the complete frozen ViT trunk in eval mode after model.train()."""
    trunk = vision_trunk(model)
    trunk.eval()
    return trunk


def forward_backbone_no_grad(backbone: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Run a frozen backbone without autograd and detach its exact output tree."""
    with torch.no_grad():
        output = backbone(*args, **kwargs)
    return detach_nested(output)


def install_no_grad_vision_trunk(model: nn.Module) -> nn.Module:
    """Patch this live model instance so its frozen ViT trunk builds no graph."""
    trunk = lock_vision_backbone_eval(model)
    if getattr(trunk, "_sam3_lora_v2_no_grad_installed", False):
        return trunk
    original_forward = trunk.forward
    def forward(_self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return forward_backbone_no_grad(original_forward, *args, **kwargs)
    trunk._sam3_lora_v2_original_forward = original_forward
    trunk.forward = types.MethodType(forward, trunk)
    trunk._sam3_lora_v2_no_grad_installed = True
    return trunk
