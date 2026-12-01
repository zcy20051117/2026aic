"""Adapter-only optimizer construction and parameter accounting."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .adapters import ConvLoRA, LinearLoRA, iter_attention_adapter_parameters
from .constants import LORA_LR, REQUIRED_GROUPS, WEIGHT_DECAY
from .injection import iter_adapter_parameters
from .model_introspection import _vision_trunk_prefixes


def build_adapter_optimizer(model: nn.Module) -> torch.optim.AdamW:
    """Build the protocol optimizer after proving exact parameter identity."""

    adapter_parameters = tuple(iter_adapter_parameters(model))
    if not adapter_parameters:
        raise RuntimeError("Adapter parameter set is empty")
    adapter_ids = {id(parameter) for parameter in adapter_parameters}
    trainable_ids = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if adapter_ids != trainable_ids or not all(parameter.requires_grad for parameter in adapter_parameters):
        raise RuntimeError(
            "Adapter/trainable parameter mismatch: "
            f"adapters={len(adapter_ids)}, trainable={len(trainable_ids)}"
        )

    optimizer = torch.optim.AdamW(
        adapter_parameters,
        lr=LORA_LR,
        weight_decay=WEIGHT_DECAY,
    )
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if optimizer_ids != adapter_ids:
        raise RuntimeError("Optimizer parameter-group identity mismatch")
    return optimizer


def _vision_parameter_ids(model: nn.Module) -> set[int]:
    identifiers: set[int] = set()
    for prefix in _vision_trunk_prefixes(model):
        identifiers.update(id(parameter) for parameter in model.get_submodule(prefix).parameters())
    return identifiers


def parameter_census(model: nn.Module) -> dict[str, Any]:
    """Return a reconciled global and seven-group parameter census."""

    parameters = tuple(model.parameters())
    adapter_ids = {id(parameter) for parameter in iter_adapter_parameters(model)}
    vision_ids = _vision_parameter_ids(model)
    if adapter_ids & vision_ids:
        raise RuntimeError("Vision backbone LoRA target count must remain zero")

    linear_lora_params = 0
    conv_lora_params = 0
    group_breakdown: dict[str, dict[str, int]] = {
        group: {
            "adapter_targets": 0,
            "base_params": 0,
            "linear_lora_params": 0,
            "conv_lora_params": 0,
            "adapter_params": 0,
            "trainable_params": 0,
        }
        for group in (*REQUIRED_GROUPS, "Other")
    }
    for module in model.modules():
        if not isinstance(module, (LinearLoRA, ConvLoRA)):
            continue
        group = getattr(module, "lora_major_module", "Other")
        if group not in group_breakdown:
            group = "Other"
        values = group_breakdown[group]
        values["adapter_targets"] += 1
        values["base_params"] += sum(parameter.numel() for parameter in module.base.parameters())
        if isinstance(module, LinearLoRA):
            count = module.lora_a.numel() + module.lora_b.numel()
            linear_lora_params += count
            values["linear_lora_params"] += count
        else:
            count = module.lora_a.weight.numel() + module.lora_b.weight.numel()
            conv_lora_params += count
            values["conv_lora_params"] += count
        values["adapter_params"] += count
        values["trainable_params"] += sum(
            parameter.numel()
            for parameter in iter_adapter_parameters(module)
            if parameter.requires_grad
        )

    for module in model.modules():
        if not getattr(module, "_sam3_lora_v2_qkv_injected", False):
            continue
        group = getattr(module, "lora_major_module", "Other")
        if group not in group_breakdown:
            group = "Other"
        adapter_parameters = tuple(iter_attention_adapter_parameters(module))
        adapter_count = sum(parameter.numel() for parameter in adapter_parameters)
        base_count = 0
        parametrizations = getattr(module, "parametrizations", None)
        if parametrizations is not None:
            for name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
                if hasattr(parametrizations, name):
                    base_count += getattr(parametrizations, name).original.numel()
        values = group_breakdown[group]
        values["adapter_targets"] += 1
        values["base_params"] += base_count
        values["linear_lora_params"] += adapter_count
        values["adapter_params"] += adapter_count
        values["trainable_params"] += sum(
            parameter.numel() for parameter in adapter_parameters if parameter.requires_grad
        )
        linear_lora_params += adapter_count

    total_model_params = sum(parameter.numel() for parameter in parameters)
    vision_backbone_params = sum(
        parameter.numel() for parameter in parameters if id(parameter) in vision_ids
    )
    adapter_params = linear_lora_params + conv_lora_params
    non_backbone_base_params = total_model_params - vision_backbone_params - adapter_params
    frozen_params = sum(parameter.numel() for parameter in parameters if not parameter.requires_grad)
    total_trainable_params = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    ratio = total_trainable_params / total_model_params if total_model_params else 0.0

    if total_model_params != vision_backbone_params + non_backbone_base_params + adapter_params:
        raise RuntimeError("Parameter census category reconciliation failed")
    if total_model_params != frozen_params + total_trainable_params:
        raise RuntimeError("Frozen/trainable parameter census reconciliation failed")

    return {
        "total_model_params": total_model_params,
        "vision_backbone_params": vision_backbone_params,
        "non_backbone_base_params": non_backbone_base_params,
        "frozen_params": frozen_params,
        "linear_lora_params": linear_lora_params,
        "conv_lora_params": conv_lora_params,
        "total_trainable_params": total_trainable_params,
        "trainable_ratio": ratio,
        "ratio": ratio,
        "group_breakdown": group_breakdown,
    }
