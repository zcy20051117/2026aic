"""Freeze policy and optimizer construction for SAM3 LoRA v1."""

from __future__ import annotations

import torch


def configure_trainability(model: torch.nn.Module) -> None:
    """Freeze text and all vision-base weights; retain LoRA + task layers."""
    for name, parameter in model.named_parameters():
        is_text = name.startswith("backbone.language_backbone.")
        is_vision_trunk = name.startswith("backbone.vision_backbone.trunk.")
        is_lora = name.endswith(".lora_a") or name.endswith(".lora_b")
        parameter.requires_grad_(is_lora or (not is_text and not is_vision_trunk))


def _layernorm_parameter_names(model: torch.nn.Module) -> set[str]:
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.LayerNorm):
            for parameter_name, _ in module.named_parameters(recurse=False):
                names.add(f"{module_name}.{parameter_name}" if module_name else parameter_name)
    return names


def build_optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    """Create only the prescribed LoRA/task/bias-LayerNorm AdamW groups."""
    norm_names = _layernorm_parameter_names(model)
    lora, task_decay, task_no_decay = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".lora_a") or name.endswith(".lora_b"):
            lora.append(parameter)
        elif name.endswith(".bias") or name in norm_names:
            task_no_decay.append(parameter)
        else:
            task_decay.append(parameter)
    groups = [
        {"params": lora, "lr": 1e-4, "weight_decay": 0.0, "name": "lora"},
        {"params": task_decay, "lr": 8e-5, "weight_decay": 0.1, "name": "task"},
        {"params": task_no_decay, "lr": 8e-5, "weight_decay": 0.0, "name": "task_no_decay"},
    ]
    if not lora or not (task_decay or task_no_decay):
        raise RuntimeError("LoRA and task-layer parameter groups must both be non-empty")
    return torch.optim.AdamW(groups)


def parameter_census(model: torch.nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    lora = sum(parameter.numel() for name, parameter in model.named_parameters() if parameter.requires_grad and (name.endswith(".lora_a") or name.endswith(".lora_b")))
    return {"total_parameters": total, "frozen_parameters": total-trainable, "trainable_parameters": trainable, "lora_parameters": lora, "full_train_task_parameters": trainable-lora, "trainable_ratio": trainable/total}
