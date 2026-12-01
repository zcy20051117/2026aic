from __future__ import annotations

import torch
from torch import nn


GROUPS = (
    "lora",
    "bridge",
    "sam_mask_decoder",
    "qwen_base",
    "qwen_visual",
    "sam_encoder",
    "other",
)
TRAINABLE_GROUPS = ("lora", "bridge", "sam_mask_decoder")
FROZEN_GROUPS = ("qwen_base", "qwen_visual", "sam_encoder")


def classify_parameter_name(name: str) -> str:
    lowered = name.lower()
    if "lora_" in lowered or ".modules_to_save." in lowered:
        return "lora"
    if lowered.startswith("text_hidden_fcs."):
        return "bridge"
    if lowered.startswith("grounding_encoder."):
        if ".sam_mask_decoder." in lowered:
            return "sam_mask_decoder"
        return "sam_encoder"
    if lowered.startswith("mllm.") or lowered.startswith("model."):
        if ".visual." in lowered or ".vision_model." in lowered:
            return "qwen_visual"
        return "qwen_base"
    return "other"


def classify_parameters(model: nn.Module) -> dict[str, list[str]]:
    grouped = {group: [] for group in GROUPS}
    for name, _ in model.named_parameters():
        grouped[classify_parameter_name(name)].append(name)
    return grouped


def _group_report(model: nn.Module) -> dict[str, dict[str, int | float]]:
    report = {
        group: {
            "parameters": 0,
            "trainable_parameters": 0,
            "gradient_parameters": 0,
            "nonzero_gradient_parameters": 0,
        }
        for group in GROUPS
    }
    for name, parameter in model.named_parameters():
        item = report[classify_parameter_name(name)]
        count = parameter.numel()
        item["parameters"] += count
        if parameter.requires_grad:
            item["trainable_parameters"] += count
        if parameter.grad is not None:
            item["gradient_parameters"] += count
            if not bool(torch.isfinite(parameter.grad).all()):
                raise AssertionError(f"non-finite gradient in {name}")
            if bool(torch.count_nonzero(parameter.grad)):
                item["nonzero_gradient_parameters"] += count
    return report


def assert_parameter_policy(model: nn.Module) -> dict[str, dict[str, int | float]]:
    report = _group_report(model)
    for group in TRAINABLE_GROUPS:
        if report[group]["parameters"] == 0:
            raise AssertionError(f"required parameter group is empty: {group}")
        if report[group]["trainable_parameters"] != report[group]["parameters"]:
            raise AssertionError(f"required group is not fully trainable: {group}")
    for group in FROZEN_GROUPS:
        if report[group]["parameters"] == 0:
            raise AssertionError(f"required parameter group is empty: {group}")
        if report[group]["trainable_parameters"] != 0:
            raise AssertionError(f"required group is not fully frozen: {group}")
    return report


def assert_bf16_frozen_base(model: nn.Module) -> dict[str, int]:
    """Reject accidental FP32 expansion of the frozen Qwen backbone."""
    counts = {"qwen_base": 0, "qwen_visual": 0}
    wrong: dict[str, list[str]] = {group: [] for group in counts}
    for name, parameter in model.named_parameters():
        group = classify_parameter_name(name)
        if group not in counts or parameter.requires_grad or not parameter.is_floating_point():
            continue
        counts[group] += parameter.numel()
        if parameter.dtype != torch.bfloat16:
            wrong[group].append(f"{name}:{parameter.dtype}")
    for group, count in counts.items():
        if count == 0:
            raise AssertionError(f"no frozen floating-point parameters found for {group}")
        if wrong[group]:
            raise AssertionError(
                f"{group} must remain BF16; incompatible parameters={wrong[group][:5]}"
            )
    return counts


def assert_expected_gradients(
    model: nn.Module,
    loss: torch.Tensor,
) -> dict[str, dict[str, int | float]]:
    if loss.numel() != 1 or not bool(torch.isfinite(loss)):
        raise AssertionError("loss must be one finite scalar")
    model.zero_grad(set_to_none=True)
    loss.backward()
    report = assert_parameter_policy(model)
    for group in TRAINABLE_GROUPS:
        if report[group]["nonzero_gradient_parameters"] == 0:
            raise AssertionError(f"required group has no nonzero gradient: {group}")
    for group in FROZEN_GROUPS:
        if report[group]["gradient_parameters"] != 0:
            raise AssertionError(f"frozen group received gradients: {group}")
    return report
