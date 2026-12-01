"""Validated LoRA injection and global base-parameter freezing."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from torch import nn

from .adapters import (
    ConvLoRA,
    LinearLoRA,
    PackedQKVLoRA,
    WeightLoRA,
    inject_attention_qkv_lora,
    is_attention_module,
    iter_attention_adapter_parameters,
)
from .constants import REQUIRED_GROUPS
from .model_introspection import _under_prefix, _vision_trunk_prefixes


INJECTION_METADATA_ATTRIBUTE = "_sam3_lora_v2_injection_metadata"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no", ""}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Expected a boolean scan value, got {value!r}")


def _replace_module(model: nn.Module, full_name: str, replacement: nn.Module) -> None:
    parent_name, separator, child_name = full_name.rpartition(".")
    parent = model.get_submodule(parent_name) if separator else model
    if child_name not in parent._modules:
        raise KeyError(f"Module path is not a direct registered child: {full_name}")
    parent._modules[child_name] = replacement


def _validated_targets(
    model: nn.Module,
    scan_rows: Iterable[dict[str, Any]],
) -> list[tuple[dict[str, Any], nn.Module]]:
    selected: list[tuple[dict[str, Any], nn.Module]] = []
    selected_names: set[str] = set()
    vision_prefixes = _vision_trunk_prefixes(model)

    for row in scan_rows:
        if not _as_bool(row.get("selected_for_lora", False)):
            continue
        name = str(row.get("full_module_name", "")).strip()
        group = str(row.get("major_module", "")).strip()
        if not name:
            raise RuntimeError("Selected scan row has no full_module_name")
        if name in selected_names:
            raise RuntimeError(f"Duplicate selected scan row: {name}")
        selected_names.add(name)
        if group not in REQUIRED_GROUPS:
            raise RuntimeError(f"Selected scan row has non-required group {group!r}: {name}")
        if _under_prefix(name, vision_prefixes):
            raise RuntimeError(f"Refusing LoRA injection into vision backbone module: {name}")
        if "lora_eligible" in row and not _as_bool(row["lora_eligible"]):
            raise RuntimeError(f"Selected scan row is not LoRA-eligible: {name}")

        try:
            module = model.get_submodule(name)
        except (AttributeError, KeyError) as error:
            raise RuntimeError(f"Selected scan module does not exist: {name}") from error
        expected_type = str(row.get("module_type", "")).strip()
        if isinstance(module, nn.Linear) and expected_type == "Linear":
            pass
        elif isinstance(module, nn.Conv2d) and expected_type == "Conv2d":
            if module.groups != 1:
                raise RuntimeError(f"Selected grouped Conv2d is not LoRA-eligible: {name}")
        elif isinstance(module, nn.Conv2d):
            raise RuntimeError(
                f"Selected scan row type mismatch for {name}: "
                f"row={expected_type!r}, live={type(module).__name__!r}"
            )
        elif is_attention_module(module) and expected_type == "MultiheadAttention":
            pass
        else:
            raise RuntimeError(
                f"Selected scan row type mismatch for {name}: "
                f"row={expected_type!r}, live={type(module).__name__!r}"
            )

        scanned_base_count = row.get("base_param_count")
        if scanned_base_count not in (None, ""):
            live_base_count = sum(parameter.numel() for parameter in module.parameters(recurse=False))
            if int(scanned_base_count) != live_base_count:
                raise RuntimeError(
                    f"Selected scan row base parameter mismatch for {name}: "
                    f"row={scanned_base_count}, live={live_base_count}"
                )
        selected.append((dict(row), module))

    selected_groups = {str(row["major_module"]).strip() for row, _module in selected}
    missing = [group for group in REQUIRED_GROUPS if group not in selected_groups]
    if missing:
        raise RuntimeError(f"Required LoRA groups have zero injected adapters: {', '.join(missing)}")
    return selected


def inject_seven_module_lora(
    model: nn.Module,
    scan_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inject exactly the targets selected by an authoritative Task 3 scan.

    Validation is completed for every selected row before the first mutation so
    a failed hard gate cannot leave a partially injected model behind.
    """

    targets = _validated_targets(model, scan_rows)
    metadata: list[dict[str, Any]] = []
    for row, base in targets:
        wrapper: LinearLoRA | ConvLoRA
        if isinstance(base, nn.Linear):
            wrapper = LinearLoRA(base)
            rank = int(wrapper.lora_a.shape[0])
            adapter_count = wrapper.lora_a.numel() + wrapper.lora_b.numel()
            module_type = "Linear"
        elif isinstance(base, nn.Conv2d):
            wrapper = ConvLoRA(base)
            rank = int(wrapper.lora_a.out_channels)
            adapter_count = wrapper.lora_a.weight.numel() + wrapper.lora_b.weight.numel()
            module_type = "Conv2d"

        else:
            name = str(row["full_module_name"]).strip()
            group = str(row["major_module"]).strip()
            inject_attention_qkv_lora(base, group, name)
            parameters = tuple(iter_attention_adapter_parameters(base))
            rank = min(parameter.shape[0] for parameter in parameters if parameter.ndim == 2)
            metadata.append(
                {
                    "major_module": group,
                    "full_module_name": name,
                    "module_type": "MultiheadAttention",
                    "effective_rank": rank,
                    "alpha": 2 * rank,
                    "base_parameter_count": sum(
                        parameter.numel() for parameter in base.parameters(recurse=False)
                    ),
                    "adapter_parameter_count": sum(parameter.numel() for parameter in parameters),
                }
            )
            continue

        name = str(row["full_module_name"]).strip()
        group = str(row["major_module"]).strip()
        wrapper.lora_major_module = group
        wrapper.lora_full_module_name = name
        _replace_module(model, name, wrapper)
        metadata.append(
            {
                "major_module": group,
                "full_module_name": name,
                "module_type": module_type,
                "effective_rank": rank,
                "alpha": int(wrapper.alpha_eff),
                "base_parameter_count": sum(
                    parameter.numel() for parameter in wrapper.base.parameters()
                ),
                "adapter_parameter_count": adapter_count,
            }
        )

    setattr(model, INJECTION_METADATA_ATTRIBUTE, tuple(metadata))
    return metadata


def iter_adapter_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield every adapter parameter exactly once."""

    seen: set[int] = set()
    for module in model.modules():
        if isinstance(module, LinearLoRA):
            candidates = (module.lora_a, module.lora_b)
        elif isinstance(module, ConvLoRA):
            candidates = (module.lora_a.weight, module.lora_b.weight)
        else:
            continue
        for parameter in candidates:
            if id(parameter) not in seen:
                seen.add(id(parameter))
                yield parameter
    for parameter in iter_attention_adapter_parameters(model):
        if id(parameter) not in seen:
            seen.add(id(parameter))
            yield parameter


def vision_backbone_lora_target_count(model: nn.Module) -> int:
    prefixes = _vision_trunk_prefixes(model)
    return sum(
        (
            isinstance(module, (LinearLoRA, ConvLoRA))
            or getattr(module, "_sam3_lora_v2_qkv_injected", False)
        )
        and _under_prefix(name, prefixes)
        for name, module in model.named_modules()
        if name
    )


def freeze_base_parameters(model: nn.Module) -> None:
    """Freeze the complete model, then unlock only verified LoRA parameters."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if vision_backbone_lora_target_count(model):
        raise RuntimeError("Vision backbone LoRA target count must remain zero")
    for parameter in iter_adapter_parameters(model):
        parameter.requires_grad_(True)


def relock_vision_backbone_eval(model: nn.Module) -> None:
    """Restore every discovered frozen vision trunk to evaluation mode."""

    for prefix in _vision_trunk_prefixes(model):
        model.get_submodule(prefix).eval()
