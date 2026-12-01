"""Discover and classify live SAM3 LoRA candidates by module ownership."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from .constants import REQUIRED_GROUPS
from .adapters import is_attention_module


CSV_FIELDS = (
    "major_module",
    "full_module_name",
    "module_type",
    "input_features_or_channels",
    "output_features_or_channels",
    "kernel_size",
    "stride",
    "padding",
    "dilation",
    "groups",
    "base_param_count",
    "lora_eligible",
    "selected_for_lora",
    "reason_if_not_selected",
    "adapter_kind",
)


def _parts(name: str) -> tuple[str, ...]:
    return tuple(part.casefold() for part in name.split(".") if part)


def _has_part(parts: tuple[str, ...], *values: str) -> bool:
    return any(part in values for part in parts)


def training_path_exclusion_reason(name: str) -> str:
    """Explain real SAM3 leaves disconnected from the approved v2 objective."""
    if name.startswith("backbone.vision_backbone.convs.3."):
        return "unused vision-neck feature level"
    if name.startswith("transformer.decoder.bbox_embed."):
        return "box-only decoder output"
    if name.startswith("segmentation_head.pixel_decoder.conv_layers.2"):
        return "unused pixel-decoder stage"
    if name.startswith("segmentation_head.mask_predictor.") or name.startswith(
        "segmentation_head.instance_seg_head"
    ):
        return "instance-mask branch"
    if name.startswith("dot_prod_scoring."):
        return "detector scoring branch"
    return ""


def classify_module(name: str, module: nn.Module) -> str:
    """Classify a leaf from the ancestry encoded in its live module path.

    Owners are intentionally matched before arbitrary leaf names. This keeps the
    classification stable when SAM3 changes internal layer suffixes.
    """

    del module  # The public signature admits future class-based ownership rules.
    parts = _parts(name)

    if _has_part(parts, "presence_token_head", "presence_head"):
        return "Presence Head"
    if _has_part(parts, "pixel_decoder"):
        return "Pixel Decoder"
    if _has_part(parts, "segmentation_head", "semantic_segmentation_head"):
        return "Semantic Head"
    if _has_part(parts, "dot_prod_scoring", "dot_product_scoring"):
        return "Semantic Head"

    for index, part in enumerate(parts[:-1]):
        child = parts[index + 1]
        if part == "transformer" and child == "encoder":
            return "Fusion Encoder"
        if part == "transformer" and child == "decoder":
            return "Transformer Decoder"

    if _has_part(parts, "fusion_encoder"):
        return "Fusion Encoder"
    if _has_part(parts, "transformer_decoder"):
        return "Transformer Decoder"
    if _has_part(parts, "language_backbone", "text_encoder", "text_backbone"):
        return "Text Encoder"
    if _has_part(parts, "vision_backbone", "visual", "vision_neck"):
        return "Vision Neck"
    return "Other"


def _vision_trunk_prefixes(model: nn.Module) -> tuple[str, ...]:
    prefixes: list[str] = []
    for owner_name, owner in model.named_modules():
        owner_identity = f"{owner_name}.{type(owner).__name__}".casefold()
        for child_name, _child in owner.named_children():
            if child_name.casefold() != "trunk":
                continue
            if "vision" not in owner_identity and "visual" not in owner_identity and "neck" not in owner_identity:
                continue
            prefixes.append(".".join(part for part in (owner_name, child_name) if part))
    return tuple(prefixes)


def _under_prefix(name: str, prefixes: Iterable[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _candidate_row(name: str, module: nn.Module) -> dict[str, Any]:
    major_module = classify_module(name, module)
    if isinstance(module, nn.Linear):
        in_size = module.in_features
        out_size = module.out_features
        kernel_size = stride = padding = dilation = ""
        groups: int | str = ""
        eligible = True
        adapter_kind = "linear"
    elif isinstance(module, nn.Conv2d):
        in_size = module.in_channels
        out_size = module.out_channels
        kernel_size = tuple(module.kernel_size)
        stride = tuple(module.stride)
        padding = tuple(module.padding)
        dilation = tuple(module.dilation)
        groups = module.groups
        eligible = module.groups == 1
        adapter_kind = "conv"
    elif is_attention_module(module):
        in_size = int(module.embed_dim)
        out_size = int(module.embed_dim) * 3
        kernel_size = stride = padding = dilation = ""
        groups = ""
        eligible = True
        adapter_kind = "attention_qkv"
    else:  # pragma: no cover - callers filter module types
        raise TypeError(f"Unsupported candidate module: {type(module).__name__}")

    disconnected_reason = training_path_exclusion_reason(name)
    selected = eligible and major_module in REQUIRED_GROUPS and not disconnected_reason
    if disconnected_reason:
        reason = disconnected_reason
    elif selected:
        reason = ""
    elif isinstance(module, nn.Conv2d) and module.groups != 1:
        reason = f"grouped Conv2d is not LoRA-eligible (groups={module.groups})"
    else:
        reason = "outside required LoRA groups"

    return {
        "major_module": major_module,
        "full_module_name": name,
        "module_type": (
            "Linear" if isinstance(module, nn.Linear)
            else "Conv2d" if isinstance(module, nn.Conv2d)
            else "MultiheadAttention"
        ),
        "input_features_or_channels": in_size,
        "output_features_or_channels": out_size,
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
        "base_param_count": sum(parameter.numel() for parameter in module.parameters(recurse=False)),
        "lora_eligible": eligible,
        "selected_for_lora": selected,
        "reason_if_not_selected": reason,
        "adapter_kind": adapter_kind,
    }


def scan_non_backbone(model: nn.Module) -> list[dict[str, Any]]:
    """Enumerate all live Linear/Conv2d leaves outside the vision trunk."""

    excluded_prefixes = _vision_trunk_prefixes(model)
    return [
        _candidate_row(name, module)
        for name, module in model.named_modules()
        if name
        and (isinstance(module, (nn.Linear, nn.Conv2d)) or is_attention_module(module))
        and not _under_prefix(name, excluded_prefixes)
    ]


def count_vision_backbone_modules(model: nn.Module) -> int:
    """Count excluded Linear/Conv2d leaves in the discovered vision trunk."""

    excluded_prefixes = _vision_trunk_prefixes(model)
    return sum(
        1
        for name, module in model.named_modules()
        if name
        and isinstance(module, (nn.Linear, nn.Conv2d))
        and _under_prefix(name, excluded_prefixes)
    )


def summarize_module_map(
    rows: Iterable[dict[str, Any]],
    *,
    vision_backbone_excluded_count: int,
) -> dict[str, Any]:
    """Build per-group counts and the required-group preflight gate."""

    materialized = list(rows)
    group_names = (*REQUIRED_GROUPS, "Other")
    groups: dict[str, dict[str, int]] = {}
    for group in group_names:
        owned = [row for row in materialized if row["major_module"] == group]
        groups[group] = {
            "total_candidates": len(owned),
            "eligible_candidates": sum(bool(row["lora_eligible"]) for row in owned),
            "selected_for_lora": sum(bool(row["selected_for_lora"]) for row in owned),
        }

    missing = [
        group
        for group in REQUIRED_GROUPS
        if groups[group]["eligible_candidates"] == 0
    ]
    return {
        "groups": groups,
        "missing_required_groups": missing,
        "vision_backbone": {
            "excluded_candidates": vision_backbone_excluded_count,
            "lora_targets": 0,
        },
        "totals": {
            "non_backbone_candidates": len(materialized),
            "eligible_candidates": sum(bool(row["lora_eligible"]) for row in materialized),
            "selected_for_lora": sum(bool(row["selected_for_lora"]) for row in materialized),
        },
    }


def write_module_map_csv(rows: Iterable[dict[str, Any]], destination: str | Path) -> Path:
    """Serialize module-map rows with a stable schema."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return path
