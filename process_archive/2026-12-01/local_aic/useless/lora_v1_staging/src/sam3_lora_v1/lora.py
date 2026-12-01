"""Transparent, minimal LoRA injection for discovered SAM3 ViT attention linears."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **factory))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **factory))
        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        delta = (self.dropout(inputs) @ self.lora_a.t()) @ self.lora_b.t()
        return base_output + delta * self.scaling


@dataclass(frozen=True)
class LoRATarget:
    block_index: int
    module_name: str
    in_features: int
    out_features: int


def get_vision_blocks(model: nn.Module) -> nn.ModuleList:
    blocks = model.backbone.vision_backbone.trunk.blocks
    if not isinstance(blocks, nn.ModuleList):
        raise TypeError(f"expected ModuleList vision blocks, got {type(blocks).__name__}")
    return blocks


def discover_attention_targets(model: nn.Module, target_last_blocks: int = 6) -> list[LoRATarget]:
    blocks = get_vision_blocks(model)
    if len(blocks) < target_last_blocks:
        raise ValueError(f"model has {len(blocks)} blocks; cannot target last {target_last_blocks}")
    targets: list[LoRATarget] = []
    for index in range(len(blocks) - target_last_blocks, len(blocks)):
        block = blocks[index]
        for parent_name, parent in block.named_modules():
            qkv = getattr(parent, "qkv", None)
            proj = getattr(parent, "proj", None)
            if not isinstance(qkv, nn.Linear) or not isinstance(proj, nn.Linear):
                continue
            prefix = f"{parent_name}." if parent_name else ""
            targets.extend((
                LoRATarget(index, prefix + "qkv", qkv.in_features, qkv.out_features),
                LoRATarget(index, prefix + "proj", proj.in_features, proj.out_features),
            ))
    if not targets:
        raise RuntimeError("no attention qkv/proj targets discovered in final vision blocks")
    return targets


def _replace_child(root: nn.Module, dotted_name: str, replacement: nn.Module) -> None:
    parent = root
    parts = dotted_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def inject_lora(model: nn.Module, rank: int = 8, alpha: float = 16, dropout: float = 0.0, target_last_blocks: int = 6) -> list[LoRATarget]:
    blocks = get_vision_blocks(model)
    targets = discover_attention_targets(model, target_last_blocks)
    for target in targets:
        block = blocks[target.block_index]
        parent = block
        for part in target.module_name.split(".")[:-1]:
            parent = getattr(parent, part)
        leaf = target.module_name.split(".")[-1]
        base = getattr(parent, leaf)
        if not isinstance(base, nn.Linear):
            raise TypeError(f"target changed before injection: block {target.block_index} {target.module_name}")
        setattr(parent, leaf, LoRALinear(base, rank, alpha, dropout))
    return targets
