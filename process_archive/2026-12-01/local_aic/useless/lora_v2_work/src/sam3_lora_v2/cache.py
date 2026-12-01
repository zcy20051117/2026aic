"""Frozen vision-trunk feature cache helpers."""

from __future__ import annotations

import types
from typing import Any

import torch
from torch import nn


def cast_feature_tree(value: Any, dtype: torch.dtype = torch.bfloat16) -> Any:
    if isinstance(value, torch.Tensor):
        target_dtype = dtype if value.is_floating_point() else value.dtype
        return value.detach().to(device="cpu", dtype=target_dtype).contiguous()
    if isinstance(value, list):
        return [cast_feature_tree(child, dtype) for child in value]
    if isinstance(value, tuple):
        return tuple(cast_feature_tree(child, dtype) for child in value)
    if isinstance(value, dict):
        return {key: cast_feature_tree(child, dtype) for key, child in value.items()}
    return value


def combine_feature_records(records: list[Any], device: torch.device) -> Any:
    if not records:
        raise ValueError("feature record batch is empty")
    first = records[0]
    if isinstance(first, torch.Tensor):
        if not all(isinstance(record, torch.Tensor) and record.shape[1:] == first.shape[1:] for record in records):
            raise RuntimeError("cached tensor schemas do not match")
        return torch.cat(records, dim=0).to(device=device, non_blocking=True)
    if isinstance(first, list):
        if not all(isinstance(record, list) and len(record) == len(first) for record in records):
            raise RuntimeError("cached list schemas do not match")
        return [combine_feature_records([record[index] for record in records], device) for index in range(len(first))]
    if isinstance(first, tuple):
        if not all(isinstance(record, tuple) and len(record) == len(first) for record in records):
            raise RuntimeError("cached tuple schemas do not match")
        return tuple(combine_feature_records([record[index] for record in records], device) for index in range(len(first)))
    if isinstance(first, dict):
        if not all(isinstance(record, dict) and tuple(record) == tuple(first) for record in records):
            raise RuntimeError("cached dict schemas do not match")
        return {key: combine_feature_records([record[key] for record in records], device) for key in first}
    if not all(record == first for record in records):
        raise RuntimeError("cached non-tensor values do not match")
    return first


class CachedTrunkController:
    """Temporarily replace a frozen trunk forward with an explicit cached output."""

    def __init__(self, trunk: nn.Module) -> None:
        self.trunk = trunk
        self.live_forward = trunk.forward
        self.output = None

        def cached_forward(_module, *_args, **_kwargs):
            if self.output is None:
                raise RuntimeError("cached trunk output has not been set")
            return self.output

        trunk.forward = types.MethodType(cached_forward, trunk)

    def set_output(self, output: Any) -> None:
        self.output = output

    def restore(self) -> None:
        self.trunk.forward = self.live_forward
