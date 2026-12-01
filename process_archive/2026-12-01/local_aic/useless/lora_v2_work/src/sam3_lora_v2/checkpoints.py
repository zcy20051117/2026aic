"""Adapter-only checkpoint serialization with strict identity checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

from .injection import iter_adapter_parameters


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    adapter_ids = {id(parameter) for parameter in iter_adapter_parameters(model)}
    state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if id(parameter) in adapter_ids
    }
    if len(state) != len(adapter_ids):
        raise RuntimeError("adapter parameter names are not unique or complete")
    return state


def save_adapter(
    path: str | Path,
    model: nn.Module,
    targets: Iterable[dict[str, Any]],
    *,
    hashes: dict[str, str],
    epoch: int,
    metric: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "sam3_lora_v2_adapter_v1",
        "adapter_state": adapter_state_dict(model),
        "targets": list(targets),
        "hashes": dict(hashes),
        "epoch": int(epoch),
        "metric": float(metric),
        "extra": dict(extra or {}),
    }
    torch.save(payload, destination)
    return destination


def load_adapter(
    path: str | Path,
    model: nn.Module,
    *,
    expected_hashes: dict[str, str],
) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "sam3_lora_v2_adapter_v1":
        raise RuntimeError("unsupported adapter checkpoint format")
    if payload.get("hashes") != expected_hashes:
        raise RuntimeError("adapter checkpoint hash mismatch")
    current = adapter_state_dict(model)
    saved = payload.get("adapter_state", {})
    if set(current) != set(saved):
        missing = sorted(set(current) - set(saved))
        unexpected = sorted(set(saved) - set(current))
        raise RuntimeError(f"adapter key mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    named_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor in saved.items():
            parameter = named_parameters[name]
            if parameter.shape != tensor.shape:
                raise RuntimeError(f"adapter shape mismatch for {name}")
            parameter.copy_(tensor.to(device=parameter.device, dtype=parameter.dtype))
    return payload
