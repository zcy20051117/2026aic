from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .run_state import RunState


FORMAT_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def save_trainable_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    state: RunState,
    *,
    metadata: dict[str, Any] | None = None,
    include_optimizer_state: bool = True,
) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    payload = {
        "format_version": FORMAT_VERSION,
        "trainable_state": trainable_state_dict(model),
        "optimizer": optimizer.state_dict() if include_optimizer_state else None,
        "scheduler": (
            scheduler.state_dict()
            if include_optimizer_state and scheduler is not None
            else None
        ),
        "run_state": state.to_dict(),
        "rng_state": _rng_state(),
        "metadata": metadata or {},
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return sha256_file(destination)


def _optimizer_to_parameter_devices(optimizer: torch.optim.Optimizer) -> None:
    for parameter, values in optimizer.state.items():
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                values[key] = value.to(parameter.device)


def load_trainable_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    *,
    restore_rng: bool = True,
    expected_metadata: dict[str, Any] | None = None,
) -> RunState:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format")
    if expected_metadata is not None:
        saved_metadata = payload.get("metadata", {})
        mismatched = sorted(
            key
            for key in set(saved_metadata) | set(expected_metadata)
            if saved_metadata.get(key) != expected_metadata.get(key)
        )
        if mismatched:
            raise ValueError(f"checkpoint metadata mismatch: keys={mismatched}")
    expected = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    saved = set(payload["trainable_state"])
    if saved != expected:
        missing = sorted(expected - saved)
        unexpected = sorted(saved - expected)
        raise ValueError(f"trainable parameter mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    incompatible = model.load_state_dict(payload["trainable_state"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected checkpoint keys: {incompatible.unexpected_keys[:5]}")
    if optimizer is not None:
        if payload["optimizer"] is None:
            raise ValueError("checkpoint does not contain optimizer state; resume from last.pt")
        optimizer.load_state_dict(payload["optimizer"])
        _optimizer_to_parameter_devices(optimizer)
    if scheduler is not None and payload["scheduler"] is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng:
        _restore_rng_state(payload["rng_state"])
    return RunState.from_dict(payload["run_state"])
