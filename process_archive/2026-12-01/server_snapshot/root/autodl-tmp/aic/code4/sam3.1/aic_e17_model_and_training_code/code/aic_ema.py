"""Exponential moving averages for trainable AIC model parameters."""

from __future__ import annotations

from contextlib import contextmanager

import torch


class TrainableParameterEMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not self.shadow:
            raise RuntimeError("EMA requires at least one trainable parameter")

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        parameters = dict(model.named_parameters())
        missing = set(self.shadow) - set(parameters)
        if missing:
            raise RuntimeError(
                f"EMA parameters do not match the model: missing={sorted(missing)[:3]}"
            )
        for name, average in self.shadow.items():
            parameter = parameters[name]
            average.lerp_(parameter.detach(), 1.0 - self.decay)
        self.num_updates += 1

    @contextmanager
    def apply(self, model: torch.nn.Module):
        parameters = dict(model.named_parameters())
        missing = set(self.shadow) - set(parameters)
        if missing:
            raise RuntimeError(
                f"EMA parameters do not match the model: missing={sorted(missing)[:3]}"
            )
        backups = {}
        with torch.no_grad():
            for name, average in self.shadow.items():
                parameter = parameters[name]
                backups[name] = parameter.detach().clone()
                parameter.copy_(average)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, value in backups.items():
                    parameters[name].copy_(value)

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {
                name: value.detach().cpu()
                for name, value in self.shadow.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        if float(state["decay"]) != self.decay:
            raise ValueError(
                f"EMA decay mismatch: {state['decay']} != {self.decay}"
            )
        incoming = state["shadow"]
        if set(incoming) != set(self.shadow):
            raise ValueError("EMA state parameters do not match the model")
        for name, average in self.shadow.items():
            average.copy_(
                incoming[name].to(
                    device=average.device,
                    dtype=average.dtype,
                )
            )
        self.num_updates = int(state["num_updates"])
