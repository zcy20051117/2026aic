"""Utilities for retaining nested model outputs without autograd history."""

from typing import Any

import torch


def detach_nested(value: Any) -> Any:
    """Recursively detach tensors while preserving the surrounding structure.

    ``torch.nn.Parameter`` is a model weight rather than a frozen feature
    output.  It intentionally follows ``Tensor.detach()`` and becomes a plain
    detached ``Tensor`` instead of retaining its ``Parameter`` subclass.
    """
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, list):
        return [detach_nested(item) for item in value]
    if isinstance(value, tuple):
        items = tuple(detach_nested(item) for item in value)
        if type(value) is tuple:
            return items
        if hasattr(value, "_fields"):
            return type(value)(*items)
        for reconstruction in (
            lambda: type(value)(items),
            lambda: type(value)(*items),
        ):
            try:
                return reconstruction()
            except TypeError:
                continue
        return items
    if isinstance(value, dict):
        return {key: detach_nested(item) for key, item in value.items()}
    return value
