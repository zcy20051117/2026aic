from __future__ import annotations

from typing import Literal

import torch


OutputKind = Literal["logits", "probabilities"]


def deterministic_generation_kwargs(*, max_new_tokens: int) -> dict[str, int | bool]:
    """Return the fixed greedy-generation contract used by every validation run."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    return {
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "max_new_tokens": max_new_tokens,
    }


def to_probability(values: torch.Tensor, *, output_kind: OutputKind) -> torch.Tensor:
    """Convert documented model output to foreground probability exactly once."""
    if output_kind == "logits":
        probabilities = values.sigmoid()
    elif output_kind == "probabilities":
        probabilities = values
    else:
        raise ValueError(f"unsupported output_kind: {output_kind!r}")

    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("mask probabilities must be finite")
    if bool(((probabilities < 0) | (probabilities > 1)).any()):
        raise ValueError("mask probabilities must lie in [0, 1]")
    return probabilities


def fuse_probabilities(
    foreground_probabilities: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Fuse seven independent prompt maps into official semantic IDs 1..8."""
    if foreground_probabilities.ndim != 3 or foreground_probabilities.shape[0] != 7:
        raise ValueError("foreground_probabilities must have shape (7, H, W)")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    if not bool(torch.isfinite(foreground_probabilities).all()):
        raise ValueError("foreground probabilities must be finite")
    if bool(((foreground_probabilities < 0) | (foreground_probabilities > 1)).any()):
        raise ValueError("foreground probabilities must lie in [0, 1]")

    maximum, prompt_index = foreground_probabilities.max(dim=0)
    semantic = (prompt_index + 2).to(torch.uint8)
    background = torch.ones_like(semantic)
    return torch.where(maximum >= threshold, semantic, background)
