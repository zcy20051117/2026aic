"""Deterministic image/semantic preprocessing for the fixed 1008 model path."""

import torch
import torch.nn.functional as F


def resize_targets_and_valid_mask(
    targets: torch.Tensor, valid: torch.Tensor, size: int = 1008
) -> tuple[torch.Tensor, torch.Tensor]:
    if targets.ndim != 3 or targets.shape[0] != 8:
        raise ValueError("targets must be shaped (8,H,W)")
    if valid.shape != targets.shape[1:]:
        raise ValueError("valid mask shape must match targets")
    resized_targets = F.interpolate(
        targets.unsqueeze(0).float(), size=(size, size), mode="nearest"
    ).squeeze(0).to(torch.uint8)
    resized_valid = F.interpolate(
        valid[None, None].float(), size=(size, size), mode="nearest"
    ).squeeze(0).squeeze(0).bool()
    return resized_targets, resized_valid


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    """Apply the official fixed mean/std to a CHW float image in [0,1]."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("image must be shaped (3,H,W)")
    mean = image.new_tensor([0.5, 0.5, 0.5])[:, None, None]
    std = image.new_tensor([0.5, 0.5, 0.5])[:, None, None]
    return (image - mean) / std
