from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_shapes(logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> None:
    if logits.shape != target.shape or logits.shape != valid_mask.shape:
        raise ValueError(
            f"logits, target, and valid_mask must have identical shape; got "
            f"{tuple(logits.shape)}, {tuple(target.shape)}, {tuple(valid_mask.shape)}"
        )
    if logits.ndim < 2:
        raise ValueError("masked segmentation losses require a batch dimension")


def masked_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean BCE over valid pixels, with exactly zero invalid-pixel gradient."""
    _validate_shapes(logits, target, valid_mask)
    valid = valid_mask.to(dtype=logits.dtype)
    element_loss = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none")
    return (element_loss * valid).sum() / valid.sum().clamp_min(1.0)


def masked_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    eps: float = 1.0,
    naive_dice: bool = True,
) -> torch.Tensor:
    """Official-style sigmoid Dice with invalid pixels removed from all terms."""
    _validate_shapes(logits, target, valid_mask)
    valid = valid_mask.to(dtype=logits.dtype)
    prediction = (logits.sigmoid() * valid).flatten(1)
    target_valid = (target.to(logits.dtype) * valid).flatten(1)
    intersection = (prediction * target_valid).sum(1)
    if naive_dice:
        denominator = prediction.sum(1) + target_valid.sum(1)
        score = (2 * intersection + eps) / (denominator + eps)
    else:
        denominator = (prediction * prediction).sum(1) + (target_valid * target_valid).sum(1)
        score = (2 * intersection) / (denominator + eps)
    return (1 - score).mean()
