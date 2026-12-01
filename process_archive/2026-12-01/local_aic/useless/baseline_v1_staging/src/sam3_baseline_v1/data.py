"""Direct AIC raster-label semantic targets; no boxes or instances."""

import torch

from .constants import OFFICIAL_IDS


def build_eight_targets(gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(8,H,W)` binary class targets and `(H,W)` Ignore-validity mask."""
    if gt.ndim != 2:
        raise ValueError(f"expected HxW AIC label, got {tuple(gt.shape)}")
    if gt.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise TypeError(f"expected integer AIC label, got {gt.dtype}")
    allowed = set(torch.unique(gt).tolist())
    if not allowed <= {0, *OFFICIAL_IDS}:
        raise ValueError(f"AIC label IDs must be 0..8, got {sorted(allowed)}")
    valid = gt.ne(0)
    targets = torch.stack([gt.eq(class_id) for class_id in OFFICIAL_IDS]).to(torch.uint8)
    return targets, valid


def reconstruct_labels(targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Rebuild official IDs on valid pixels and 0 on Ignore pixels for adapter checks."""
    if targets.ndim != 3 or targets.shape[0] != 8:
        raise ValueError("targets must be shaped (8,H,W)")
    if valid.shape != targets.shape[1:]:
        raise ValueError("valid mask shape must match targets")
    counts = targets.to(torch.int64).sum(dim=0)
    if not torch.all(counts[valid] == 1):
        raise ValueError("each valid pixel must belong to exactly one AIC class")
    restored = targets.argmax(dim=0).to(torch.uint8).add(1)
    return torch.where(valid, restored, torch.zeros_like(restored))
