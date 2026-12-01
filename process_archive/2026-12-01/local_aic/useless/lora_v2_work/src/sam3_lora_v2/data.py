"""Direct AIC raster labels as eight semantic targets; GT zero is Ignore."""
import torch
from .constants import OFFICIAL_IDS


def build_eight_targets(gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if gt.ndim != 2 or gt.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("GT must be a two-dimensional integer AIC raster")
    values = set(torch.unique(gt).tolist())
    if not values <= {0, *OFFICIAL_IDS}:
        raise ValueError(f"AIC label IDs must be 0..8, got {sorted(values)}")
    return torch.stack([gt.eq(i) for i in OFFICIAL_IDS]).to(torch.uint8), gt.ne(0)
