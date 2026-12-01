"""Fixed deterministic AIC preprocessing."""
import torch
import torch.nn.functional as F


def resize_targets_and_valid_mask(targets: torch.Tensor, valid: torch.Tensor, size: int = 1008):
    target = F.interpolate(targets[None].float(), size=(size, size), mode="nearest")[0].to(torch.uint8)
    mask = F.interpolate(valid[None, None].float(), size=(size, size), mode="nearest")[0, 0].bool()
    return target, mask


def normalize_image(image: torch.Tensor) -> torch.Tensor:
    return (image - image.new_tensor([0.5, 0.5, 0.5])[:, None, None]) / 0.5
