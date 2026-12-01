from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


CLASS_WEIGHTS = (0.535, 0.662, 0.948, 1.129, 2.090, 0.528, 1.062, 3.000)
LOSS_COEFFICIENTS = {"ce": 0.40, "bce": 0.10, "dice": 0.25, "lovasz": 0.15, "boundary": 0.05}


def _lovasz_grad(sorted_target: Tensor) -> Tensor:
    count = sorted_target.sum()
    intersection = count - sorted_target.cumsum(0)
    union = count + (1.0 - sorted_target).cumsum(0)
    grad = 1.0 - intersection / union.clamp_min(1.0)
    if grad.numel() > 1:
        grad[1:] -= grad[:-1].clone()
    return grad


def _lovasz(probs: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    flat_probs = probs.permute(1, 2, 0)[valid]
    flat_targets = targets[valid]
    if flat_targets.numel() == 0:
        return probs.sum() * 0
    terms = []
    for class_id in range(probs.shape[0]):
        foreground = (flat_targets == class_id).float()
        if foreground.sum() == 0:
            continue
        errors = (foreground - flat_probs[:, class_id]).abs()
        order = errors.argsort(descending=True)
        terms.append(torch.dot(errors[order], _lovasz_grad(foreground[order])))
    return torch.stack(terms).mean() if terms else probs.sum() * 0


def _boundary_dice(probs: Tensor, onehot: Tensor, valid: Tensor) -> Tensor:
    valid_boundary = -F.max_pool2d(-valid[None, None].float(), 3, 1, 1)

    def edges(values: Tensor) -> Tensor:
        values = values[None]
        dilation = F.max_pool2d(values, 3, 1, 1)
        erosion = -F.max_pool2d(-values, 3, 1, 1)
        return ((dilation - erosion) * valid_boundary)[0]

    pred, truth = edges(probs[1:]), edges(onehot[1:])
    present = onehot[1:].sum((1, 2)) > 0
    if not bool(present.any()):
        return probs.sum() * 0
    intersect = (pred * truth).sum((1, 2))
    denom = pred.sum((1, 2)) + truth.sum((1, 2))
    return (1 - (2 * intersect + 1) / (denom + 1))[present].mean()


class SemanticCriterion(nn.Module):
    """Five losses per image; fixed global source normalizer preserves a 0.5 hard weight."""

    def __init__(self, original_count: int = 5464, hard_count: int = 1024, hard_weight: float = 0.5):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(CLASS_WEIGHTS, dtype=torch.float32))
        self.hard_weight = float(hard_weight)
        self.expected_weight = (original_count + hard_count * self.hard_weight) / (original_count + hard_count)

    def forward(self, logits: Tensor, target: Tensor, sources: list[str] | tuple[str, ...] | None = None, *, training: bool = True):
        logits = logits.float()
        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(target[:, None].float(), size=logits.shape[-2:], mode="nearest")[:, 0].long()
        if sources is None:
            sources = ["original"] * logits.shape[0]
        if len(sources) != logits.shape[0]:
            raise ValueError("Source count differs from batch size")
        components: dict[str, list[Tensor]] = {name: [] for name in LOSS_COEFFICIENTS}
        per_image: list[Tensor] = []
        for single_logits, single_target in zip(logits, target, strict=True):
            valid = single_target != 255
            safe = single_target.masked_fill(~valid, 0)
            if not bool(valid.any()):
                zero = single_logits.sum() * 0
                for key in components:
                    components[key].append(zero)
                per_image.append(zero)
                continue
            probs = single_logits.softmax(dim=0)
            onehot = F.one_hot(safe, num_classes=8).permute(2, 0, 1).float() * valid[None]
            ce = F.cross_entropy(single_logits[None], single_target[None], weight=self.class_weights, ignore_index=255)
            bce_map = F.binary_cross_entropy_with_logits(single_logits[1:], onehot[1:], reduction="none")
            bce = (bce_map * valid[None]).sum() / (valid.sum() * 7).clamp_min(1)
            fg_probs = probs[1:] * valid[None]
            intersection = (fg_probs * onehot[1:]).sum((1, 2))
            denominator = fg_probs.sum((1, 2)) + onehot[1:].sum((1, 2))
            present = onehot[1:].sum((1, 2)) > 0
            dice = (1 - (2 * intersection + 1) / (denominator + 1))[present].mean() if bool(present.any()) else probs.sum() * 0
            values = {"ce": ce, "bce": bce, "dice": dice, "lovasz": _lovasz(probs, single_target, valid), "boundary": _boundary_dice(probs, onehot, valid)}
            for key in components:
                components[key].append(values[key])
            per_image.append(sum(LOSS_COEFFICIENTS[key] * values[key] for key in LOSS_COEFFICIENTS))
        stacked = torch.stack(per_image)
        weights = logits.new_tensor([self.hard_weight if source == "trainadd" else 1.0 for source in sources])
        if any(source not in ("original", "trainadd") for source in sources):
            raise ValueError(f"Unexpected source: {sources}")
        normalizer = self.expected_weight if training else 1.0
        loss = (stacked * weights).sum() / (len(sources) * normalizer) if training else stacked.mean()
        details = {key: torch.stack(values).mean().detach().item() for key, values in components.items()}
        details["trainloss" if training else "valloss"] = loss.detach().item()
        for source in ("original", "trainadd"):
            selection = torch.tensor([item == source for item in sources], device=stacked.device)
            details[f"{source}_count"] = int(selection.sum().item())
            details[f"{source}_loss"] = stacked[selection].mean().detach().item() if bool(selection.any()) else 0.0
        return loss, details
