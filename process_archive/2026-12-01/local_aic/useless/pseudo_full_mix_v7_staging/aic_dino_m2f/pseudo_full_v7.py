"""Full-source v7 sampling and globally normalized pseudo-label loss."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from aic_dino_m2f.pseudo_v6 import _select_batch


def select_hard_names(
    train_names: Sequence[str], hard_names: Sequence[str], val_names: Sequence[str]
) -> list[str]:
    """Keep trainadd variants only for clean training scenes, retaining originals."""
    train, hard, val = set(train_names), set(hard_names), set(val_names)
    if len(train) != len(train_names) or len(val) != len(val_names):
        raise ValueError("Duplicate name in train or validation manifest")
    if train & val or hard & val:
        raise ValueError("Training sources overlap validation")
    return [name for name in hard_names if name in train]


def epoch_source_indices(
    pseudo_count: int, aic_count: int, hard_count: int, *, seed: int, epoch: int
) -> list[int]:
    """Use every sample record once, deterministically shuffled per epoch."""
    if min(pseudo_count, aic_count, hard_count) <= 0 or epoch <= 0:
        raise ValueError("All source pools and epoch must be positive")
    rng = np.random.default_rng(int(seed) + int(epoch))
    return rng.permutation(pseudo_count + aic_count + hard_count).tolist()


def smoke_source_indices(pseudo_count: int, aic_count: int, hard_count: int) -> list[int]:
    if min(pseudo_count, aic_count, hard_count) <= 0:
        raise ValueError("Smoke requires all three training sources")
    return [0, pseudo_count, pseudo_count + aic_count]


def pseudo_weight_at_step(
    step: int, *, warmup_steps: int, start: float = 0.5, end: float = 2.0
) -> float:
    if step < 0 or warmup_steps <= 0 or not 0 < start <= end:
        raise ValueError("Invalid pseudo weight warmup")
    return start + (end - start) * min(step / warmup_steps, 1.0)


def combine_source_losses(
    losses: Mapping[str, tuple[Tensor, int]], *, pseudo_weight: float,
    pseudo_count: int, labeled_count: int,
) -> Tensor:
    """Normalize by batch size and full-dataset expected weight, not batch mix."""
    if not losses or pseudo_weight <= 0 or pseudo_count <= 0 or labeled_count <= 0:
        raise ValueError("Invalid source losses or global source counts")
    total_count = 0
    weighted: list[Tensor] = []
    for source, (loss, count) in losses.items():
        if source not in ("pseudo", "aic", "hard") or count <= 0:
            raise ValueError("Unexpected source or non-positive count")
        weighted.append(loss * count * (pseudo_weight if source == "pseudo" else 1.0))
        total_count += count
    expected_weight = (labeled_count + pseudo_count * pseudo_weight) / (labeled_count + pseudo_count)
    return torch.stack(weighted).sum() / (total_count * expected_weight)


def grouped_criterion_losses(
    outputs: dict[str, object], targets: list[dict[str, object]], sources: Sequence[str],
    criterion: object, *, pseudo_weight: float, pseudo_count: int, labeled_count: int,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    if len(targets) != len(sources) or not sources:
        raise ValueError("Targets and sources must have the same nonzero batch length")
    groups: dict[str, list[int]] = {}
    for index, source in enumerate(sources):
        if source not in ("pseudo", "aic", "hard"):
            raise ValueError(f"Unexpected training source: {source}")
        groups.setdefault(source, []).append(index)
    by_metric: dict[str, dict[str, tuple[Tensor, int]]] = {}
    source_total: dict[str, float] = {}
    for source, indices in groups.items():
        selected = _select_batch(outputs, indices)
        losses = criterion(selected, [targets[index] for index in indices])
        source_total[source] = float(losses["loss_total"].detach())
        for metric, value in losses.items():
            by_metric.setdefault(metric, {})[source] = (value, len(indices))
    return (
        {metric: combine_source_losses(values, pseudo_weight=pseudo_weight,
                                       pseudo_count=pseudo_count, labeled_count=labeled_count)
         for metric, values in by_metric.items()},
        source_total,
    )


def should_stop_after_epoch(*, epoch: int, bad_epochs: int, patience: int, min_epochs: int) -> bool:
    if patience <= 0 or min_epochs <= 0:
        raise ValueError("Patience and minimum epochs must be positive")
    return epoch >= min_epochs and bad_epochs >= patience
