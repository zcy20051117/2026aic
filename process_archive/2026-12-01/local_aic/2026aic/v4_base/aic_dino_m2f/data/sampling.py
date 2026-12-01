from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from tqdm.auto import tqdm

from .augmentation import OFFICIAL_BARREN_ID


SMALL_BARREN_RATIO_MAX = 0.01479625702
MEDIUM_BARREN_RATIO_MAX = 0.04709005356
LARGE_BARREN_RATIO_MAX = 0.1418712139


def barren_sampling_weights(ratios: Sequence[float]) -> torch.Tensor:
    """Return V3 inverse-frequency sample weights from full-image Barren ratios."""
    weights: list[float] = []
    for raw_ratio in ratios:
        ratio = float(raw_ratio)
        if ratio < 0.0 or ratio > 1.0:
            raise ValueError(f"Barren ratio must lie in [0, 1], got {ratio}")
        if ratio == 0.0 or ratio > LARGE_BARREN_RATIO_MAX:
            weights.append(1.0)
        elif ratio <= SMALL_BARREN_RATIO_MAX:
            weights.append(2.0)
        elif ratio <= MEDIUM_BARREN_RATIO_MAX:
            weights.append(1.75)
        else:
            weights.append(1.25)
    return torch.tensor(weights, dtype=torch.double)


def build_barren_weighted_sampler(
    ratios: Sequence[float], *, seed: int = 42, num_samples: int | None = None
) -> WeightedRandomSampler:
    weights = barren_sampling_weights(ratios)
    if weights.numel() == 0:
        raise ValueError("Weighted sampling requires at least one training sample")
    expected_samples = len(weights) if num_samples is None else int(num_samples)
    if expected_samples <= 0:
        raise ValueError("num_samples must be positive")
    generator = torch.Generator().manual_seed(int(seed))
    return WeightedRandomSampler(
        weights, num_samples=expected_samples, replacement=True, generator=generator
    )


def compute_barren_ratios(
    dataset: object,
    *,
    indices: Sequence[int] | None = None,
    show_progress: bool = True,
) -> list[float]:
    """Read immutable training masks once and calculate Barren-pixel ratios per image."""
    if not hasattr(dataset, "official_mask") or not hasattr(dataset, "__len__"):
        raise TypeError("dataset must expose official_mask(index) and __len__()")
    selected_indices = range(len(dataset)) if indices is None else [int(index) for index in indices]  # type: ignore[arg-type]
    iterator = tqdm(
        selected_indices,
        desc="precompute Barren ratios",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    ratios: list[float] = []
    for index in iterator:
        mask = dataset.official_mask(index)  # type: ignore[attr-defined]
        ratios.append(float(np.count_nonzero(mask == OFFICIAL_BARREN_ID)) / float(mask.size))
    return ratios
