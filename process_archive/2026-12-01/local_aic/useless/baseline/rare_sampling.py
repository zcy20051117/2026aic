"""Deterministic image-level sampling for the raw AIC barren label (ID 5)."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Sampler


def classify_barren_indices(mask_dir: Path, train_names):
    """Read only the fixed training split; never inspect or sample validation names."""
    barren, other = [], []
    for index, name in enumerate(train_names):
        path = Path(mask_dir) / name
        mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError(f"unreadable or non-single-channel training mask: {name}")
        (barren if np.any(mask == 5) else other).append(index)
    if not barren or not other:
        raise ValueError("both barren and non-barren training pools must be nonempty")
    return tuple(barren), tuple(other)


class BarrenQuotaSampler(Sampler[int]):
    """Exactly round(total*fraction) barren draws, replacement within each pool."""

    def __init__(self, barren_indices, other_indices, total, barren_fraction=0.3, seed=42):
        self.barren_indices = tuple(barren_indices)
        self.other_indices = tuple(other_indices)
        self.total = int(total)
        self.barren_fraction = float(barren_fraction)
        self.seed = int(seed)
        self.epoch = 0
        combined = self.barren_indices + self.other_indices
        if (not 0 < self.barren_fraction < 1 or self.total < 2
                or not self.barren_indices or not self.other_indices
                or len(combined) != self.total
                or set(combined) != set(range(self.total))):
            raise ValueError("sampling pools must partition exactly all training indices")

    @property
    def barren_draws(self):
        return round(self.total * self.barren_fraction)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.total

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        barren = torch.as_tensor(self.barren_indices, dtype=torch.int64)
        other = torch.as_tensor(self.other_indices, dtype=torch.int64)
        samples = torch.cat((
            barren[torch.randint(len(barren), (self.barren_draws,), generator=generator)],
            other[torch.randint(len(other), (self.total - self.barren_draws,),
                                generator=generator)],
        ))
        samples = samples[torch.randperm(self.total, generator=generator)]
        return iter(samples.tolist())
