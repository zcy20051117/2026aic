from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Sampler


def names_sha(names):
    return hashlib.sha256(('\n'.join(sorted(names)) + '\n').encode()).hexdigest()


def internal_split(presence: dict[str, tuple], seed=42):
    """Largest-remainder allocation across the eight Barren/Ag/Vehicle presence strata."""
    groups = defaultdict(list)
    for name, flags in sorted(presence.items()):
        groups[tuple(flags)].append(name)
    total = math.ceil(len(presence) * .2)
    allocations = {key: int(len(names) * .2) for key, names in groups.items()}
    order = sorted(groups, key=lambda key: (-(len(groups[key]) * .2 - allocations[key]), key))
    for key in order[:total - sum(allocations.values())]:
        allocations[key] += 1
    rng = np.random.default_rng(seed)
    held = []
    for key in sorted(groups):
        names = groups[key]
        held.extend(names[i] for i in rng.permutation(len(names))[:allocations[key]])
    held = sorted(held)
    return sorted(set(presence) - set(held)), held


def difficulty(cm):
    cm = np.asarray(cm)
    support = cm.sum(1)
    union = support + cm.sum(0) - np.diag(cm)
    present = support > 0
    if not present.any():
        raise ValueError('Candidate has no valid ground-truth pixels')
    iou = np.divide(np.diag(cm), union, out=np.zeros(8, dtype=float), where=union > 0)
    return float((1 - iou[present]).mean()), iou.tolist()


def select_hard_pool(rows):
    if not rows or len({r['filename'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate mining rows')
    if any(not math.isfinite(r['difficulty']) or not 0 <= r['difficulty'] <= 1 for r in rows):
        raise ValueError('Invalid difficulty')
    return sorted(rows, key=lambda r: (-r['difficulty'], r['filename']))[:math.ceil(len(rows) * .2)]


class CoverageHardSampler(Sampler):
    def __init__(self, size, barren_pool, hard_pool, generator, quota=280):
        self.dataset_size = size
        self.barren = sorted(set(barren_pool))
        self.hard = sorted(set(hard_pool))
        self.generator = generator
        self.quota = quota
        self.extra_count = quota * 2
        if not self.hard or any(i < 0 or i >= size for i in self.barren + self.hard):
            raise ValueError('Invalid hard pool indices')
        if len(self.barren) < self.extra_count:
            raise ValueError('Barren pool must support unique fallback visits')

    def __len__(self):
        return self.dataset_size + self.extra_count

    def shuffled(self, values):
        return [values[i] for i in torch.randperm(len(values), generator=self.generator).tolist()]

    def __iter__(self):
        # Preserve as many hard slots as possible while giving 280 slots to Barren first.
        hard_set = set(self.hard)
        first = self.shuffled([i for i in self.barren if i not in hard_set])
        first += self.shuffled([i for i in self.barren if i in hard_set])
        first = first[:self.quota]
        selected = set(first)
        hard = self.shuffled([i for i in self.hard if i not in selected])[:self.quota]
        selected.update(hard)
        fill = self.shuffled([i for i in self.barren if i not in selected])[:self.quota - len(hard)]
        visits = [(i, 'base') for i in range(self.dataset_size)]
        visits += [(i, 'barren') for i in first] + [(i, 'hard') for i in hard] + [(i, 'fill') for i in fill]
        if len(visits) != len(self):
            raise RuntimeError('Incorrect extra quota')
        extras = [index for index, kind in visits if kind != 'base']
        if len(set(extras)) != self.extra_count:
            raise RuntimeError('Hard-mining extra visits are not unique')
        return iter(self.shuffled(visits))
