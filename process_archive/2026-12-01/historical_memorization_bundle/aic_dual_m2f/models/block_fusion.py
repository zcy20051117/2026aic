from __future__ import annotations

import math
import torch
from torch import Tensor, nn


class AdjacentBlockFusion(nn.Module):
    """Reduce neighbouring frozen ViT outputs to four trainable depth mixtures."""

    def __init__(self, groups: list[list[int]], centers: list[int], depth: int = 24) -> None:
        super().__init__()
        if len(groups) != 4 or len(centers) != 4:
            raise ValueError('Four block groups and four anchor indices are required')
        if any(len(group) != 3 or sorted(set(group)) != group or center not in group
               for group, center in zip(groups, centers, strict=True)):
            raise ValueError('Each group must contain three ordered distinct blocks including its anchor')
        indices = sorted({i for group in groups for i in group})
        if any(i < 0 or i >= depth for i in indices):
            raise ValueError('Block index is outside the ViT depth')
        self.groups = tuple(tuple(group) for group in groups)
        self.indices = tuple(indices)
        self.positions = tuple(tuple(indices.index(i) for i in group) for group in groups)
        # Preserve most of each selected anchor at initialization while letting both neighbours learn.
        probabilities = [[.9 if i == center else .05 for i in group]
                         for group, center in zip(groups, centers, strict=True)]
        self.logits = nn.Parameter(torch.tensor([[math.log(p) for p in row] for row in probabilities]))

    def forward(self, features: tuple[tuple[Tensor, Tensor], ...]) -> tuple[tuple[Tensor, Tensor], ...]:
        if len(features) != len(self.indices):
            raise ValueError('Expected one output for every requested DINO block')
        results = []
        weights = self.logits.softmax(dim=-1)
        for stage, positions in enumerate(self.positions):
            patch = torch.stack([features[i][0] for i in positions], dim=0)
            cls = torch.stack([features[i][1] for i in positions], dim=0)
            weight = weights[stage]
            fused_patch = (patch * weight.to(patch.dtype).view(3, 1, 1, 1)).sum(dim=0)
            fused_cls = (cls * weight.to(cls.dtype).view(3, 1, 1)).sum(dim=0)
            results.append((fused_patch, fused_cls))
        return tuple(results)
