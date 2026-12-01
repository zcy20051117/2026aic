from __future__ import annotations

import torch

from projects.sa2va.datasets.data_utils import sa2va_collect_fn


def test_official_collate_preserves_valid_masks_aligned_with_masks() -> None:
    instance = {
        "input_ids": [1, 2],
        "labels": [1, 2],
        "masks": torch.tensor([[[0, 1], [1, 0]]], dtype=torch.uint8),
        "valid_masks": torch.tensor([[[0, 1], [1, 1]]], dtype=torch.bool),
    }

    batch = sa2va_collect_fn([instance])["data"]

    assert len(batch["masks"]) == len(batch["valid_masks"]) == 1
    assert batch["masks"][0].shape == batch["valid_masks"][0].shape
    assert batch["valid_masks"][0].dtype == torch.bool
