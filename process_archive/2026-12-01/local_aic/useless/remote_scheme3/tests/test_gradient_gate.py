from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from scripts.check_loss_and_gradients import (
    REQUIRED_QUERY_MODES,
    find_foreground_index,
    find_pure_background_index,
)


class MaskDataset:
    def __init__(self, root: Path, masks: dict[str, np.ndarray]) -> None:
        self.data_root = root
        self.filenames = tuple(masks)
        (root / "masks").mkdir(parents=True)
        for filename, semantic in masks.items():
            Image.fromarray(semantic.astype(np.uint8)).save(root / "masks" / filename)


def test_gradient_gate_requires_all_hybrid_query_modes() -> None:
    assert set(REQUIRED_QUERY_MODES) == {
        "foreground_positive",
        "background_positive",
        "foreground_absent",
    }


def test_gradient_gate_finds_samples_by_mask_content(tmp_path: Path) -> None:
    dataset = MaskDataset(
        tmp_path,
        {
            "ignored.png": np.zeros((2, 2), dtype=np.uint8),
            "arbitrary-name.png": np.ones((2, 2), dtype=np.uint8),
            "foreground.png": np.array([[1, 2], [2, 0]], dtype=np.uint8),
        },
    )
    assert find_pure_background_index(dataset) == 1
    assert find_foreground_index(dataset) == 2
