from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aic_sa2va.visualization import deterministic_subset, render_sanity_panel


def test_deterministic_subset_is_order_independent() -> None:
    names = [f"{index:04d}.png" for index in range(100)]
    selected = deterministic_subset(names, 32, seed=42)
    assert len(selected) == len(set(selected)) == 32
    assert selected == deterministic_subset(list(reversed(names)), 32, seed=42)
    assert selected != deterministic_subset(names, 32, seed=43)


def test_subset_rejects_invalid_count_and_duplicates() -> None:
    with pytest.raises(ValueError, match="count"):
        deterministic_subset(["a"], 2)
    with pytest.raises(ValueError, match="unique"):
        deterministic_subset(["a", "a"], 1)


def test_sanity_panel_contains_four_aligned_views() -> None:
    image = Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8))
    semantic = np.array([[0, 1, 2, 2], [1, 1, 2, 3], [6, 6, 1, 0]], dtype=np.uint8)
    panel = render_sanity_panel(
        image,
        semantic,
        semantic == 2,
        semantic != 0,
        title="sample",
    )
    assert panel.size == (8, 38)
