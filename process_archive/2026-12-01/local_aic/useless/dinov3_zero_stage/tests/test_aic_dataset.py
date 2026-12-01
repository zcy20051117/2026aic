from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ..aic_dataset import (
    AICFold0Dataset,
    CLASS_NAMES,
    internal_to_official,
    official_to_internal,
    read_val_names,
)


def test_class_names_are_fixed_in_aic_order() -> None:
    assert CLASS_NAMES == (
        "background",
        "building",
        "road",
        "water",
        "barren land",
        "vegetation",
        "agricultural land",
        "vehicle",
    )


def test_official_to_internal_excludes_ignore() -> None:
    mask = np.array([[0, 1, 8]], dtype=np.uint8)
    np.testing.assert_array_equal(official_to_internal(mask), [[255, 0, 7]])


def test_internal_to_official_maps_all_eight_classes() -> None:
    mask = np.arange(8, dtype=np.uint8).reshape(2, 4)
    np.testing.assert_array_equal(internal_to_official(mask), mask + 1)


def test_official_to_internal_rejects_unknown_ids() -> None:
    with pytest.raises(ValueError, match="outside 0..8"):
        official_to_internal(np.array([[9]], dtype=np.uint8))


def test_read_val_names_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "val.txt"
    path.write_text("a.png\na.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        read_val_names(path, expected_count=2)


def test_dataset_reads_rgb_and_official_mask(tmp_path: Path) -> None:
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(images / "a.png")
    Image.fromarray(np.ones((3, 4), dtype=np.uint8)).save(masks / "a.png")
    val = tmp_path / "val.txt"
    val.write_text("a.png\n", encoding="utf-8")
    dataset = AICFold0Dataset(val, images, masks, expected_count=1)
    image, mask, name = dataset[0]
    assert image.mode == "RGB"
    assert image.size == (4, 3)
    assert mask.shape == (3, 4)
    assert name == "a.png"
