from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


CLASS_NAMES = (
    "background",
    "building",
    "road",
    "water",
    "barren land",
    "vegetation",
    "agricultural land",
    "vehicle",
)


def read_val_names(path: Path, expected_count: int) -> list[str]:
    names = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not names:
        raise ValueError("Validation list is empty")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate filenames in validation list")
    if len(names) != expected_count:
        raise ValueError(f"Expected {expected_count} validation names, got {len(names)}")
    return names


def official_to_internal(mask: np.ndarray) -> np.ndarray:
    source = np.asarray(mask)
    if source.ndim != 2:
        raise ValueError(f"Official mask must be 2D, got {source.shape}")
    if source.size and (int(source.min()) < 0 or int(source.max()) > 8):
        raise ValueError("Official mask IDs outside 0..8")
    target = np.full(source.shape, 255, dtype=np.uint8)
    valid = (source >= 1) & (source <= 8)
    target[valid] = source[valid].astype(np.uint8) - 1
    return target


def internal_to_official(mask: np.ndarray) -> np.ndarray:
    source = np.asarray(mask)
    if source.ndim != 2:
        raise ValueError(f"Internal mask must be 2D, got {source.shape}")
    if source.size and (int(source.min()) < 0 or int(source.max()) > 7):
        raise ValueError("Internal prediction IDs outside 0..7")
    return (source.astype(np.uint8) + 1).astype(np.uint8)


class AICFold0Dataset:
    def __init__(
        self,
        val_list: Path,
        image_root: Path,
        mask_root: Path,
        expected_count: int = 1399,
        limit: int | None = None,
    ) -> None:
        self.image_root = Path(image_root).resolve()
        self.mask_root = Path(mask_root).resolve()
        names = read_val_names(Path(val_list), expected_count)
        if limit is not None:
            if limit < 1:
                raise ValueError("Limit must be positive")
            names = names[:limit]
        self.names = names
        missing = [
            name
            for name in names
            if not (self.image_root / name).is_file() or not (self.mask_root / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} image/mask pairs; first={missing[0]}")

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> tuple[Image.Image, np.ndarray, str]:
        name = self.names[index]
        with Image.open(self.image_root / name) as source:
            image = source.convert("RGB")
        with Image.open(self.mask_root / name) as source:
            mask = np.asarray(source, dtype=np.uint8)
        if mask.ndim != 2:
            raise ValueError(f"Expected single-channel mask for {name}, got {mask.shape}")
        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"Image/mask shape mismatch for {name}")
        if mask.size and int(mask.max()) > 8:
            raise ValueError(f"Official mask IDs outside 0..8 for {name}")
        return image, mask, name

