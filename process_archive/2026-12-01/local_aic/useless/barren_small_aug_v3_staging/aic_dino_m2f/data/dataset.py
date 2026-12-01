from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .constants import map_official_to_internal
from .targets import semantic_to_m2f_target
from .transforms import normalize_rgb_image


def _read_names(path: Path) -> list[str]:
    resolved = Path(path).resolve(strict=True)
    names = [line.strip() for line in resolved.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Split list contains duplicate filenames: {resolved}")
    return names


def validate_split_lists(
    train_list: Path,
    val_list: Path,
    images_dir: Path,
    masks_dir: Path,
    *,
    expected_total: int,
) -> dict[str, int]:
    train_names = _read_names(train_list)
    val_names = _read_names(val_list)
    train_set = set(train_names)
    val_set = set(val_names)
    overlap = sorted(train_set & val_set)
    if overlap:
        raise ValueError(f"Train/validation overlap detected: {overlap[:5]}")
    union = train_set | val_set
    if len(union) != expected_total:
        raise ValueError(f"Split union has {len(union)} files, expected {expected_total}")

    image_root = Path(images_dir).resolve(strict=True)
    mask_root = Path(masks_dir).resolve(strict=True)
    missing_images = [name for name in sorted(union) if not (image_root / name).is_file()]
    missing_masks = [name for name in sorted(union) if not (mask_root / name).is_file()]
    if missing_images or missing_masks:
        raise FileNotFoundError(
            f"Missing image/mask pairs: images={missing_images[:5]}, masks={missing_masks[:5]}"
        )
    return {"train": len(train_names), "val": len(val_names), "total": len(union)}


class AICSegmentationDataset(Dataset):
    """Read immutable AIC image/mask pairs with an optional joint pair transform."""

    def __init__(
        self,
        split_list: Path,
        images_dir: Path,
        masks_dir: Path,
        *,
        expected_size: tuple[int, int] = (1024, 1024),
        pair_transform: Callable[[Image.Image, np.ndarray], tuple[Image.Image, np.ndarray]] | None = None,
    ) -> None:
        self.names = _read_names(split_list)
        self.images_dir = Path(images_dir).resolve(strict=True)
        self.masks_dir = Path(masks_dir).resolve(strict=True)
        self.expected_size = tuple(int(value) for value in expected_size)
        if len(self.expected_size) != 2 or min(self.expected_size) <= 0:
            raise ValueError(f"Invalid expected size: {self.expected_size}")
        self.pair_transform = pair_transform

    def __len__(self) -> int:
        return len(self.names)

    def official_mask(self, index: int) -> np.ndarray:
        filename = self.names[index]
        mask_path = self.masks_dir / filename
        with Image.open(mask_path) as mask_handle:
            if mask_handle.mode != "L":
                mask_handle = mask_handle.convert("L")
            mask_array = np.asarray(mask_handle, dtype=np.uint8).copy()
        if mask_array.shape != self.expected_size:
            raise ValueError(
                f"Mask {filename} is {mask_array.shape}, expected {self.expected_size}"
            )
        return mask_array

    def __getitem__(self, index: int) -> dict[str, object]:
        filename = self.names[index]
        image_path = self.images_dir / filename
        mask_path = self.masks_dir / filename
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing pair for {filename}")

        with Image.open(image_path) as image_handle:
            image = image_handle.convert("RGB")
            image_size = (image.height, image.width)
            if image_size != self.expected_size:
                raise ValueError(
                    f"Image {filename} is {image_size}, expected {self.expected_size}"
                )
        mask_array = self.official_mask(index)
        if self.pair_transform is not None:
            image, mask_array = self.pair_transform(image, mask_array)
            if image.size != (self.expected_size[1], self.expected_size[0]):
                raise ValueError("Pair transform must preserve configured image size")
            if mask_array.shape != self.expected_size:
                raise ValueError("Pair transform must preserve configured mask size")
        image_tensor = normalize_rgb_image(image)
        semantic_array = map_official_to_internal(mask_array)
        semantic = torch.from_numpy(semantic_array.copy())
        target = semantic_to_m2f_target(semantic_array)
        return {
            "filename": filename,
            "image": image_tensor,
            "semantic": semantic,
            "valid_mask": target["valid_mask"],
            "target": target,
        }
