from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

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


def select_clean_hard_names(train_list: Path, val_list: Path, hard_list: Path) -> list[str]:
    """Keep hard variants only when their originals survived cleaning."""
    train_names = set(_read_names(train_list))
    val_names = set(_read_names(val_list))
    if train_names & val_names:
        raise ValueError("Train/validation overlap detected")
    hard_names = _read_names(hard_list)
    if val_names.intersection(hard_names):
        raise ValueError("Hard image list overlaps validation")
    return [name for name in hard_names if name in train_names]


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
        selected_names: Sequence[str] | None = None,
        source: str = "original",
        image_transform: Callable[[Image.Image, str], Image.Image] | None = None,
    ) -> None:
        listed_names = _read_names(split_list)
        if selected_names is None:
            self.names = listed_names
        else:
            selected = set(selected_names)
            if selected - set(listed_names):
                raise ValueError("Selected names are not present in the split list")
            self.names = [name for name in listed_names if name in selected]
        self.images_dir = Path(images_dir).resolve(strict=True)
        self.masks_dir = Path(masks_dir).resolve(strict=True)
        self.expected_size = tuple(int(value) for value in expected_size)
        if len(self.expected_size) != 2 or min(self.expected_size) <= 0:
            raise ValueError(f"Invalid expected size: {self.expected_size}")
        self.pair_transform = pair_transform
        self.source = str(source)
        self.image_transform = image_transform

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
        if self.image_transform is not None:
            image = self.image_transform(image, filename)
            if image.size != (self.expected_size[1], self.expected_size[0]):
                raise ValueError("Image transform must preserve configured image size")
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
            "source": self.source,
            "image": image_tensor,
            "semantic": semantic,
            "valid_mask": target["valid_mask"],
            "target": target,
        }


class MixedTrainingDataset(Dataset):
    """Original training pairs followed by cleaned hard-image variants."""

    def __init__(self, original: AICSegmentationDataset, hard: AICSegmentationDataset) -> None:
        self.original = original
        self.hard = hard

    def __len__(self) -> int:
        return len(self.original) + len(self.hard)

    def _source_index(self, index: int) -> tuple[AICSegmentationDataset, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < len(self.original):
            return self.original, index
        return self.hard, index - len(self.original)

    def official_mask(self, index: int) -> np.ndarray:
        dataset, source_index = self._source_index(index)
        return dataset.official_mask(source_index)

    def __getitem__(self, index: int) -> dict[str, object]:
        dataset, source_index = self._source_index(index)
        return dataset[source_index]


def build_clean_hard_training_dataset(
    train_list: Path,
    val_list: Path,
    hard_list: Path,
    images_dir: Path,
    hard_images_dir: Path,
    masks_dir: Path,
    *,
    expected_size: tuple[int, int],
    expected_original: int,
    expected_hard: int,
    pair_transform: Callable[[Image.Image, np.ndarray], tuple[Image.Image, np.ndarray]] | None = None,
) -> MixedTrainingDataset:
    hard_names = select_clean_hard_names(train_list, val_list, hard_list)
    original = AICSegmentationDataset(
        train_list, images_dir, masks_dir,
        expected_size=expected_size, pair_transform=pair_transform,
    )
    if len(original) != expected_original or len(hard_names) != expected_hard:
        raise ValueError(
            f"Clean dataset counts differ: original={len(original)}, hard={len(hard_names)}"
        )
    hard_root = Path(hard_images_dir).resolve(strict=True)
    mask_root = Path(masks_dir).resolve(strict=True)
    missing_hard = [name for name in hard_names if not (hard_root / name).is_file()]
    missing_masks = [name for name in hard_names if not (mask_root / name).is_file()]
    if missing_hard:
        raise FileNotFoundError(f"Missing hard image: {missing_hard[:5]}")
    if missing_masks:
        raise FileNotFoundError(f"Missing hard mask: {missing_masks[:5]}")
    difficult = AICSegmentationDataset(
        hard_list, hard_root, mask_root,
        expected_size=expected_size, pair_transform=pair_transform,
        selected_names=hard_names, source="hard",
    )
    return MixedTrainingDataset(original, difficult)
