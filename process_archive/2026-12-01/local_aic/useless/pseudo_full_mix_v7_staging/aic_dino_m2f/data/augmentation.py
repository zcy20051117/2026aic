from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Protocol

import numpy as np
from PIL import Image


OFFICIAL_BARREN_ID = 5
SMALL_BARREN_RATIO_MAX = 0.01479625702
MEDIUM_BARREN_RATIO_MAX = 0.04709005356


class RandomSource(Protocol):
    def choice(self, seq: object) -> object: ...

    def random(self) -> float: ...


def apply_d4(
    image: Image.Image, mask: np.ndarray, *, transform_index: int
) -> tuple[Image.Image, np.ndarray]:
    """Apply one of eight dihedral transforms to an RGB image and its label mask."""
    if transform_index not in range(8):
        raise ValueError(f"D4 transform index must be in [0, 7], got {transform_index}")
    image_array = np.asarray(image.convert("RGB"))
    mask_array = np.asarray(mask)
    if image_array.shape[:2] != mask_array.shape:
        raise ValueError("Image and mask dimensions must match before D4 augmentation")
    rotations = transform_index % 4
    if rotations:
        image_array = np.rot90(image_array, rotations)
        mask_array = np.rot90(mask_array, rotations)
    if transform_index >= 4:
        image_array = np.fliplr(image_array)
        mask_array = np.fliplr(mask_array)
    return Image.fromarray(np.ascontiguousarray(image_array)), np.ascontiguousarray(mask_array)


def compute_guided_crop_bounds(
    official_mask: np.ndarray, *, crop_size: int, rng: RandomSource
) -> tuple[int, int, int, int]:
    """Choose a crop containing a random Barren pixel, clamped to image boundaries."""
    mask = np.asarray(official_mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask, got {mask.shape}")
    height, width = mask.shape
    if crop_size <= 0 or crop_size > min(height, width):
        raise ValueError(f"Invalid crop size {crop_size} for mask shape {mask.shape}")
    ys, xs = np.nonzero(mask == OFFICIAL_BARREN_ID)
    if len(ys) == 0:
        raise ValueError("Guided crop requires at least one Barren pixel")
    selected = int(rng.choice(list(range(len(ys)))))
    selected_y, selected_x = int(ys[selected]), int(xs[selected])
    top = min(max(selected_y - crop_size // 2, 0), height - crop_size)
    left = min(max(selected_x - crop_size // 2, 0), width - crop_size)
    return top, left, selected_y, selected_x


def guided_crop_and_resize(
    image: Image.Image,
    official_mask: np.ndarray,
    *,
    crop_size: int,
    output_size: tuple[int, int],
    rng: RandomSource,
) -> tuple[Image.Image, np.ndarray]:
    """Crop an image/mask pair around Barren and restore the configured output size."""
    top, left, _, _ = compute_guided_crop_bounds(official_mask, crop_size=crop_size, rng=rng)
    crop_box = (left, top, left + crop_size, top + crop_size)
    output_width, output_height = int(output_size[1]), int(output_size[0])
    cropped_image = image.convert("RGB").crop(crop_box).resize(
        (output_width, output_height), resample=Image.Resampling.BILINEAR
    )
    cropped_mask = Image.fromarray(np.asarray(official_mask, dtype=np.uint8)).crop(crop_box).resize(
        (output_width, output_height), resample=Image.Resampling.NEAREST
    )
    return cropped_image, np.asarray(cropped_mask, dtype=np.uint8).copy()


def guided_crop_size_for_barren_ratio(
    ratio: float,
    *,
    small_ratio_max: float = SMALL_BARREN_RATIO_MAX,
    medium_ratio_max: float = MEDIUM_BARREN_RATIO_MAX,
    small_crop_size: int = 512,
    medium_crop_size: int = 768,
) -> int | None:
    """Return the configured Barren-guided crop size for one full-image ratio."""
    if ratio <= 0.0:
        return None
    if ratio <= small_ratio_max:
        return small_crop_size
    if ratio <= medium_ratio_max:
        return medium_crop_size
    return None


class TrainBarrenAugmenter:
    """D4 augmentation plus ratio-dependent Barren-guided crop for training only."""

    def __init__(
        self,
        *,
        small_ratio_max: float = SMALL_BARREN_RATIO_MAX,
        medium_ratio_max: float = MEDIUM_BARREN_RATIO_MAX,
        crop_probability: float = 0.70,
        small_crop_size: int = 512,
        medium_crop_size: int = 768,
    ) -> None:
        if not 0.0 <= crop_probability <= 1.0:
            raise ValueError("crop_probability must lie in [0, 1]")
        self.small_ratio_max = float(small_ratio_max)
        self.medium_ratio_max = float(medium_ratio_max)
        self.crop_probability = float(crop_probability)
        self.small_crop_size = int(small_crop_size)
        self.medium_crop_size = int(medium_crop_size)

    def __call__(self, image: Image.Image, official_mask: np.ndarray) -> tuple[Image.Image, np.ndarray]:
        image, mask = apply_d4(image, official_mask, transform_index=random.randrange(8))
        barren_ratio = float(np.count_nonzero(mask == OFFICIAL_BARREN_ID)) / float(mask.size)
        crop_size = guided_crop_size_for_barren_ratio(
            barren_ratio,
            small_ratio_max=self.small_ratio_max,
            medium_ratio_max=self.medium_ratio_max,
            small_crop_size=self.small_crop_size,
            medium_crop_size=self.medium_crop_size,
        )
        if crop_size is not None and random.random() < self.crop_probability:
            return guided_crop_and_resize(
                image,
                mask,
                crop_size=crop_size,
                output_size=mask.shape,
                rng=random,
            )
        return image, mask


def build_train_barren_augmenter(options: Mapping[str, object]) -> TrainBarrenAugmenter:
    """Create the V3 training augmenter from the optional YAML augmentation block."""
    return TrainBarrenAugmenter(
        small_ratio_max=float(options.get("small_barren_ratio_max", SMALL_BARREN_RATIO_MAX)),
        medium_ratio_max=float(options.get("medium_barren_ratio_max", MEDIUM_BARREN_RATIO_MAX)),
        crop_probability=float(options.get("crop_probability", 0.70)),
        small_crop_size=int(options.get("small_crop_size", 512)),
        medium_crop_size=int(options.get("medium_crop_size", 768)),
    )
