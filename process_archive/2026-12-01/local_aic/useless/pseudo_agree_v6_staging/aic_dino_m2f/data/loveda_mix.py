from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from .dataset import AICSegmentationDataset, _read_names


def select_vehicle_top_names(
    train_list: Path,
    val_list: Path,
    masks_dir: Path,
    *,
    limit: int,
    seed: int,
    expected_size: tuple[int, int] = (1024, 1024),
    show_progress: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Rank original AIC train images by Vehicle pixel fraction (all are 1024 square)."""
    train_names = _read_names(train_list)
    val_names = set(_read_names(val_list))
    if val_names.intersection(train_names):
        raise ValueError("Train/validation overlap detected")
    if not 0 < limit <= len(train_names):
        raise ValueError("Vehicle selection limit must be within the training split")
    mask_root = Path(masks_dir).resolve(strict=True)
    ranked: list[tuple[int, str, str]] = []
    positive_total = 0
    for name in tqdm(train_names, desc="rank AIC Vehicle masks", disable=not show_progress, dynamic_ncols=True):
        with Image.open(mask_root / name) as handle:
            mask = np.asarray(handle.convert("L"), dtype=np.uint8)
        if mask.shape != expected_size:
            raise ValueError(f"Unexpected AIC mask shape: {name}: {mask.shape}")
        vehicle_pixels = int(np.count_nonzero(mask == 8))
        positive_total += int(vehicle_pixels > 0)
        tie = sha256(f"{seed}:{name}".encode("utf-8")).hexdigest()
        ranked.append((-vehicle_pixels, tie, name))
    ranked.sort()
    selected = [name for _, _, name in ranked[:limit]]
    return selected, {
        "aic_train_total": len(train_names),
        "aic_selected": len(selected),
        "vehicle_positive_total": positive_total,
        "vehicle_positive_selected": sum(pixels < 0 for pixels, _, _ in ranked[:limit]),
    }


def discover_loveda_pairs(images_dir: Path, masks_dir: Path) -> list[str]:
    images = {path.name for path in Path(images_dir).resolve(strict=True).glob("*.png") if path.is_file()}
    masks = {path.name for path in Path(masks_dir).resolve(strict=True).glob("*.png") if path.is_file()}
    if images != masks:
        raise ValueError(f"LoveDA image/mask pair mismatch: image_only={sorted(images-masks)[:5]}, mask_only={sorted(masks-images)[:5]}")
    if not images:
        raise ValueError("No LoveDA image/mask pairs found")
    return sorted(images)


class MultiSourceDataset(Dataset):
    """Expose AIC and LoveDA subsets through the existing training interface."""

    def __init__(self, sources: Sequence[AICSegmentationDataset]) -> None:
        if not sources:
            raise ValueError("At least one training source is required")
        self.sources = tuple(sources)
        self.cumulative = np.cumsum([len(source) for source in sources]).tolist()

    def __len__(self) -> int:
        return self.cumulative[-1]

    def _locate(self, index: int) -> tuple[AICSegmentationDataset, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        for source, end in zip(self.sources, self.cumulative):
            start = end - len(source)
            if index < end:
                return source, index - start
        raise AssertionError("Unreachable dataset index")

    def official_mask(self, index: int) -> np.ndarray:
        source, local = self._locate(index)
        return source.official_mask(local)

    def __getitem__(self, index: int) -> dict[str, object]:
        source, local = self._locate(index)
        sample = source[local]
        sample["filename"] = f"{source.source}/{sample['filename']}"
        return sample


def build_loveda_mix_dataset(
    *,
    original_train_list: Path,
    val_list: Path,
    selected_aic_list: Path,
    images_dir: Path,
    masks_dir: Path,
    loveda_root: Path,
    rural_list: Path,
    urban_list: Path,
    expected_size: tuple[int, int],
    pair_transform: Callable | None,
    expected_aic: int,
    expected_loveda: int,
) -> MultiSourceDataset:
    original = set(_read_names(original_train_list))
    selected = _read_names(selected_aic_list)
    if len(selected) != expected_aic or set(selected) - original:
        raise ValueError("Selected AIC manifest does not match the original training split")
    if set(selected).intersection(_read_names(val_list)):
        raise ValueError("Selected AIC manifest overlaps validation")
    datasets = [AICSegmentationDataset(
        selected_aic_list, images_dir, masks_dir,
        expected_size=expected_size, pair_transform=pair_transform, source="aic",
    )]
    for region, manifest in (("Rural", rural_list), ("Urban", urban_list)):
        base = Path(loveda_root) / "Train" / region
        listed = _read_names(manifest)
        actual = discover_loveda_pairs(base / "images_png", base / "masks_png")
        if listed != actual:
            raise ValueError(f"LoveDA {region} manifest differs from source pairs")
        datasets.append(AICSegmentationDataset(
            manifest, base / "images_png", base / "masks_png",
            expected_size=expected_size, pair_transform=pair_transform,
            source=f"loveda_{region.lower()}",
        ))
    if sum(map(len, datasets[1:])) != expected_loveda:
        raise ValueError("LoveDA count differs from configured count")
    return MultiSourceDataset(datasets)
