from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF

from .constants import map_official_to_internal
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def read_names(path: str | Path) -> list[str]:
    names = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not names or len(set(names)) != len(names) or any(Path(name).name != name or not name.endswith(".png") for name in names):
        raise ValueError(f"Invalid split list: {path}")
    return names


def build_records(data: dict) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    train = read_names(data["train_list"])
    val = read_names(data["val_list"])
    hard_list = read_names(data["hard_list"])
    if set(train) & set(val):
        raise ValueError("Training and validation names overlap")
    if len(set(train) | set(val)) != 6832:
        raise ValueError("Unexpected AIC split union")
    train_set = set(train)
    hard = [name for name in hard_list if name in train_set]
    if set(hard_list) & set(val):
        raise ValueError("trainadd list intersects validation")
    if (len(train), len(hard), len(val)) != (5464, 1024, 1368):
        raise ValueError(f"Unexpected counts: {len(train)}, {len(hard)}, {len(val)}")
    original_root = Path(data["images_dir"])
    hard_root = Path(data["hard_images_dir"])
    mask_root = Path(data["masks_dir"])
    original = [(str(original_root / name), str(mask_root / name), "original") for name in train]
    difficult = [(str(hard_root / name), str(mask_root / name), "trainadd") for name in hard]
    validation = [(str(original_root / name), str(mask_root / name), "original") for name in val]
    for image, mask, _ in original + difficult + validation:
        if not Path(image).is_file() or not Path(mask).is_file():
            raise FileNotFoundError(f"Missing pair: {image}, {mask}")
    return original + difficult, validation


def _rare_crop(image: torch.Tensor, labels: torch.Tensor, crop_side: int = 640):
    present = [labels == class_id for class_id in (5, 8) if bool((labels == class_id).any())]
    if not present:
        return image, labels
    focus = random.choice(present).nonzero(as_tuple=False)
    y, x = focus[random.randrange(len(focus))].tolist()
    top = min(max(y - random.randint(crop_side // 4, 3 * crop_side // 4), 0), labels.shape[0] - crop_side)
    left = min(max(x - random.randint(crop_side // 4, 3 * crop_side // 4), 0), labels.shape[1] - crop_side)
    image = image[:, top:top + crop_side, left:left + crop_side]
    labels = labels[top:top + crop_side, left:left + crop_side]
    image = TF.resize(image, [1024, 1024], interpolation=InterpolationMode.BILINEAR, antialias=True)
    labels = F.interpolate(labels[None, None].float(), size=(1024, 1024), mode="nearest")[0, 0].long()
    return image, labels


def augment_light(image: torch.Tensor, labels: torch.Tensor, *, force_crop: bool = False):
    if random.random() < 0.5:
        image, labels = TF.hflip(image), torch.flip(labels, (-1,))
    if random.random() < 0.5:
        image, labels = TF.vflip(image), torch.flip(labels, (-2,))
    if random.random() < 0.5:
        turns = random.randrange(4)
        image, labels = torch.rot90(image, turns, (-2, -1)), torch.rot90(labels, turns, (-2, -1))
    image = ColorJitter(brightness=0.20, contrast=0.20, saturation=0.20, hue=0.04)(image)
    if force_crop or random.random() < 0.35:
        image, labels = _rare_crop(image, labels)
    side = max(1, round(1024 * random.uniform(0.90, 1.25)))
    image = TF.resize(image, [side, side], interpolation=InterpolationMode.BILINEAR, antialias=True)
    labels = F.interpolate(labels[None, None].float(), size=(side, side), mode="nearest")[0, 0].long()
    if side >= 1024:
        top, left = random.randint(0, side - 1024), random.randint(0, side - 1024)
        image, labels = image[:, top:top + 1024, left:left + 1024], labels[top:top + 1024, left:left + 1024]
    else:
        top, left = random.randint(0, 1024 - side), random.randint(0, 1024 - side)
        bottom, right = 1024 - side - top, 1024 - side - left
        image = TF.pad(image, [left, top, right, bottom], fill=0.5)
        labels = F.pad(labels, [left, right, top, bottom], value=0)
    return image, labels


class AICDataset(Dataset):
    def __init__(self, records: list[tuple[str, str, str]], *, augment: bool):
        self.records = records
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        image_path, mask_path, source = self.records[index]
        with Image.open(image_path) as handle:
            rgb = np.asarray(handle.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(mask_path) as handle:
            labels = np.asarray(handle.convert("L"), dtype=np.uint8).copy()
        if rgb.shape != (1024, 1024, 3) or labels.shape != (1024, 1024):
            raise ValueError(f"Bad shape for {image_path}: {rgb.shape}, {labels.shape}")
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        label = torch.from_numpy(labels.astype(np.int64))
        if self.augment:
            image, label = augment_light(image, label)
        semantic = torch.from_numpy(map_official_to_internal(label.numpy()).copy()).long()
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        return {"image": image, "semantic": semantic, "source": source, "filename": Path(image_path).name}
