#!/usr/bin/env python3
"""Manifest-driven external semantic dataset for SAM3.1 Stage-G training."""

from __future__ import annotations

import io
import json
import random
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from aic_semantic_dataset import (
    IMAGE_SIZE,
    SOURCE_SIZE,
    _apply_image_augmentation,
    _make_sample,
    _resize_to_square,
)


def _ignore_label_boundaries(
    labels: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Ignore a narrow band around source annotation boundaries."""
    if radius <= 0:
        return labels
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    vertical = labels[1:] != labels[:-1]
    horizontal = labels[:, 1:] != labels[:, :-1]
    boundary[1:] |= vertical
    boundary[:-1] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    expanded = F.max_pool2d(
        boundary[None, None].float(),
        kernel_size=2 * radius + 1,
        stride=1,
        padding=radius,
    )[0, 0].bool()
    return labels.masked_fill(expanded, 0)


def _letterbox_to_square(
    image: torch.Tensor,
    labels: torch.Tensor,
    side: int,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize without aspect-ratio distortion, then pad to a square."""
    height, width = labels.shape
    scale = side / max(height, width)
    resized_height = max(1, int(round(height * scale)))
    resized_width = max(1, int(round(width * scale)))
    image = F.interpolate(
        image[None],
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0]
    labels = F.interpolate(
        labels[None, None].float(),
        size=(resized_height, resized_width),
        mode="nearest",
    )[0, 0].to(torch.long)
    remaining_height = side - resized_height
    remaining_width = side - resized_width
    if training:
        top = random.randint(0, remaining_height)
        left = random.randint(0, remaining_width)
    else:
        top = remaining_height // 2
        left = remaining_width // 2
    bottom = remaining_height - top
    right = remaining_width - left
    image = F.pad(image, (left, right, top, bottom), value=0.5)
    labels = F.pad(labels, (left, right, top, bottom), value=0)
    return image, labels


class GeneralSemanticDataset(torch.utils.data.Dataset):
    """Read mapped image/mask pairs from files or ZIP members."""

    def __init__(
        self,
        manifest: Path,
        prompts: dict[int, str],
        training: bool,
        max_images: int | None = None,
        augment: bool = True,
        augmentation_profile: str = "domain",
        scale_range: tuple[float, float] = (0.90, 1.20),
    ) -> None:
        if augmentation_profile not in {"none", "light", "domain"}:
            raise ValueError(
                f"Unknown augmentation profile: {augmentation_profile}"
            )
        raw = json.loads(manifest.read_text(encoding="utf-8"))
        entries = raw.get("entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Invalid or empty general manifest: {manifest}")
        self.manifest = manifest
        self.entries = entries[:max_images] if max_images is not None else entries
        self.prompts = prompts
        self.training = training
        self.augmentation_profile = (
            augmentation_profile if augment and training else "none"
        )
        self.augment = self.augmentation_profile != "none"
        self.scale_range = scale_range
        self._archives: dict[str, ZipFile] = {}

        sources = Counter()
        for index, entry in enumerate(self.entries):
            source = entry.get("source")
            storage = entry.get("storage")
            supervised = entry.get("supervised_classes")
            mapping = entry.get("label_mapping")
            if not isinstance(source, str) or not source:
                raise ValueError(f"Entry {index} has no source")
            if storage not in {"files", "zip"}:
                raise ValueError(f"Entry {index} has invalid storage={storage}")
            if (
                not isinstance(supervised, list)
                or not supervised
                or any(
                    not isinstance(class_id, int) or not 1 <= class_id <= 8
                    for class_id in supervised
                )
            ):
                raise ValueError(
                    f"Entry {index} has invalid supervised_classes"
                )
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"Entry {index} has no label_mapping")
            mapped_values = {int(value) for value in mapping.values()}
            if not mapped_values <= set(range(9)):
                raise ValueError(
                    f"Entry {index} maps outside AIC IDs 0..8"
                )
            if storage == "files":
                for key in ("image_path", "mask_path"):
                    if not Path(entry[key]).is_file():
                        raise FileNotFoundError(entry[key])
            else:
                if not Path(entry["archive"]).is_file():
                    raise FileNotFoundError(entry["archive"])
                if not entry.get("image_member") or not entry.get("mask_member"):
                    raise ValueError(f"Entry {index} has incomplete ZIP members")
            sources[source] += 1
        self.source_counts = dict(sorted(sources.items()))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archives"] = {}
        return state

    def __len__(self) -> int:
        return len(self.entries)

    def rare_sample_weights(self) -> torch.Tensor:
        return torch.tensor(
            [float(entry.get("sample_weight", 1.0)) for entry in self.entries],
            dtype=torch.float64,
        )

    def _read_pair(self, entry: dict) -> tuple[PILImage.Image, PILImage.Image]:
        if entry["storage"] == "files":
            return (
                PILImage.open(entry["image_path"]).convert("RGB"),
                PILImage.open(entry["mask_path"]).convert("L"),
            )
        archive_path = entry["archive"]
        archive = self._archives.get(archive_path)
        if archive is None:
            archive = ZipFile(archive_path)
            self._archives[archive_path] = archive
        return (
            PILImage.open(
                io.BytesIO(archive.read(entry["image_member"]))
            ).convert("RGB"),
            PILImage.open(
                io.BytesIO(archive.read(entry["mask_member"]))
            ).convert("L"),
        )

    def __getitem__(self, index: int):
        entry = self.entries[index]
        image_pil, mask_pil = self._read_pair(entry)
        image = TF.to_tensor(image_pil)
        raw_labels = np.asarray(mask_pil, dtype=np.uint8)
        observed = set(np.unique(raw_labels).tolist())
        mapping = {int(key): int(value) for key, value in entry["label_mapping"].items()}
        if not observed <= set(mapping):
            raise ValueError(
                f"{entry['name']}: unmapped raw IDs {sorted(observed - set(mapping))}"
            )
        lookup = np.zeros(256, dtype=np.uint8)
        for raw_id, class_id in mapping.items():
            lookup[raw_id] = class_id
        labels = torch.from_numpy(lookup[raw_labels].copy()).to(torch.long)

        supervised_classes = torch.zeros(8, dtype=torch.bool)
        supervised_classes[
            torch.tensor(entry["supervised_classes"], dtype=torch.long) - 1
        ] = True
        present = set(torch.unique(labels).tolist()) - {0}
        unavailable = [
            class_id
            for class_id in present
            if not bool(supervised_classes[class_id - 1])
        ]
        if unavailable:
            raise ValueError(
                f"{entry['name']}: mapped labels unavailable for supervision "
                f"{sorted(unavailable)}"
            )
        if not present:
            raise ValueError(
                f"{entry['name']}: mask has no mapped supervision pixels"
            )
        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                labels = torch.flip(labels, dims=(-1,))
            if random.random() < 0.5:
                image = TF.vflip(image)
                labels = torch.flip(labels, dims=(-2,))
            if random.random() < 0.5:
                turns = random.randrange(4)
                image = torch.rot90(image, turns, dims=(-2, -1))
                labels = torch.rot90(labels, turns, dims=(-2, -1))
            image = _apply_image_augmentation(
                image,
                profile=self.augmentation_profile,
            )

        image, labels = _letterbox_to_square(
            image,
            labels,
            side=SOURCE_SIZE,
            training=self.augment,
        )
        image, labels = _resize_to_square(
            image=image,
            labels=labels,
            side=SOURCE_SIZE,
            training=self.augment,
            scale_range=self.scale_range,
        )
        metric_labels = labels.clone() if not self.training else None
        if self.training:
            unmasked_labels = labels
            labels = _ignore_label_boundaries(
                labels,
                radius=int(entry.get("boundary_ignore_radius", 0)),
            )
            if not bool((labels != 0).any()):
                labels = unmasked_labels
        image = TF.resize(
            image,
            [IMAGE_SIZE, IMAGE_SIZE],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        labels = F.interpolate(
            labels[None, None].float(),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="nearest",
        )[0, 0].to(torch.long)
        image = (image - 0.5) / 0.5

        return _make_sample(
            image=image,
            labels=labels,
            prompts=self.prompts,
            index=index,
            name=entry["name"],
            metric_labels=metric_labels,
            supervised_classes=supervised_classes,
            loss_weight=float(entry.get("loss_weight", 1.0)),
            source=entry["source"],
        )
