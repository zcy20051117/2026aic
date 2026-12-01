#!/usr/bin/env python3
"""AIC semantic data path for the official SAM3 training structures."""

from __future__ import annotations

import io
import json
import random
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image as PILImage


# The worker image's wandb protobuf is incompatible with timm's eager import.
sys.modules.setdefault("wandb", types.ModuleType("wandb"))

from sam3.train.data.collator import collate_fn_api
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    Image,
    InferenceMetadata,
)
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


FOREGROUND_CLASS_IDS = (2, 3, 4, 5, 6, 7, 8)
IMAGE_SIZE = 1008
SOURCE_SIZE = 1024
EVALUATION_VARIANTS = (
    "clean",
    "brightness_0.8",
    "brightness_1.2",
    "contrast_0.8",
    "contrast_1.2",
    "saturation_0.8",
    "saturation_1.2",
    "jpeg_60",
    "scale_0.75",
    "scale_1.25",
    "blur_1.0",
    "shadow_0.15",
)


@dataclass
class AICSample:
    datapoint: Datapoint
    labels: torch.Tensor
    metric_labels: torch.Tensor | None
    soft_probabilities: torch.Tensor | None
    name: str
    supervised_classes: torch.Tensor
    loss_weight: float = 1.0
    source: str = "aic"


def read_split(path: Path) -> list[str]:
    names = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Invalid or empty split file: {path}")
    if any(Path(name).name != name or not name.endswith(".png") for name in names):
        raise ValueError(f"Split must contain bare .png names: {path}")
    return names


def _resize_to_square(
    image: torch.Tensor,
    labels: torch.Tensor,
    side: int,
    training: bool,
    scale_range: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = random.uniform(*scale_range) if training else 1.0
    scaled_side = max(1, int(round(side * scale)))
    image = TF.resize(
        image,
        [scaled_side, scaled_side],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    labels = F.interpolate(
        labels[None, None].float(),
        size=(scaled_side, scaled_side),
        mode="nearest",
    )[0, 0].to(torch.long)

    if scaled_side >= side:
        max_offset = scaled_side - side
        if training:
            top = random.randint(0, max_offset)
            left = random.randint(0, max_offset)
        else:
            top = max_offset // 2
            left = max_offset // 2
        image = image[:, top : top + side, left : left + side]
        labels = labels[top : top + side, left : left + side]
    else:
        total = side - scaled_side
        if training:
            top = random.randint(0, total)
            left = random.randint(0, total)
        else:
            top = total // 2
            left = total // 2
        bottom = total - top
        right = total - left
        image = TF.pad(image, [left, right, top, bottom], fill=0.5)
        labels = F.pad(labels, [left, right, top, bottom], value=0)
    return image, labels


def _ignore_label_boundaries(
    labels: torch.Tensor,
    radius: int,
) -> torch.Tensor:
    """Replace a narrow band around annotation boundaries with Ignore."""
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


def _apply_image_augmentation(
    image: torch.Tensor,
    profile: str,
) -> torch.Tensor:
    image = ColorJitter(
        brightness=0.20,
        contrast=0.20,
        saturation=0.20,
        hue=0.04,
    )(image)
    if profile == "domain" and random.random() < 0.30:
        gamma = random.uniform(0.75, 1.35)
        image = image.clamp(0, 1).pow(gamma)
    if profile == "domain" and random.random() < 0.15:
        kernel_size = random.choice((3, 5))
        image = TF.gaussian_blur(image, [kernel_size, kernel_size])
    if profile == "domain" and random.random() < 0.20:
        quality = random.randint(55, 100)
        buffer = io.BytesIO()
        TF.to_pil_image(image.clamp(0, 1)).save(
            buffer,
            format="JPEG",
            quality=quality,
        )
        buffer.seek(0)
        image = TF.to_tensor(PILImage.open(buffer).convert("RGB"))
    if profile == "domain" and random.random() < 0.15:
        height, width = image.shape[-2:]
        shadow_height = random.randint(max(1, height // 12), max(2, height // 3))
        shadow_width = random.randint(max(1, width // 12), max(2, width // 3))
        top = random.randint(0, height - shadow_height)
        left = random.randint(0, width - shadow_width)
        attenuation = random.uniform(0.50, 0.82)
        image = image.clone()
        image[
            :,
            top : top + shadow_height,
            left : left + shadow_width,
        ] *= attenuation
    return image.clamp(0, 1)


def _rare_focused_crop(
    image: torch.Tensor,
    labels: torch.Tensor,
    class_ids: tuple[int, ...] = (5, 8),
    crop_side: int = 640,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop around one present rare-class pixel and restore input resolution."""
    height, width = labels.shape
    if crop_side >= min(height, width):
        return image, labels
    present_masks = [
        labels == class_id
        for class_id in class_ids
        if bool((labels == class_id).any())
    ]
    if not present_masks:
        return image, labels
    focus_mask = random.choice(present_masks)
    coordinates = focus_mask.nonzero(as_tuple=False)
    focus_y, focus_x = coordinates[random.randrange(len(coordinates))].tolist()
    jitter_min = crop_side // 4
    jitter_max = crop_side - jitter_min
    top = min(
        max(focus_y - random.randint(jitter_min, jitter_max), 0),
        height - crop_side,
    )
    left = min(
        max(focus_x - random.randint(jitter_min, jitter_max), 0),
        width - crop_side,
    )
    image = image[:, top : top + crop_side, left : left + crop_side]
    labels = labels[top : top + crop_side, left : left + crop_side]
    image = TF.resize(
        image,
        [height, width],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    labels = F.interpolate(
        labels[None, None].float(),
        size=(height, width),
        mode="nearest",
    )[0, 0].to(torch.long)
    return image, labels


def _apply_evaluation_variant(
    image: torch.Tensor,
    variant: str,
) -> torch.Tensor:
    if variant == "clean":
        return image
    operation, value_text = variant.rsplit("_", 1)
    value = float(value_text)
    if operation == "brightness":
        return TF.adjust_brightness(image, value).clamp(0, 1)
    if operation == "contrast":
        return TF.adjust_contrast(image, value).clamp(0, 1)
    if operation == "saturation":
        return TF.adjust_saturation(image, value).clamp(0, 1)
    if operation == "jpeg":
        buffer = io.BytesIO()
        TF.to_pil_image(image).save(
            buffer,
            format="JPEG",
            quality=int(value),
        )
        buffer.seek(0)
        return TF.to_tensor(PILImage.open(buffer).convert("RGB"))
    if operation == "scale":
        side = max(1, int(round(SOURCE_SIZE * value)))
        return TF.resize(
            TF.resize(
                image,
                [side, side],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            [SOURCE_SIZE, SOURCE_SIZE],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
    if operation == "blur":
        return TF.gaussian_blur(
            image,
            kernel_size=[5, 5],
            sigma=[value, value],
        )
    if operation == "shadow":
        height, width = image.shape[-2:]
        shadow_height = max(1, int(round(height * value)))
        shadowed = image.clone()
        top = (height - shadow_height) // 2
        shadowed[:, top : top + shadow_height] *= 0.60
        return shadowed
    raise ValueError(f"Unknown evaluation variant: {variant}")


def _make_sample(
    image: torch.Tensor,
    labels: torch.Tensor,
    prompts: dict[int, str],
    index: int,
    name: str,
    metric_labels: torch.Tensor | None,
    supervised_classes: torch.Tensor,
    soft_probabilities: torch.Tensor | None = None,
    loss_weight: float = 1.0,
    source: str = "aic",
) -> AICSample:
    queries = []
    for class_id in FOREGROUND_CLASS_IDS:
        queries.append(
            FindQueryLoaded(
                query_text=prompts[class_id],
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                semantic_target=(labels == class_id),
                is_pixel_exhaustive=True,
                inference_metadata=InferenceMetadata(
                    coco_image_id=index,
                    original_image_id=index,
                    original_category_id=class_id,
                    original_size=(SOURCE_SIZE, SOURCE_SIZE),
                    object_id=class_id,
                    frame_index=0,
                    is_conditioning_only=False,
                ),
            )
        )

    datapoint = Datapoint(
        find_queries=queries,
        images=[
            Image(
                data=image,
                objects=[],
                size=(IMAGE_SIZE, IMAGE_SIZE),
            )
        ],
    )
    return AICSample(
        datapoint=datapoint,
        labels=labels,
        metric_labels=metric_labels,
        soft_probabilities=soft_probabilities,
        name=name,
        supervised_classes=supervised_classes,
        loss_weight=loss_weight,
        source=source,
    )


class AICSemanticDataset(torch.utils.data.Dataset):
    """Load paired AIC PNGs and create seven non-empty semantic queries."""

    def __init__(
        self,
        dataset_root: Path,
        split_file: Path,
        prompts: dict[int, str],
        training: bool,
        max_images: int | None = None,
        augment: bool = True,
        augmentation_profile: str = "light",
        evaluation_variant: str = "clean",
        scale_range: tuple[float, float] = (0.90, 1.25),
        rare_aware_crop: bool = False,
        rare_crop_probability: float = 0.35,
        quality_manifest: Path | None = None,
        image_dir: Path | None = None,
    ) -> None:
        if augmentation_profile not in {"none", "light", "domain"}:
            raise ValueError(
                f"Unknown augmentation profile: {augmentation_profile}"
            )
        if evaluation_variant not in EVALUATION_VARIANTS:
            raise ValueError(f"Unknown evaluation variant: {evaluation_variant}")
        if training and evaluation_variant != "clean":
            raise ValueError("Evaluation variants cannot be used for training")
        self.dataset_root = dataset_root
        self.image_dir = Path(image_dir) if image_dir is not None else dataset_root / "train" / "images"
        self.names = read_split(split_file)
        if max_images is not None:
            self.names = self.names[:max_images]
        self.prompts = prompts
        self.training = training
        self.augmentation_profile = (
            augmentation_profile if augment and training else "none"
        )
        self.augment = self.augmentation_profile != "none"
        self.evaluation_variant = evaluation_variant
        self.scale_range = scale_range
        self.rare_aware_crop = rare_aware_crop
        self.rare_crop_probability = rare_crop_probability
        self.quality_manifest = quality_manifest
        self.quality_by_name: dict[str, dict] = {}

        if quality_manifest is not None:
            raw_quality = json.loads(
                quality_manifest.read_text(encoding="utf-8")
            )
            entries = raw_quality.get("entries")
            if not isinstance(entries, list) or not entries:
                raise ValueError(
                    f"Invalid or empty AIC quality manifest: {quality_manifest}"
                )
            for entry_index, entry in enumerate(entries):
                name = entry.get("name")
                loss_weight = entry.get("loss_weight")
                boundary_ignore_radius = entry.get(
                    "boundary_ignore_radius",
                    0,
                )
                if not isinstance(name, str) or not name:
                    raise ValueError(
                        f"Quality entry {entry_index} has no valid name"
                    )
                if name in self.quality_by_name:
                    raise ValueError(
                        f"Duplicate quality entry for {name}"
                    )
                if (
                    not isinstance(loss_weight, (int, float))
                    or not 0.0 < float(loss_weight) <= 1.0
                ):
                    raise ValueError(
                        f"{name}: loss_weight must be in (0, 1]"
                    )
                if (
                    not isinstance(boundary_ignore_radius, int)
                    or not 0 <= boundary_ignore_radius <= 8
                ):
                    raise ValueError(
                        f"{name}: boundary_ignore_radius must be in 0..8"
                    )
                self.quality_by_name[name] = entry
            missing_quality = sorted(
                set(self.names) - set(self.quality_by_name)
            )
            if missing_quality:
                raise ValueError(
                    "Quality manifest does not cover the training split; "
                    f"first missing={missing_quality[0]}"
                )

        image_dir = self.image_dir
        mask_dir = dataset_root / "train" / "masks"
        missing = [
            name
            for name in self.names
            if not (image_dir / name).is_file() or not (mask_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} image/mask pairs; first={missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.names)

    def rare_sample_weights(self) -> torch.Tensor:
        """Return the plan's 50/50 uniform and rare-aware sampling mixture."""
        mask_dir = self.dataset_root / "train" / "masks"
        rare_coefficients = {
            4: 0.5,
            5: 0.9,
            7: 0.5,
            8: 1.5,
        }
        rare_weights = []
        for name in self.names:
            labels = np.asarray(PILImage.open(mask_dir / name).convert("L"))
            present = set(np.unique(labels).tolist())
            rare_weights.append(
                1.0
                + sum(
                    coefficient
                    for class_id, coefficient in rare_coefficients.items()
                    if class_id in present
                )
            )
        rare_weights = torch.tensor(rare_weights, dtype=torch.float64)
        rare_weights.clamp_(max=3.0 * rare_weights.mean())
        uniform_probability = torch.full_like(
            rare_weights,
            1.0 / len(rare_weights),
        )
        rare_probability = rare_weights / rare_weights.sum()
        return 0.5 * uniform_probability + 0.5 * rare_probability

    def __getitem__(self, index: int) -> AICSample:
        name = self.names[index]
        image_path = self.image_dir / name
        mask_path = self.dataset_root / "train" / "masks" / name

        image = TF.to_tensor(PILImage.open(image_path).convert("RGB"))
        labels = torch.from_numpy(
            np.asarray(
                PILImage.open(mask_path).convert("L"),
                dtype=np.uint8,
            ).copy()
        ).to(torch.long)
        if image.shape[-2:] != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(f"{name}: expected 1024x1024 RGB image, got {image.shape}")
        if labels.shape != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(f"{name}: expected 1024x1024 mask, got {labels.shape}")
        if int(labels.min()) < 0 or int(labels.max()) > 8:
            raise ValueError(f"{name}: mask IDs outside 0..8")
        metric_labels = labels.clone() if not self.training else None
        quality = self.quality_by_name.get(name, {})
        if self.training:
            unmasked_labels = labels
            labels = _ignore_label_boundaries(
                labels,
                radius=int(quality.get("boundary_ignore_radius", 0)),
            )
            if not bool((labels != 0).any()):
                labels = unmasked_labels
        if not self.training:
            image = _apply_evaluation_variant(
                image,
                self.evaluation_variant,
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
            if (
                self.rare_aware_crop
                and random.random() < self.rare_crop_probability
            ):
                image, labels = _rare_focused_crop(image, labels)

        image, labels = _resize_to_square(
            image=image,
            labels=labels,
            side=SOURCE_SIZE,
            training=self.augment,
            scale_range=self.scale_range,
        )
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
            name=name,
            metric_labels=metric_labels,
            supervised_classes=torch.ones(8, dtype=torch.bool),
            loss_weight=float(quality.get("loss_weight", 1.0)),
        )



class AICCombinedDataset(torch.utils.data.ConcatDataset):
    """Combine original and processed labeled images without changing loss semantics."""
    def __init__(self, original, added):
        super().__init__([original, added])
        self.source_counts = {"aic": len(original), "trainadd": len(added)}

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if index >= len(self.datasets[0]):
            return replace(sample, source="trainadd", name="trainadd:" + sample.name)
        return sample

    def rare_sample_weights(self):
        parts = []
        for dataset in self.datasets:
            weights = dataset.rare_sample_weights().to(torch.float64)
            parts.append(weights / weights.sum() * (len(dataset) / len(self)))
        return torch.cat(parts)


class AICPseudoLabelDataset(torch.utils.data.Dataset):
    """Load high-confidence pseudo labels, mapping 255 to the internal ignore ID."""

    def __init__(
        self,
        manifest: Path,
        prompts: dict[int, str],
        training: bool = True,
        augment: bool = True,
        augmentation_profile: str = "domain",
        scale_range: tuple[float, float] = (0.90, 1.25),
        rare_aware_crop: bool = False,
        rare_crop_probability: float = 0.35,
        load_soft_probabilities: bool = False,
    ) -> None:
        if augmentation_profile not in {"none", "light", "domain"}:
            raise ValueError(
                f"Unknown augmentation profile: {augmentation_profile}"
            )
        self.project_root = Path(__file__).resolve().parents[2]
        self.manifest = Path(manifest)
        if not self.manifest.is_file():
            raise FileNotFoundError(self.manifest)
        self.entries = [
            json.loads(line)
            for line in self.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.entries = [
            entry
            for entry in self.entries
            if entry.get("use_for_training", True)
        ]
        if not self.entries:
            raise ValueError(f"No trainable pseudo labels in {self.manifest}")
        for entry in self.entries:
            loss_weight = float(entry.get("loss_weight", 1.0))
            if not 0.0 < loss_weight <= 1.0:
                raise ValueError(
                    f"{entry.get('name', '<unknown>')}: pseudo loss_weight "
                    "must be in (0, 1]"
                )
        self.prompts = prompts
        self.training = training
        self.augmentation_profile = (
            augmentation_profile if augment and training else "none"
        )
        self.augment = self.augmentation_profile != "none"
        self.scale_range = scale_range
        self.rare_aware_crop = rare_aware_crop
        self.rare_crop_probability = rare_crop_probability
        self.load_soft_probabilities = load_soft_probabilities

        missing = []
        for entry in self.entries:
            keys = ["image", "pseudo_mask"]
            if self.load_soft_probabilities:
                keys.append("soft_probabilities")
            for key in keys:
                if key not in entry:
                    missing.append(f"{entry.get('name', '<unknown>')}:{key}")
                    continue
                path = Path(entry[key])
                if not path.is_absolute():
                    path = self.project_root / path
                if not path.is_file():
                    missing.append(str(path))
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} pseudo-label files; first={missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.entries)

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path

    def __getitem__(self, index: int) -> AICSample:
        entry = self.entries[index]
        image_path = self._resolve(entry["image"])
        mask_path = self._resolve(entry["pseudo_mask"])
        image = TF.to_tensor(PILImage.open(image_path).convert("RGB"))
        raw_labels = np.asarray(
            PILImage.open(mask_path).convert("L"),
            dtype=np.uint8,
        )
        observed = set(np.unique(raw_labels).tolist())
        allowed = set(range(1, 9)) | {255}
        if not observed.issubset(allowed):
            raise ValueError(
                f"{mask_path}: pseudo-label IDs outside 1..8 and 255"
            )
        labels = torch.from_numpy(raw_labels.copy()).to(torch.long)
        labels[labels == 255] = 0
        soft_probabilities = None
        if self.load_soft_probabilities:
            soft_path = self._resolve(entry["soft_probabilities"])
            values = np.load(soft_path, mmap_mode="r")
            if (
                values.shape != (8, SOURCE_SIZE, SOURCE_SIZE)
                or values.dtype != np.float16
            ):
                raise ValueError(
                    f"{soft_path}: expected float16 [8,{SOURCE_SIZE},{SOURCE_SIZE}]"
                )
            soft_probabilities = torch.from_numpy(
                np.asarray(values, dtype=np.float32).copy()
            )
            if not torch.isfinite(soft_probabilities).all():
                raise ValueError(f"{soft_path}: soft probabilities are non-finite")
            soft_probabilities = soft_probabilities.clamp_min(0.0)
            soft_probabilities = soft_probabilities / soft_probabilities.sum(
                dim=0,
                keepdim=True,
            ).clamp_min(1.0e-6)
        if image.shape[-2:] != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(
                f"{image_path}: expected 1024x1024 RGB image, got {image.shape}"
            )
        if labels.shape != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(
                f"{mask_path}: expected 1024x1024 mask, got {labels.shape}"
            )

        if self.augment:
            if soft_probabilities is not None:
                raise RuntimeError(
                    "Soft pseudo probabilities require augment=False so teacher "
                    "and student coordinates remain aligned"
                )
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
            if (
                self.rare_aware_crop
                and random.random() < self.rare_crop_probability
            ):
                image, labels = _rare_focused_crop(
                    image,
                    labels,
                    class_ids=(8,),
                )

        image, labels = _resize_to_square(
            image=image,
            labels=labels,
            side=SOURCE_SIZE,
            training=self.augment,
            scale_range=self.scale_range,
        )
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
        if soft_probabilities is not None:
            soft_probabilities = F.interpolate(
                soft_probabilities[None],
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )[0]
            soft_probabilities = soft_probabilities / soft_probabilities.sum(
                dim=0,
                keepdim=True,
            ).clamp_min(1.0e-6)
        image = (image - 0.5) / 0.5
        return _make_sample(
            image=image,
            labels=labels,
            prompts=self.prompts,
            index=index,
            name=entry["name"],
            metric_labels=None,
            supervised_classes=torch.ones(8, dtype=torch.bool),
            soft_probabilities=soft_probabilities,
            loss_weight=float(entry.get("loss_weight", 1.0)),
            source="pseudo",
        )


class LoveDASemanticDataset(torch.utils.data.Dataset):
    """Read confusion-rich LoveDA Train samples without extracting the archive."""

    def __init__(
        self,
        train_zip: Path,
        manifest: Path,
        prompts: dict[int, str],
        augment: bool = True,
        augmentation_profile: str = "domain",
        scale_range: tuple[float, float] = (0.90, 1.25),
        rare_aware_crop: bool = False,
        rare_crop_probability: float = 0.35,
        seed: int = 42,
    ) -> None:
        if not train_zip.is_file():
            raise FileNotFoundError(train_zip)
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        raw_manifest = json.loads(manifest.read_text(encoding="utf-8"))
        entries = raw_manifest.get("entries", raw_manifest)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Invalid LoveDA manifest: {manifest}")
        self.entries = list(entries)
        random.Random(seed).shuffle(self.entries)
        self.train_zip = train_zip
        self.prompts = prompts
        self.augmentation_profile = augmentation_profile if augment else "none"
        self.augment = augment
        self.scale_range = scale_range
        self.rare_aware_crop = rare_aware_crop
        self.rare_crop_probability = rare_crop_probability
        self._archive: ZipFile | None = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        return state

    def _get_archive(self) -> ZipFile:
        if self._archive is None:
            self._archive = ZipFile(self.train_zip)
        return self._archive

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> AICSample:
        entry = self.entries[index]
        archive = self._get_archive()
        image = TF.to_tensor(
            PILImage.open(
                io.BytesIO(archive.read(entry["image_member"]))
            ).convert("RGB")
        )
        labels = torch.from_numpy(
            np.asarray(
                PILImage.open(
                    io.BytesIO(archive.read(entry["mask_member"]))
                ).convert("L"),
                dtype=np.uint8,
            ).copy()
        ).to(torch.long)
        if image.shape[-2:] != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(
                f"{entry['image_member']}: expected 1024x1024 RGB, "
                f"got {image.shape}"
            )
        if labels.shape != (SOURCE_SIZE, SOURCE_SIZE):
            raise ValueError(
                f"{entry['mask_member']}: expected 1024x1024 mask, "
                f"got {labels.shape}"
            )
        if int(labels.min()) < 0 or int(labels.max()) > 7:
            raise ValueError(
                f"{entry['mask_member']}: LoveDA IDs must be in 0..7"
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
            if (
                self.rare_aware_crop
                and random.random() < self.rare_crop_probability
            ):
                image, labels = _rare_focused_crop(
                    image,
                    labels,
                    class_ids=(6, 7),
                )

        image, labels = _resize_to_square(
            image=image,
            labels=labels,
            side=SOURCE_SIZE,
            training=self.augment,
            scale_range=self.scale_range,
        )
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
        labels = torch.where(
            (labels == 1) | (labels == 6) | (labels == 7),
            labels,
            torch.zeros_like(labels),
        )
        image = (image - 0.5) / 0.5
        supervised_classes = torch.zeros(8, dtype=torch.bool)
        supervised_classes[[0, 5, 6]] = True
        return _make_sample(
            image=image,
            labels=labels,
            prompts=self.prompts,
            index=index,
            name=f"loveda:{entry['image_member']}",
            metric_labels=None,
            supervised_classes=supervised_classes,
            source="loveda",
        )


class SupplementedSemanticDataset(torch.utils.data.Dataset):
    """Append a fixed auxiliary slot count while preserving source mass."""

    def __init__(
        self,
        base: torch.utils.data.Dataset,
        auxiliary: torch.utils.data.Dataset,
        auxiliary_count: int,
        auxiliary_loss_weight: float,
        auxiliary_source: str,
        auxiliary_supervised_classes: torch.Tensor,
        seed: int = 42,
    ) -> None:
        if auxiliary_count < 1:
            raise ValueError("auxiliary_count must be positive")
        if len(auxiliary) < 1:
            raise ValueError("auxiliary dataset must be non-empty")
        self.base = base
        self.auxiliary = auxiliary
        self.auxiliary_count = auxiliary_count
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.auxiliary_source = auxiliary_source
        if auxiliary_supervised_classes.shape != (8,):
            raise ValueError(
                "auxiliary_supervised_classes must contain eight values"
            )
        self.auxiliary_supervised_classes = (
            auxiliary_supervised_classes.to(dtype=torch.bool).clone()
        )
        generator = torch.Generator().manual_seed(seed)
        self.auxiliary_indices = torch.randperm(
            len(auxiliary),
            generator=generator,
        ).tolist()

    def __len__(self) -> int:
        return len(self.base) + self.auxiliary_count

    def __getitem__(self, index: int) -> AICSample:
        if index < len(self.base):
            return self.base[index]
        auxiliary_offset = index - len(self.base)
        auxiliary_index = self.auxiliary_indices[
            auxiliary_offset % len(self.auxiliary_indices)
        ]
        sample = self.auxiliary[auxiliary_index]
        supervised_classes = self.auxiliary_supervised_classes
        label_available = torch.zeros(9, dtype=torch.bool)
        label_available[1:] = supervised_classes
        labels = torch.where(
            label_available[sample.labels],
            sample.labels,
            torch.zeros_like(sample.labels),
        )
        restricted_queries = [
            replace(
                query,
                semantic_target=(labels == class_id),
            )
            for query, class_id in zip(
                sample.datapoint.find_queries,
                FOREGROUND_CLASS_IDS,
            )
        ]
        datapoint = replace(
            sample.datapoint,
            find_queries=restricted_queries,
        )
        return replace(
            sample,
            datapoint=datapoint,
            labels=labels,
            supervised_classes=supervised_classes,
            loss_weight=sample.loss_weight * self.auxiliary_loss_weight,
            source=self.auxiliary_source,
            name=f"{self.auxiliary_source}:{sample.name}",
        )

    def rare_sample_weights(self) -> torch.Tensor:
        base_weights = self.base.rare_sample_weights().to(torch.float64)
        base_mass = len(self.base) / len(self)
        base_weights = base_weights / base_weights.sum() * base_mass
        auxiliary_mass = 1.0 - base_mass
        auxiliary_weights = torch.full(
            (self.auxiliary_count,),
            auxiliary_mass / self.auxiliary_count,
            dtype=torch.float64,
        )
        return torch.cat([base_weights, auxiliary_weights])


def aic_collate(samples: list[AICSample]):
    if not samples:
        raise ValueError("Cannot collate an empty AIC batch")
    result = collate_fn_api(
        [sample.datapoint for sample in samples],
        dict_key="aic",
        with_seg_masks=False,
    )
    batch = result["aic"]
    batch.aic_labels = torch.stack([sample.labels for sample in samples], dim=0)
    metric_labels = [sample.metric_labels for sample in samples]
    batch.aic_metric_labels = (
        torch.stack(metric_labels, dim=0)
        if all(label is not None for label in metric_labels)
        else None
    )
    soft_probabilities = [sample.soft_probabilities for sample in samples]
    batch.aic_soft_probabilities = (
        torch.stack(soft_probabilities, dim=0)
        if all(values is not None for values in soft_probabilities)
        else None
    )
    batch.aic_class_ids = torch.tensor(
        FOREGROUND_CLASS_IDS,
        dtype=torch.long,
    )
    batch.aic_names = [sample.name for sample in samples]
    batch.aic_supervised_classes = torch.stack(
        [sample.supervised_classes for sample in samples],
        dim=0,
    )
    batch.aic_loss_weights = torch.tensor(
        [sample.loss_weight for sample in samples],
        dtype=torch.float32,
    )
    batch.aic_sources = [sample.source for sample in samples]
    return batch
