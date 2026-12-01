from __future__ import annotations

import math
import random
from copy import deepcopy
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import Sampler


DEFAULT_EXPERIMENT_OPTIONS = {
    "loss": {"name": "ce", "dice_weight": 0.0, "lovasz_weight": 0.0},
    "augmentation": {"rotate90_p": 0.0},
    "target_crop": {"enabled": False, "class_name": "Barren", "size": 768,
                    "min_fraction": 0.01, "max_attempts": 5},
    "sampling": {
        "enabled": False,
        "strategy": "weighted_replacement",
        "class_multipliers": {"Barren": 2.5, "Agricultural": 1.5},
        "combined_cap": 3.0,
        "extra_fraction": 0.10,
        "extra_class_shares": {"Barren": 1.0},
        "min_area_fractions": {"Barren": 0.01},
    },
}


def normalize_experiment_options(raw: Mapping | None) -> dict:
    """Validate project-specific options before Ultralytics receives its overrides."""
    raw = dict(raw or {})
    unknown = set(raw) - set(DEFAULT_EXPERIMENT_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown experiment option sections: {sorted(unknown)}")

    options = deepcopy(DEFAULT_EXPERIMENT_OPTIONS)
    for section, values in raw.items():
        if not isinstance(values, Mapping):
            raise TypeError(f"experiment.{section} must be a mapping")
        unknown_values = set(values) - set(options[section])
        if unknown_values:
            raise ValueError(f"Unknown experiment.{section} options: {sorted(unknown_values)}")
        options[section].update(values)

    loss = options["loss"]
    if loss["name"] not in {"ce", "ce_dice", "ce_lovasz"}:
        raise ValueError(f"Unsupported loss name: {loss['name']}")
    for key in ("dice_weight", "lovasz_weight"):
        loss[key] = float(loss[key])
        if loss[key] < 0:
            raise ValueError(f"experiment.loss.{key} must be non-negative")
    if loss["name"] == "ce":
        loss["dice_weight"] = loss["lovasz_weight"] = 0.0
    elif loss["name"] == "ce_dice":
        loss["lovasz_weight"] = 0.0
        if loss["dice_weight"] == 0:
            raise ValueError("ce_dice requires dice_weight > 0")
    elif loss["name"] == "ce_lovasz":
        loss["dice_weight"] = 0.0
        if loss["lovasz_weight"] == 0:
            raise ValueError("ce_lovasz requires lovasz_weight > 0")

    augmentation = options["augmentation"]
    augmentation["rotate90_p"] = float(augmentation["rotate90_p"])
    if not 0 <= augmentation["rotate90_p"] <= 1:
        raise ValueError("experiment.augmentation.rotate90_p must be in [0, 1]")

    sampling = options["sampling"]
    sampling["enabled"] = bool(sampling["enabled"])
    sampling["strategy"] = str(sampling["strategy"])
    if sampling["strategy"] not in {"weighted_replacement", "coverage_extra"}:
        raise ValueError(f"Unsupported sampling strategy: {sampling['strategy']}")
    if not isinstance(sampling["class_multipliers"], Mapping):
        raise TypeError("experiment.sampling.class_multipliers must be a mapping")
    sampling["class_multipliers"] = {
        str(name): float(value) for name, value in sampling["class_multipliers"].items()
    }
    if any(value < 1 for value in sampling["class_multipliers"].values()):
        raise ValueError("sampling class multipliers must be at least 1.0")
    sampling["combined_cap"] = float(sampling["combined_cap"])
    if sampling["combined_cap"] < 1:
        raise ValueError("experiment.sampling.combined_cap must be at least 1.0")
    sampling["extra_fraction"] = float(sampling["extra_fraction"])
    if sampling["extra_fraction"] < 0:
        raise ValueError("experiment.sampling.extra_fraction must be non-negative")
    for key in ("extra_class_shares", "min_area_fractions"):
        if not isinstance(sampling[key], Mapping):
            raise TypeError(f"experiment.sampling.{key} must be a mapping")
        sampling[key] = {str(name): float(value) for name, value in sampling[key].items()}
    if any(value < 0 for value in sampling["extra_class_shares"].values()):
        raise ValueError("sampling extra class shares must be non-negative")
    if any(not 0 <= value <= 1 for value in sampling["min_area_fractions"].values()):
        raise ValueError("sampling minimum area fractions must be in [0, 1]")
    if sampling["enabled"] and sampling["strategy"] == "coverage_extra":
        if sampling["extra_fraction"] <= 0:
            raise ValueError("coverage_extra sampling requires extra_fraction > 0")
        if not any(sampling["extra_class_shares"].values()):
            raise ValueError("coverage_extra sampling requires a positive extra class share")
        missing_thresholds = set(sampling["extra_class_shares"]) - set(sampling["min_area_fractions"])
        if missing_thresholds:
            raise ValueError(f"Missing minimum area fractions for: {sorted(missing_thresholds)}")
    crop = options["target_crop"]
    crop["enabled"] = bool(crop["enabled"])
    crop["size"] = int(crop["size"])
    crop["max_attempts"] = int(crop["max_attempts"])
    crop["min_fraction"] = float(crop["min_fraction"])
    if crop["size"] <= 0 or crop["max_attempts"] <= 0 or not 0 < crop["min_fraction"] <= 1:
        raise ValueError("Invalid target crop size, attempts or minimum fraction")
    if crop["enabled"] and (not sampling["enabled"] or sampling["strategy"] != "coverage_extra"
                            or set(k for k, v in sampling["extra_class_shares"].items() if v > 0)
                            != {crop["class_name"]}):
        raise ValueError("Target crops require coverage_extra with a single matching target class")
    return options


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Gradient of the Lovasz extension with respect to sorted errors."""
    count = gt_sorted.numel()
    if count == 0:
        return gt_sorted
    positives = gt_sorted.sum()
    intersection = positives - gt_sorted.cumsum(0)
    union = positives + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1.0)
    if count > 1:
        jaccard = torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))
    return jaccard


def lovasz_softmax_flat(probabilities: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Multiclass Lovasz-Softmax over valid flattened pixels and present classes."""
    if probabilities.ndim != 2:
        raise ValueError(f"Expected probabilities [P, C], got {tuple(probabilities.shape)}")
    if labels.ndim != 1 or labels.numel() != probabilities.shape[0]:
        raise ValueError("Labels must be flat and match the probability pixel count")
    if labels.numel() == 0:
        return probabilities.sum() * 0.0

    losses = []
    for class_index in range(probabilities.shape[1]):
        foreground = (labels == class_index).to(probabilities.dtype)
        if foreground.sum() == 0:
            continue
        errors = (foreground - probabilities[:, class_index]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, lovasz_grad(foreground_sorted)))
    return torch.stack(losses).mean() if losses else probabilities.sum() * 0.0


def lovasz_softmax_loss(logits: torch.Tensor, masks: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Compute Lovasz-Softmax while excluding Ignore pixels."""
    if logits.ndim != 4 or masks.ndim != 3:
        raise ValueError("Expected logits [B, C, H, W] and masks [B, H, W]")
    if logits.shape[0] != masks.shape[0] or logits.shape[2:] != masks.shape[1:]:
        raise ValueError("Logit and mask shapes do not align")
    valid = masks != ignore_index
    probabilities = torch.softmax(logits.float(), dim=1).permute(0, 2, 3, 1)[valid]
    labels = masks[valid].long()
    return lovasz_softmax_flat(probabilities, labels)


class PairedRandomRotate90:
    """Rotate a square image and its semantic mask by the same multiple of 90 degrees."""

    def __init__(self, probability: float):
        if not 0 <= probability <= 1:
            raise ValueError("probability must be in [0, 1]")
        self.probability = float(probability)

    @staticmethod
    def rotate(labels: dict, quarter_turns: int) -> dict:
        image = labels["img"]
        mask = labels.get("semantic_mask")
        if image.shape[0] != image.shape[1]:
            raise ValueError(f"RandomRotate90 requires square images, got {image.shape[:2]}")
        if mask is not None and mask.shape[:2] != image.shape[:2]:
            raise ValueError("Image and semantic mask shapes do not align before rotation")
        labels["img"] = np.ascontiguousarray(np.rot90(image, quarter_turns))
        if mask is not None:
            labels["semantic_mask"] = np.ascontiguousarray(np.rot90(mask, quarter_turns))
        labels["resized_shape"] = labels["img"].shape[:2]
        return labels

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.probability:
            return labels
        return self.rotate(labels, random.choice((1, 2, 3)))

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(probability={self.probability})"


def image_sampling_weight(
    present_class_names: set[str], class_multipliers: Mapping[str, float], combined_cap: float
) -> float:
    """Combine class multipliers additively above the 1.0 baseline, with a cap."""
    weight = 1.0
    for name, multiplier in class_multipliers.items():
        if name in present_class_names:
            weight += float(multiplier) - 1.0
    return min(weight, float(combined_cap))


def mask_class_fractions(
    mask: np.ndarray, class_indices: Mapping[str, int], ignore_index: int = 255
) -> dict[str, float]:
    """Return per-class fractions over valid semantic pixels."""
    valid_count = int(np.count_nonzero(mask != ignore_index))
    if valid_count == 0:
        return {name: 0.0 for name in class_indices}
    return {
        name: float(np.count_nonzero(mask == class_index) / valid_count)
        for name, class_index in class_indices.items()
    }


def allocate_extra_counts(extra_count: int, class_shares: Mapping[str, float]) -> dict[str, int]:
    """Allocate an exact integer extra-sample budget using largest remainders."""
    positive = {name: float(value) for name, value in class_shares.items() if value > 0}
    if extra_count < 0 or not positive:
        if extra_count == 0:
            return {name: 0 for name in positive}
        raise ValueError("A positive class share is required for a non-zero extra budget")
    total = sum(positive.values())
    raw = {name: extra_count * value / total for name, value in positive.items()}
    allocated = {name: math.floor(value) for name, value in raw.items()}
    remainder = extra_count - sum(allocated.values())
    order = sorted(positive, key=lambda name: (-(raw[name] - allocated[name]), name))
    for name in order[:remainder]:
        allocated[name] += 1
    return allocated


class CoverageExtraSampler(Sampler[int | tuple[int, bool]]):
    """Visit every base image once, then add unique class-targeted samples."""

    def __init__(
        self,
        dataset_size: int,
        class_pools: Mapping[str, list[int]],
        class_shares: Mapping[str, float],
        extra_fraction: float,
        generator: torch.Generator,
        mark_visits: bool = False,
    ):
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        self.dataset_size = int(dataset_size)
        self.class_pools = {
            str(name): sorted({int(index) for index in indices}) for name, indices in class_pools.items()
        }
        if any(index < 0 or index >= self.dataset_size for pool in self.class_pools.values() for index in pool):
            raise ValueError("Class pool contains an out-of-range dataset index")
        self.extra_count = int(math.ceil(self.dataset_size * float(extra_fraction)))
        self.allocations = allocate_extra_counts(self.extra_count, class_shares)
        if sum(self.allocations.values()) != self.extra_count:
            raise RuntimeError("Extra-sample allocations do not match the requested budget")
        missing = set(self.allocations) - set(self.class_pools)
        if missing:
            raise ValueError(f"Missing class pools for: {sorted(missing)}")
        insufficient = {
            name: {"eligible": len(self.class_pools[name]), "required": count}
            for name, count in self.allocations.items()
            if len(self.class_pools[name]) < count
        }
        if insufficient:
            raise ValueError(f"Eligible class pools are smaller than their allocations: {insufficient}")
        if len(set().union(*(set(pool) for pool in self.class_pools.values()))) < self.extra_count:
            raise ValueError("Not enough unique eligible images for the requested extra-sample budget")
        self.pool_membership_counts = {
            index: sum(index in pool for pool in self.class_pools.values())
            for index in set().union(*(set(pool) for pool in self.class_pools.values()))
        }
        self.generator = generator
        self.mark_visits = mark_visits
        self.last_extra_indices: list[int] = []

    def __len__(self) -> int:
        return self.dataset_size + self.extra_count

    def __iter__(self):
        selected: set[int] = set()
        extras: list[int] = []
        class_order = sorted(
            self.allocations,
            key=lambda name: (len(self.class_pools[name]) - self.allocations[name], name),
        )
        for name in class_order:
            pool = self.class_pools[name]
            order = torch.randperm(len(pool), generator=self.generator).tolist()
            candidates = [pool[position] for position in order if pool[position] not in selected]
            candidates.sort(key=self.pool_membership_counts.__getitem__)
            required = self.allocations[name]
            if len(candidates) < required:
                raise RuntimeError(
                    f"Cannot preserve unique {name} allocation: eligible_after_overlap={len(candidates)}, "
                    f"required={required}"
                )
            chosen = candidates[:required]
            selected.update(chosen)
            extras.extend(chosen)
        if len(extras) != self.extra_count:
            raise RuntimeError("Realized extra samples do not match the requested budget")
        self.last_extra_indices = extras.copy()
        base = torch.randperm(self.dataset_size, generator=self.generator).tolist()
        combined = ([(i, False) for i in base] + [(i, True) for i in extras]
                    if self.mark_visits else base + extras)
        order = torch.randperm(len(combined), generator=self.generator).tolist()
        return iter(combined[position] for position in order)
