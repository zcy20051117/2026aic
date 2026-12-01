"""Pure, testable pieces of the v6 agreement-based pseudo-label experiment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def labels_and_confidence(scores: Tensor) -> tuple[Tensor, Tensor]:
    """Return official IDs and quantized normalized Mask2Former semantic scores.

    These scores are confidence proxies, not calibrated probabilities.
    """
    if scores.ndim != 4 or scores.shape[1] != 8:
        raise ValueError("Expected semantic scores [B,8,H,W]")
    values, indices = scores.float().max(dim=1)
    totals = scores.float().sum(dim=1)
    normalized = torch.where(totals > 0, values / totals.clamp_min(1e-12), 0.0)
    return (indices + 1).to(torch.uint8), (normalized.clamp(0, 1) * 255).round().to(torch.uint8)


class PrecisionHistogram:
    """Streaming per-class validation precision by quantized confidence."""

    def __init__(self) -> None:
        self.predicted = np.zeros((8, 256), dtype=np.int64)
        self.correct = np.zeros((8, 256), dtype=np.int64)

    def update(self, labels: np.ndarray, confidence: np.ndarray, truth: np.ndarray) -> None:
        labels = np.asarray(labels)
        confidence = np.asarray(confidence)
        truth = np.asarray(truth)
        if labels.shape != confidence.shape or labels.shape != truth.shape:
            raise ValueError("Predictions, confidences, and truth must have identical shapes")
        if np.any((labels < 1) | (labels > 8)):
            raise ValueError("Predicted labels must be official IDs 1..8")
        for class_id in range(1, 9):
            selected = (labels == class_id) & (truth >= 1) & (truth <= 8)
            levels = confidence[selected].astype(np.int64, copy=False)
            self.predicted[class_id - 1] += np.bincount(levels, minlength=256)
            self.correct[class_id - 1] += np.bincount(
                levels[truth[selected] == class_id], minlength=256
            )

    def thresholds(self, *, target_precision: float, min_pixels: int) -> np.ndarray:
        if not 0 < target_precision <= 1 or min_pixels <= 0:
            raise ValueError("Invalid precision target or minimum pixel count")
        result = np.full(8, 256, dtype=np.uint16)
        for index in range(8):
            total = 0
            correct = 0
            for level in range(255, -1, -1):
                total += int(self.predicted[index, level])
                correct += int(self.correct[index, level])
                if self.predicted[index, level] and total >= min_pixels and correct / total >= target_precision:
                    result[index] = level
        return result


def agreement_mask(
    teacher_labels: np.ndarray,
    confidence: np.ndarray,
    external_labels: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    teacher = np.asarray(teacher_labels)
    external = np.asarray(external_labels)
    confidence = np.asarray(confidence)
    thresholds = np.asarray(thresholds)
    if teacher.shape != external.shape or teacher.shape != confidence.shape:
        raise ValueError("All prediction maps must have identical shapes")
    if thresholds.shape != (8,):
        raise ValueError("Expected one threshold per class")
    if np.any((teacher < 1) | (teacher > 8)) or np.any((external < 1) | (external > 8)):
        raise ValueError("All prediction masks must use official IDs 1..8")
    accepted = (teacher == external) & (confidence.astype(np.uint16) >= thresholds[teacher - 1])
    return np.where(accepted, teacher, 0).astype(np.uint8)


def disjoint_labeled_names(
    train_names: Sequence[str], hard_names: Sequence[str], val_names: Sequence[str]
) -> tuple[list[str], list[str]]:
    train = set(train_names)
    hard = set(hard_names)
    val = set(val_names)
    if train & val or hard & val:
        raise ValueError("Training sources overlap validation")
    return [name for name in train_names if name not in hard], [name for name in hard_names if name in train]


def epoch_source_indices(
    pseudo_count: int, aic_count: int, hard_count: int, *, seed: int, epoch: int
) -> list[int]:
    """One pseudo pass plus 2/7 AIC and 1/7 hard without replacement."""
    if min(pseudo_count, aic_count, hard_count) <= 0:
        raise ValueError("All source pools must be nonempty")
    wanted_aic = round(2 * pseudo_count / 7)
    wanted_hard = round(pseudo_count / 7)
    if wanted_aic > aic_count or wanted_hard > hard_count:
        raise ValueError("Not enough distinct labeled images for 7:2:1 sampling")
    rng = np.random.default_rng(int(seed) + int(epoch))
    selected = list(range(pseudo_count))
    selected += (pseudo_count + rng.permutation(aic_count)[:wanted_aic]).tolist()
    selected += (pseudo_count + aic_count + rng.permutation(hard_count)[:wanted_hard]).tolist()
    rng.shuffle(selected)
    return selected


def smoke_source_indices(pseudo_count: int, aic_count: int, hard_count: int) -> list[int]:
    if min(pseudo_count, aic_count, hard_count) <= 0:
        raise ValueError("Smoke test requires all three training sources")
    return [0, pseudo_count, pseudo_count + aic_count]


def combine_source_losses(
    losses: Mapping[str, tuple[Tensor, int]], *, pseudo_weight: float
) -> Tensor:
    if not 0 < pseudo_weight <= 1 or not losses:
        raise ValueError("Invalid pseudo-label weight or empty loss mapping")
    weighted = []
    denominator = 0.0
    for source, (loss, count) in losses.items():
        if count <= 0:
            raise ValueError("Source count must be positive")
        weight = pseudo_weight if source == "pseudo" else 1.0
        weighted.append(loss * (weight * count))
        denominator += weight * count
    return torch.stack(weighted).sum() / denominator


def validate_external_zip(
    path: Path, expected_names: Sequence[str], *, expected_size: tuple[int, int] = (1024, 1024)
) -> None:
    """Validate a flat official-ID ZIP without extracting or modifying it."""
    with ZipFile(path) as archive:
        actual = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        if len(actual) != len(set(actual)) or sorted(actual) != sorted(expected_names):
            raise ValueError("External ZIP filenames do not match test2 exactly")
        if archive.testzip() is not None:
            raise ValueError("External ZIP contains a corrupt member")
        for name in actual:
            with archive.open(name) as stream, Image.open(stream) as image:
                if image.mode != "L" or image.size != (expected_size[1], expected_size[0]):
                    raise ValueError(f"External mask has invalid mode or size: {name}")
                values = np.unique(np.asarray(image))
                if np.any((values < 1) | (values > 8)):
                    raise ValueError(f"External mask contains invalid classes: {name}")


def _select_batch(value: object, indices: list[int]) -> object:
    if isinstance(value, Tensor):
        return value[indices]
    if isinstance(value, dict):
        return {key: _select_batch(item, indices) for key, item in value.items()}
    if isinstance(value, list):
        return [_select_batch(item, indices) for item in value]
    raise TypeError(f"Unsupported model output type: {type(value).__name__}")


def grouped_criterion_losses(
    outputs: dict[str, object],
    targets: list[dict[str, object]],
    sources: Sequence[str],
    criterion: object,
    *,
    pseudo_weight: float,
) -> tuple[dict[str, Tensor], dict[str, float]]:
    """Compute each source's criterion separately, then weight by sample count."""
    if len(targets) != len(sources):
        raise ValueError("Targets and sources must have identical batch length")
    groups: dict[str, list[int]] = {}
    for index, source in enumerate(sources):
        if source not in ("pseudo", "aic", "hard"):
            raise ValueError(f"Unexpected training source: {source}")
        groups.setdefault(source, []).append(index)
    by_metric: dict[str, dict[str, tuple[Tensor, int]]] = {}
    source_total: dict[str, float] = {}
    for source, indices in groups.items():
        selected_outputs = _select_batch(outputs, indices)
        losses = criterion(selected_outputs, [targets[index] for index in indices])
        source_total[source] = float(losses["loss_total"].detach())
        for metric, value in losses.items():
            by_metric.setdefault(metric, {})[source] = (value, len(indices))
    return (
        {metric: combine_source_losses(values, pseudo_weight=pseudo_weight)
         for metric, values in by_metric.items()},
        source_total,
    )
