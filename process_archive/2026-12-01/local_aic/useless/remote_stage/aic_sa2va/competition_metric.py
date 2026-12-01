from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .labels import FOREGROUND_IDS, OFFICIAL_NAMES


def _as_numpy(value: object) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


@dataclass
class CompetitionMetric:
    """Eight-class semantic IoU over official IDs 1..8, excluding GT Ignore."""

    confusion: np.ndarray = field(
        default_factory=lambda: np.zeros((8, 8), dtype=np.int64)
    )

    def update(self, prediction: object, ground_truth: object) -> None:
        pred = _as_numpy(prediction)
        target = _as_numpy(ground_truth)
        if pred.shape != target.shape:
            raise ValueError("prediction and ground_truth shapes must match")

        valid = target != 0
        valid_target = target[valid].astype(np.int64, copy=False)
        valid_pred = pred[valid].astype(np.int64, copy=False)
        if valid_target.size and ((valid_target < 1).any() or (valid_target > 8).any()):
            raise ValueError("ground-truth IDs must be in 0..8")
        if valid_pred.size and ((valid_pred < 1).any() or (valid_pred > 8).any()):
            raise ValueError("prediction IDs must be in 1..8 on valid pixels")

        encoded = (valid_target - 1) * 8 + (valid_pred - 1)
        self.confusion += np.bincount(encoded, minlength=64).reshape(8, 8)

    def compute(self) -> dict[str, object]:
        true_positive = np.diag(self.confusion).astype(np.float64)
        union = (
            self.confusion.sum(axis=1)
            + self.confusion.sum(axis=0)
            - true_positive
        ).astype(np.float64)
        iou = np.divide(
            true_positive,
            union,
            out=np.zeros_like(true_positive),
            where=union > 0,
        )
        return {
            "miou": float(iou.mean()),
            "per_class_iou": {
                OFFICIAL_NAMES[class_id]: float(iou[class_id - 1])
                for class_id in range(1, 9)
            },
            "valid_pixels": int(self.confusion.sum()),
            "confusion_matrix": self.confusion.tolist(),
        }


@dataclass
class _PromptCounts:
    intersection: int = 0
    union: int = 0
    absent_queries: int = 0
    hallucinated_absent_queries: int = 0
    absent_valid_pixels: int = 0
    absent_predicted_pixels: int = 0


class PromptDiagnostics:
    """Aggregate binary prompt IoU and absent-query hallucination diagnostics."""

    def __init__(self) -> None:
        self.counts = {class_id: _PromptCounts() for class_id in FOREGROUND_IDS}

    def update(
        self,
        *,
        class_id: int,
        predicted_mask: object,
        target_mask: object,
        valid_mask: object,
    ) -> None:
        if class_id not in self.counts:
            raise ValueError("class_id must be an official foreground ID 2..8")
        predicted = _as_numpy(predicted_mask).astype(bool, copy=False)
        target = _as_numpy(target_mask).astype(bool, copy=False)
        valid = _as_numpy(valid_mask).astype(bool, copy=False)
        if predicted.shape != target.shape or target.shape != valid.shape:
            raise ValueError("predicted, target, and valid masks must have equal shapes")

        predicted = predicted & valid
        target = target & valid
        counts = self.counts[class_id]
        counts.intersection += int(np.logical_and(predicted, target).sum())
        counts.union += int(np.logical_or(predicted, target).sum())

        if not bool(target.any()):
            predicted_pixels = int(predicted.sum())
            counts.absent_queries += 1
            counts.hallucinated_absent_queries += int(predicted_pixels > 0)
            counts.absent_valid_pixels += int(valid.sum())
            counts.absent_predicted_pixels += predicted_pixels

    def compute(self) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for class_id, counts in self.counts.items():
            result[OFFICIAL_NAMES[class_id]] = {
                "binary_iou": (
                    counts.intersection / counts.union if counts.union else 0.0
                ),
                "absent_queries": counts.absent_queries,
                "hallucinated_absent_queries": counts.hallucinated_absent_queries,
                "absent_query_hallucination_rate": (
                    counts.hallucinated_absent_queries / counts.absent_queries
                    if counts.absent_queries
                    else 0.0
                ),
                "absent_pixel_hallucination_rate": (
                    counts.absent_predicted_pixels / counts.absent_valid_pixels
                    if counts.absent_valid_pixels
                    else 0.0
                ),
            }
        return result
