"""Official-style AIC 8-class metrics with GT=0 ignored."""

import torch
import torch.nn.functional as F


def scores_to_official_ids(scores: torch.Tensor, original_size: tuple[int, int]) -> torch.Tensor:
    """Resize continuous per-class scores then map argmax 0..7 to official IDs 1..8."""
    if scores.ndim != 3 or scores.shape[0] != 8:
        raise ValueError("scores must be shaped (8,H,W)")
    restored = F.interpolate(
        scores.unsqueeze(0).float(), size=original_size, mode="bilinear", align_corners=False
    ).squeeze(0)
    return restored.argmax(dim=0).to(torch.uint8).add(1)


class AICMetricsAccumulator:
    def __init__(self) -> None:
        self.confusion = torch.zeros((8, 8), dtype=torch.int64)

    def update(self, prediction: torch.Tensor, ground_truth: torch.Tensor) -> None:
        if prediction.shape != ground_truth.shape:
            raise ValueError("prediction and ground truth must have matching shapes")
        if not set(torch.unique(prediction).tolist()) <= set(range(1, 9)):
            raise ValueError("prediction IDs must be in 1..8")
        if not set(torch.unique(ground_truth).tolist()) <= set(range(0, 9)):
            raise ValueError("ground-truth IDs must be in 0..8")
        valid = ground_truth.ne(0)
        truth = ground_truth[valid].to(torch.int64).sub(1)
        pred = prediction[valid].to(torch.int64).sub(1)
        flat = truth * 8 + pred
        self.confusion += torch.bincount(flat, minlength=64).reshape(8, 8)

    def summary(self) -> dict[str, torch.Tensor | float | int]:
        confusion = self.confusion.clone()
        tp = confusion.diag().float()
        denominator = confusion.sum(0).float() + confusion.sum(1).float() - tp
        per_class_iou = torch.where(denominator > 0, tp / denominator, torch.nan)
        evaluated = int(confusion.sum().item())
        accuracy = float(tp.sum().item() / evaluated) if evaluated else float("nan")
        return {
            "confusion_matrix": confusion,
            "per_class_iou": per_class_iou,
            "miou": float(torch.nanmean(per_class_iou).item()),
            "pixel_accuracy": accuracy,
            "evaluated_pixels": evaluated,
        }
