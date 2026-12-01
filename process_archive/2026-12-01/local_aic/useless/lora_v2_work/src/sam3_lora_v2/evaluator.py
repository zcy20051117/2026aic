"""Fold0 official-style eight-class AIC metrics."""
import torch
import torch.nn.functional as F


def scores_to_official_ids(scores: torch.Tensor, original_size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(scores[None].float(), size=original_size, mode="bilinear", align_corners=False)[0].argmax(0).to(torch.uint8).add(1)


class AICMetricsAccumulator:
    def __init__(self): self.confusion = torch.zeros((8, 8), dtype=torch.int64)
    def update(self, prediction: torch.Tensor, ground_truth: torch.Tensor) -> None:
        valid = ground_truth.ne(0); truth = ground_truth[valid].long().sub(1); pred = prediction[valid].long().sub(1)
        self.confusion += torch.bincount(truth * 8 + pred, minlength=64).reshape(8, 8)
    def summary(self):
        tp = self.confusion.diag().float(); den = self.confusion.sum(0).float()+self.confusion.sum(1).float()-tp
        iou = torch.where(den > 0, tp / den, torch.nan); count = int(self.confusion.sum())
        return {'confusion_matrix': self.confusion.clone(), 'per_class_iou': iou, 'miou': float(torch.nanmean(iou)), 'pixel_accuracy': float(tp.sum()/count) if count else float('nan'), 'evaluated_pixels': count}
