"""Main-head Soft Dice term for the AIC barren class only."""

import torch
from torch import nn


class BarrenDiceLoss(nn.Module):
    loss_name = "loss_barren_dice"

    def __init__(self, loss_weight=0.5, smooth=1.0):
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.smooth = float(smooth)

    def forward(self, logits, target, weight=None, ignore_index=255):
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 3 or target.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError("Dice target must match logits spatial dimensions")
        valid = target != ignore_index
        barren = (target == 4) & valid
        positive_images = barren.flatten(1).any(dim=1)
        if not bool(positive_images.any()):
            return logits.sum() * 0.0
        probability = logits.float().softmax(dim=1)[:, 4]
        probability = probability * valid
        truth = barren.to(probability.dtype)
        intersection = (probability * truth).flatten(1).sum(dim=1)
        prediction_mass = probability.flatten(1).sum(dim=1)
        truth_mass = truth.flatten(1).sum(dim=1)
        dice = (2 * intersection + self.smooth) / (
            prediction_mass + truth_mass + self.smooth
        )
        return self.loss_weight * (1 - dice[positive_images]).mean()
