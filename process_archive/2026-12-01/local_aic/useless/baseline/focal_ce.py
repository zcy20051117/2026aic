"""Multiclass softmax focal cross-entropy for MMSeg 0.x segmentation heads."""

import torch
from torch import nn
from torch.nn import functional as F


class FocalCrossEntropyLoss(nn.Module):
    loss_name = "loss_focal_ce"

    def __init__(self, gamma=2.0, class_weight=None, loss_weight=1.0):
        super().__init__()
        if gamma < 0 or loss_weight < 0:
            raise ValueError("gamma and loss_weight must be nonnegative")
        self.gamma = float(gamma)
        self.loss_weight = float(loss_weight)
        weights = class_weight if class_weight is not None else [1.0] * 8
        self.register_buffer("class_weight", torch.tensor(weights, dtype=torch.float32),
                             persistent=False)

    def forward(self, logits, target, weight=None, ignore_index=255):
        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError("target shape must match logits spatial dimensions")
        valid = target != ignore_index
        if not bool(valid.any()):
            return logits.sum() * 0.0
        if bool(((target[valid] < 0) | (target[valid] >= logits.shape[1])).any()):
            raise ValueError("target contains a class outside model output channels")
        safe_target = target.masked_fill(~valid, 0).long()
        log_probability = F.log_softmax(logits.float(), dim=1)
        log_pt = log_probability.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal = -((1.0 - pt) ** self.gamma) * log_pt
        focal = focal * self.class_weight[safe_target] * valid
        if weight is not None:
            focal = focal * weight
        return self.loss_weight * focal.sum() / valid.sum()
