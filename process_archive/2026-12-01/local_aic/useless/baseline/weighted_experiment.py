"""Small, testable building blocks for the barren-weight continuation."""

from pathlib import Path

import torch


BARREN_CLASS_WEIGHTS = [1, 1, 1, 1, 2, 1, 1, 1]


def finetune_lr_factor(step: int, total_steps: int):
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    return max(0.1, 1.0 - 0.9 * step / total_steps)


def configure_class_weights(model):
    for name in ("decode_head", "auxiliary_head"):
        head = getattr(model, name)
        criterion = head.loss_decode
        if not hasattr(criterion, "class_weight"):
            raise TypeError(f"{name} loss does not support class_weight")
        criterion.class_weight = BARREN_CLASS_WEIGHTS.copy()
    return model


def load_model_only(model, path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("expected a baseline checkpoint containing model weights")
    model.load_state_dict(checkpoint["model"], strict=True)
    return {
        "source_checkpoint": str(path),
        "source_epoch": checkpoint.get("epoch"),
        "source_best_miou": checkpoint.get("best_miou"),
    }


class EarlyStopper:
    def __init__(self, patience: int = 4):
        if patience < 1:
            raise ValueError("patience must be positive")
        self.patience = patience
        self.best = -float("inf")
        self.bad_epochs = 0

    def update(self, miou: float):
        if miou > self.best:
            self.best = miou
            self.bad_epochs = 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience


def barren_precision_recall(metrics):
    matrix = metrics["confusion_matrix"]
    correct = matrix[4][4]
    predicted = sum(row[4] for row in matrix)
    actual = sum(matrix[4])
    return {
        "barren_precision": correct / predicted if predicted else None,
        "barren_recall": correct / actual if actual else None,
    }
