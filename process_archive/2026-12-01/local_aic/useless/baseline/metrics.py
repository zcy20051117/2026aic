"""Streaming, ignore-aware eight-class segmentation metrics."""

import torch


def update_confusion(confusion, prediction, target, ignore_index=255):
    if prediction.shape != target.shape:
        raise ValueError(f"prediction/target shape mismatch: {prediction.shape}, {target.shape}")
    classes = confusion.shape[0]
    valid = target != ignore_index
    predicted = prediction[valid].to(torch.int64).cpu()
    actual = target[valid].to(torch.int64).cpu()
    if actual.numel() and (
        (actual < 0).any() or (actual >= classes).any()
        or (predicted < 0).any() or (predicted >= classes).any()
    ):
        raise ValueError("class ID outside 0..7")
    counts = torch.bincount(actual * classes + predicted, minlength=classes * classes)
    confusion += counts.reshape(classes, classes).to(confusion.dtype)


def summarize_confusion(confusion):
    matrix = confusion.to(torch.float64)
    diagonal = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - diagonal
    per_class = [float(diagonal[i] / union[i]) if union[i] else None for i in range(len(union))]
    present = [value for value in per_class if value is not None]
    total = matrix.sum()
    return {
        "mIoU": sum(present) / len(present) if present else None,
        "pixel_accuracy": float(diagonal.sum() / total) if total else None,
        "per_class_iou": per_class,
        "valid_pixels": int(total),
        "confusion_matrix": confusion.tolist(),
    }
