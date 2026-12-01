from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.labels import OFFICIAL_NAMES, yolo_to_official


def confusion_from_official(gt: np.ndarray, pred_official: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt, dtype=np.int64)
    pred = np.asarray(pred_official, dtype=np.int64)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: GT {gt.shape}, prediction {pred.shape}")
    valid = gt != 0
    if np.any((gt[valid] < 1) | (gt[valid] > 8)):
        raise ValueError("GT contains invalid effective IDs")
    if np.any((pred[valid] < 1) | (pred[valid] > 8)):
        raise ValueError("Prediction contains IDs outside 1..8")
    encoded = (gt[valid] - 1) * 8 + (pred[valid] - 1)
    return np.bincount(encoded, minlength=64).reshape(8, 8).astype(np.int64)


def confusion_from_yolo(gt_official: np.ndarray, pred_yolo: np.ndarray) -> np.ndarray:
    return confusion_from_official(gt_official, yolo_to_official(pred_yolo))


def metrics_from_confusion(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(1) + cm.sum(0) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    pixel_accuracy = float(tp.sum() / cm.sum()) if cm.sum() else 0.0
    return {
        "per_class_iou": {OFFICIAL_NAMES[i + 1]: float(iou[i]) for i in range(8)},
        "miou": float(iou.mean()),
        "pixel_accuracy": pixel_accuracy,
        "valid_pixels": int(cm.sum()),
    }


def save_metrics(cm: np.ndarray, output_dir: Path, extra: dict | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = metrics_from_confusion(cm)
    if extra:
        metrics.update(extra)
    names = [OFFICIAL_NAMES[i] for i in range(1, 9)]
    pd.DataFrame(cm, index=names, columns=names).rename_axis("gt\\pred").to_csv(output_dir / "confusion_matrix.csv")
    pd.DataFrame(
        [{"class_id": i, "class_name": OFFICIAL_NAMES[i], "iou": metrics["per_class_iou"][OFFICIAL_NAMES[i]]} for i in range(1, 9)]
    ).to_csv(output_dir / "per_class_iou.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics
