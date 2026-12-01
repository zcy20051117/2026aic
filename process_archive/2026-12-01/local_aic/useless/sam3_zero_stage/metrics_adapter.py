"""Thin adapter around the accepted AIC official-style evaluator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np


OFFICIAL_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Vegetation",
    "Agricultural",
    "Vehicle",
)


def load_official_metrics(source_path: Path) -> Any:
    """Load the frozen YOLO evaluator without copying or altering its formula."""
    path = Path(source_path).resolve()
    code_root = str(path.parent.parent)
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    spec = importlib.util.spec_from_file_location("aic_official_metrics", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import evaluator at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def per_image_metrics(filename: str, gt: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """Compute display-only image metrics; global score remains evaluator CM-based."""
    truth = np.asarray(gt, dtype=np.uint8)
    predicted = np.asarray(prediction, dtype=np.uint8)
    if truth.shape != predicted.shape:
        raise ValueError(f"Shape mismatch: GT {truth.shape}, prediction {predicted.shape}")
    valid = truth != 0
    if np.any((predicted[valid] < 1) | (predicted[valid] > 8)):
        raise ValueError("Prediction IDs must be within 1..8 for valid GT pixels")
    row: dict[str, Any] = {"filename": filename}
    row["pixel_accuracy"] = float((truth[valid] == predicted[valid]).mean()) if valid.any() else float("nan")
    class_ious: list[float] = []
    for official_id, name in enumerate(OFFICIAL_NAMES, start=1):
        class_key = f"{name.lower()}_iou"
        if not np.any(truth == official_id):
            row[class_key] = float("nan")
            continue
        tp = int(np.sum((truth == official_id) & (predicted == official_id)))
        union = int(np.sum((truth == official_id) | ((predicted == official_id) & valid)))
        iou = float(tp / union) if union else float("nan")
        row[class_key] = iou
        class_ious.append(iou)
    row["mean_present_class_iou"] = float(np.mean(class_ious)) if class_ious else float("nan")
    return row
