from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from common.labels import OFFICIAL_NAMES


BARREN_ID = 5
BARREN_INDEX = BARREN_ID - 1
AREA_BIN_LABELS = ["(0,1%]", "(1%,5%]", "(5%,20%]", "(20%,50%]", "(50%,100%]"]
AREA_BIN_EDGES = (0.0, 0.01, 0.05, 0.20, 0.50, 1.0)


def safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _validate_masks(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gt = np.asarray(gt, dtype=np.uint8)
    pred = np.asarray(pred, dtype=np.uint8)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: GT {gt.shape}, prediction {pred.shape}")
    if gt.ndim != 2:
        raise ValueError(f"Expected 2D masks, got {gt.ndim} dimensions")
    if gt.size and (int(gt.min()) < 0 or int(gt.max()) > 8):
        raise ValueError(f"Illegal official GT IDs: {np.unique(gt).tolist()}")
    valid = gt != 0
    if np.any((pred[valid] < 1) | (pred[valid] > 8)):
        raise ValueError(f"Illegal effective prediction IDs: {np.unique(pred[valid]).tolist()}")
    return gt, pred, valid


def _dominant_name(values: np.ndarray) -> str:
    if values.size == 0:
        return ""
    counts = np.bincount(values.astype(np.int64), minlength=9)
    counts[0] = 0
    counts[BARREN_ID] = 0
    maximum = int(counts.max())
    if maximum == 0:
        return ""
    class_id = int(np.flatnonzero(counts == maximum)[0])
    return OFFICIAL_NAMES[class_id]


def per_image_record(filename: str, gt_official: np.ndarray, pred_official: np.ndarray) -> dict[str, object]:
    gt, pred, valid = _validate_masks(gt_official, pred_official)
    gt_barren = valid & (gt == BARREN_ID)
    pred_barren = valid & (pred == BARREN_ID)
    tp = int(np.count_nonzero(gt_barren & pred_barren))
    fp = int(np.count_nonzero(~gt_barren & pred_barren))
    fn = int(np.count_nonzero(gt_barren & ~pred_barren))
    valid_pixels = int(np.count_nonzero(valid))
    gt_pixels = int(np.count_nonzero(gt_barren))
    pred_pixels = int(np.count_nonzero(pred_barren))
    return {
        "filename": filename,
        "valid_pixels": valid_pixels,
        "gt_barren_pixels": gt_pixels,
        "gt_barren_ratio": safe_divide(gt_pixels, valid_pixels),
        "pred_barren_pixels": pred_pixels,
        "pred_barren_ratio": safe_divide(pred_pixels, valid_pixels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "iou": safe_divide(tp, tp + fp + fn),
        "has_gt_barren": bool(gt_pixels),
        "has_pred_barren": bool(pred_pixels),
        "dominant_barren_missed_as": _dominant_name(pred[gt_barren & (pred != BARREN_ID)]),
        "dominant_false_barren_from": _dominant_name(gt[pred_barren & (gt != BARREN_ID)]),
    }


def barren_confusion_tables(cm: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cm = np.asarray(cm, dtype=np.int64)
    if cm.shape != (8, 8) or np.any(cm < 0):
        raise ValueError("Confusion matrix must be a nonnegative 8x8 matrix")
    row_total = int(cm[BARREN_INDEX, :].sum())
    col_total = int(cm[:, BARREN_INDEX].sum())
    gt_rows = [
        {
            "predicted_class_id": class_id,
            "predicted_class_name": OFFICIAL_NAMES[class_id],
            "pixel_count": int(cm[BARREN_INDEX, class_id - 1]),
            "share_of_true_barren": safe_divide(cm[BARREN_INDEX, class_id - 1], row_total),
        }
        for class_id in range(1, 9)
    ]
    pred_rows = [
        {
            "true_class_id": class_id,
            "true_class_name": OFFICIAL_NAMES[class_id],
            "pixel_count": int(cm[class_id - 1, BARREN_INDEX]),
            "share_of_predicted_barren": safe_divide(cm[class_id - 1, BARREN_INDEX], col_total),
        }
        for class_id in range(1, 9)
    ]
    pairs: list[dict[str, object]] = []
    for class_id in range(1, 9):
        if class_id == BARREN_ID:
            continue
        missed = int(cm[BARREN_INDEX, class_id - 1])
        false = int(cm[class_id - 1, BARREN_INDEX])
        pairs.append({
            "direction": "Barren_to_other",
            "source_class_id": BARREN_ID,
            "source_class": "Barren",
            "target_class_id": class_id,
            "target_class": OFFICIAL_NAMES[class_id],
            "pixel_count": missed,
            "share_of_source_class": safe_divide(missed, row_total),
            "share_of_target_prediction": safe_divide(missed, int(cm[:, class_id - 1].sum())),
        })
        pairs.append({
            "direction": "other_to_Barren",
            "source_class_id": class_id,
            "source_class": OFFICIAL_NAMES[class_id],
            "target_class_id": BARREN_ID,
            "target_class": "Barren",
            "pixel_count": false,
            "share_of_source_class": safe_divide(false, int(cm[class_id - 1, :].sum())),
            "share_of_target_prediction": safe_divide(false, col_total),
        })
    pair_df = pd.DataFrame(pairs).sort_values(
        ["pixel_count", "direction", "source_class_id", "target_class_id"],
        ascending=[False, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    return pd.DataFrame(gt_rows), pd.DataFrame(pred_rows), pair_df


def assign_area_bin(ratio: float) -> str:
    ratio = float(ratio)
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"GT Barren ratio must be in (0, 1], got {ratio}")
    for upper, label in zip(AREA_BIN_EDGES[1:], AREA_BIN_LABELS):
        if ratio <= upper:
            return label
    raise AssertionError("Unreachable area bin")


def area_bin_statistics(rows: pd.DataFrame) -> pd.DataFrame:
    present = rows.loc[rows["gt_barren_ratio"] > 0].copy()
    if not present.empty:
        present["area_bin"] = present["gt_barren_ratio"].map(assign_area_bin)
    output: list[dict[str, object]] = []
    for label in AREA_BIN_LABELS:
        group = present.loc[present.get("area_bin", pd.Series(dtype=str)) == label]
        tp = int(group["tp"].sum()) if not group.empty else 0
        fp = int(group["fp"].sum()) if not group.empty else 0
        fn = int(group["fn"].sum()) if not group.empty else 0
        output.append({
            "area_bin": label,
            "image_count": int(len(group)),
            "mean_iou": float(group["iou"].mean()) if not group.empty else 0.0,
            "median_iou": float(group["iou"].median()) if not group.empty else 0.0,
            "mean_precision": float(group["precision"].mean()) if not group.empty else 0.0,
            "mean_recall": float(group["recall"].mean()) if not group.empty else 0.0,
            "total_tp": tp,
            "total_fp": fp,
            "total_fn": fn,
            "pixel_weighted_precision": safe_divide(tp, tp + fp),
            "pixel_weighted_recall": safe_divide(tp, tp + fn),
            "pixel_weighted_iou": safe_divide(tp, tp + fp + fn),
        })
    return pd.DataFrame(output)


def _top_names(rows: pd.DataFrame, count: int, sort_columns: list[str], ascending: list[bool]) -> list[str]:
    return rows.sort_values(sort_columns + ["filename"], ascending=ascending + [True], kind="stable").head(count)["filename"].tolist()


def select_review_groups(
    rows: pd.DataFrame,
    worst_n: int = 50,
    fn_n: int = 50,
    fp_n: int = 50,
    best_n: int = 25,
) -> tuple[pd.DataFrame, Mapping[str, list[str]]]:
    with_gt = rows.loc[rows["has_gt_barren"].astype(bool)]
    groups = {
        "worst_iou": _top_names(with_gt, worst_n, ["iou"], [True]),
        "highest_fn": _top_names(with_gt, fn_n, ["fn"], [False]),
        "highest_fp": _top_names(rows, fp_n, ["fp"], [False]),
        "best_iou": _top_names(with_gt, best_n, ["iou"], [False]),
    }
    membership = {name for names in groups.values() for name in names}
    selected = rows.loc[rows["filename"].isin(membership)].copy().sort_values("filename", kind="stable").reset_index(drop=True)
    for group_name, names in groups.items():
        selected[f"is_{group_name}"] = selected["filename"].isin(names)
    selected["source_group"] = selected["filename"].map(
        lambda name: "|".join(group_name for group_name, names in groups.items() if name in names)
    )
    return selected, groups
