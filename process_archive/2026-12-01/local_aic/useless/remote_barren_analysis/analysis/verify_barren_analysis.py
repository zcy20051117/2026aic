from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analysis.analyze_barren_errors import (
    BARREN_IOU_TOLERANCE,
    DEFAULT_OUTPUT,
    EXPECTED_BARREN_IOU,
    EXPECTED_COUNT,
    EXPECTED_MODEL_SHA,
    EXPECTED_SPLIT_SHA,
    assert_barren_iou_close,
    sha256_file,
)
from analysis.barren_metrics import AREA_BIN_LABELS, assign_area_bin
from common.paths import SPLIT_ROOT, TRAIN_OUTPUT


def main() -> None:
    root = DEFAULT_OUTPUT
    required = [
        "BARREN_ERROR_ANALYSIS_REPORT.md",
        "barren_summary.json",
        "per_image_barren_metrics.csv",
        "barren_gt_confusion.csv",
        "barren_pred_confusion.csv",
        "barren_confusion_pair_summary.csv",
        "barren_area_bin_statistics.csv",
        "manual_review_priority.csv",
        "barren_visual_statistics.csv",
        "analysis.log",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    assert not missing, f"Missing required files: {missing}"
    summary = json.loads((root / "barren_summary.json").read_text(encoding="utf-8"))
    assert summary["total_val_images"] == EXPECTED_COUNT
    assert summary["validation_count"] == EXPECTED_COUNT
    assert summary["model_sha256"] == EXPECTED_MODEL_SHA == sha256_file(TRAIN_OUTPUT / "weights" / "best.pt")
    assert summary["split_sha256"] == EXPECTED_SPLIT_SHA == sha256_file(SPLIT_ROOT / "fold_assignment.csv")
    assert_barren_iou_close(summary["global_iou"])
    assert abs(summary["barren_iou_abs_difference"] - abs(summary["global_iou"] - EXPECTED_BARREN_IOU)) < 1e-15
    assert summary["barren_iou_acceptance_tolerance"] == BARREN_IOU_TOLERANCE

    rows = pd.read_csv(root / "per_image_barren_metrics.csv")
    assert len(rows) == EXPECTED_COUNT and rows["filename"].is_unique
    assert (rows[["tp", "fp", "fn"]] >= 0).all().all()
    assert int(rows["gt_barren_pixels"].sum()) == summary["total_gt_barren_pixels"]
    assert int(rows["pred_barren_pixels"].sum()) == summary["total_pred_barren_pixels"]
    assert int(rows["tp"].sum()) == summary["global_tp"]
    assert int(rows["fp"].sum()) == summary["global_fp"]
    assert int(rows["fn"].sum()) == summary["global_fn"]
    assert int(rows["has_gt_barren"].sum()) == summary["images_with_gt_barren"]
    assert int(rows["has_pred_barren"].sum()) == summary["images_with_pred_barren"]

    cm = pd.read_csv(root / "official_metrics" / "confusion_matrix.csv", index_col=0).to_numpy(dtype=np.int64)
    assert cm.shape == (8, 8) and np.all(cm >= 0)
    tp = int(cm[4, 4])
    fp = int(cm[:, 4].sum() - tp)
    fn = int(cm[4, :].sum() - tp)
    assert (tp, fp, fn) == (summary["global_tp"], summary["global_fp"], summary["global_fn"])

    gt_conf = pd.read_csv(root / "barren_gt_confusion.csv")
    pred_conf = pd.read_csv(root / "barren_pred_confusion.csv")
    pairs = pd.read_csv(root / "barren_confusion_pair_summary.csv")
    assert int(gt_conf["pixel_count"].sum()) == summary["total_gt_barren_pixels"]
    assert int(pred_conf["pixel_count"].sum()) == summary["total_pred_barren_pixels"]
    assert int(pairs.loc[pairs.direction == "Barren_to_other", "pixel_count"].sum()) == fn
    assert int(pairs.loc[pairs.direction == "other_to_Barren", "pixel_count"].sum()) == fp

    bins = pd.read_csv(root / "barren_area_bin_statistics.csv")
    assert list(bins["area_bin"]) == AREA_BIN_LABELS
    assert int(bins["image_count"].sum()) == summary["images_with_gt_barren"]
    assigned = rows.loc[rows["gt_barren_ratio"] > 0, "gt_barren_ratio"].map(assign_area_bin)
    assert len(assigned) == summary["images_with_gt_barren"] and assigned.notna().all()

    predictions = sorted((root / "predictions_official").glob("*.png"))
    assert len(predictions) == EXPECTED_COUNT
    for prediction in predictions:
        with Image.open(prediction) as image:
            array = np.asarray(image)
        assert array.shape == (1024, 1024)
        assert int(array.min()) >= 1 and int(array.max()) <= 8

    manual = pd.read_csv(root / "manual_review_priority.csv")
    assert manual["filename"].is_unique and len(manual) == summary["unique_review_images"]
    expected_groups = {"worst_iou": 50, "highest_fn": 50, "highest_fp": 50, "best_iou": 25}
    assert summary["review_group_counts"] == expected_groups
    panels = sorted((root / "panels").glob("*.jpg"))
    assert len(panels) == summary["unique_review_images"]
    image_artifacts = list(panels)
    for group, count in expected_groups.items():
        grouped = sorted((root / group).glob("*.jpg"))
        assert len(grouped) == count
        image_artifacts.extend(grouped)
        sheets = sorted((root / "contact_sheets").glob(f"{group}_*.jpg"))
        assert len(sheets) == math.ceil(count / 12)
        image_artifacts.extend(sheets)
    for artifact in image_artifacts:
        with Image.open(artifact) as image:
            image.verify()

    report = (root / "BARREN_ERROR_ANALYSIS_REPORT.md").read_text(encoding="utf-8")
    for heading in ["Baseline Identity", "Global Barren Metrics", "Barren → Other Classes", "Other Classes → Barren", "Area Dependence", "Evidence for Next Training Step", "Evidence Boundary"]:
        assert heading in report
    result = {
        "status": "PASS",
        "validation_images": len(rows),
        "prediction_pngs": len(predictions),
        "global_barren_iou": summary["global_iou"],
        "recorded_barren_iou": EXPECTED_BARREN_IOU,
        "absolute_difference": summary["barren_iou_abs_difference"],
        "review_images": len(panels),
        "verified_image_artifacts": len(image_artifacts),
    }
    (root / "VERIFICATION.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
