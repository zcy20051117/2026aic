"""Independent acceptance checks for the completed batched Fold0 run."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("/root/autodl-tmp/aic")
ZERO = ROOT / "code2/zero"
OUTPUT = ZERO / "outputs/sam3_zero_v1_batched/formal"
PREDICTIONS = OUTPUT / "predictions"
VAL_LIST = ROOT / "splits/v1/val.txt"
MASKS = ROOT / "train/masks"
CHECKPOINT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"
RUN_CONFIG = ZERO / "configs/sam3_zero_v1_batched.yaml"
EXPECTED_CHECKPOINT_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
PROMPTS = np.asarray(
    ["background", "building", "road", "water", "barren land", "vegetation", "agricultural land", "vehicle"]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    sys.path.insert(0, str(ROOT / "code"))
    from common.metrics import confusion_from_official, metrics_from_confusion

    names = [line.strip() for line in VAL_LIST.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != 1399 or len(names) != len(set(names)):
        raise AssertionError(f"Invalid Fold0 list: {len(names)}")
    prediction_files = sorted(path.name for path in PREDICTIONS.glob("*.png"))
    if prediction_files != sorted(names):
        raise AssertionError("Prediction filenames do not exactly match Fold0")

    cm = np.zeros((8, 8), dtype=np.int64)
    observed_ids: set[int] = set()
    for name in names:
        with Image.open(PREDICTIONS / name) as opened:
            if opened.mode != "L" or opened.size != (1024, 1024):
                raise AssertionError(f"Invalid prediction image format: {name} {opened.mode} {opened.size}")
            prediction = np.asarray(opened)
        if prediction.dtype != np.uint8:
            raise AssertionError(f"Invalid prediction dtype: {name} {prediction.dtype}")
        unique = set(int(value) for value in np.unique(prediction))
        if not unique.issubset(set(range(1, 9))):
            raise AssertionError(f"Invalid IDs in {name}: {sorted(unique)}")
        observed_ids.update(unique)
        with Image.open(MASKS / name) as opened:
            gt = np.asarray(opened, dtype=np.uint8)
        cm += confusion_from_official(gt, prediction)

    summary = json.loads((OUTPUT / "metrics/official_summary.json").read_text(encoding="utf-8"))
    saved_cm = np.asarray(summary["confusion_matrix"], dtype=np.int64)
    if not np.array_equal(cm, saved_cm):
        raise AssertionError("Independent confusion matrix differs from saved result")
    recalculated = metrics_from_confusion(cm)
    for key in ("miou", "pixel_accuracy"):
        if abs(float(recalculated[key]) - float(summary[key])) > 1e-12:
            raise AssertionError(f"Metric mismatch for {key}")
        if not np.isfinite(float(summary[key])):
            raise AssertionError(f"Non-finite metric: {key}")
    if len(summary["per_class_iou"]) != 8 or not all(np.isfinite(list(summary["per_class_iou"].values()))):
        raise AssertionError("Missing or non-finite per-class IoUs")

    with (OUTPUT / "metrics/per_image_metrics.csv").open(encoding="utf-8", newline="") as stream:
        per_image_rows = list(csv.DictReader(stream))
    if len(per_image_rows) != 1399:
        raise AssertionError(f"Expected 1399 per-image rows, got {len(per_image_rows)}")

    score_files = sorted((OUTPUT / "score_maps_samples").glob("*.npz"))
    visualization_files = sorted((OUTPUT / "visualizations").glob("*.png"))
    if len(score_files) != 32 or len(visualization_files) != 32:
        raise AssertionError(f"Expected 32 score maps and visualizations, got {len(score_files)}, {len(visualization_files)}")
    for path in score_files:
        with np.load(path) as payload:
            scores = payload["score_maps"]
            if scores.shape != (8, 1024, 1024) or scores.dtype != np.float16 or not np.isfinite(scores).all():
                raise AssertionError(f"Invalid score-map sample: {path.name}")
            if not np.array_equal(payload["prompts"], PROMPTS):
                raise AssertionError(f"Prompt order mismatch: {path.name}")

    manifest = json.loads((OUTPUT / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["processed_images"] != 1399 or manifest["failed_images"] != 0:
        raise AssertionError("Manifest completion counts are invalid")
    if manifest["runtime_sha"] != sha256(RUN_CONFIG):
        raise AssertionError("Runtime config SHA mismatch")
    if sha256(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA or not manifest["weights_unchanged"]:
        raise AssertionError("Checkpoint verification failed")
    for flag in ("training_executed", "fine_tuning_executed", "backward_executed", "test1_full_inference_executed", "submission_generated"):
        if manifest[flag]:
            raise AssertionError(f"Forbidden action flag is true: {flag}")

    required = [
        OUTPUT / "runtime_stats.json",
        OUTPUT / "metrics/confusion_matrix.csv",
        OUTPUT / "metrics/confusion_matrix.png",
        OUTPUT / "metrics/per_class_iou.csv",
        OUTPUT / "metrics/yolo_comparison.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise AssertionError(f"Missing required artifacts: {missing}")

    report = {
        "status": "PASS",
        "validation_images": len(names),
        "predictions": len(prediction_files),
        "prediction_ids_observed": sorted(observed_ids),
        "valid_pixels": int(cm.sum()),
        "score_map_samples": len(score_files),
        "visualizations": len(visualization_files),
        "miou": float(summary["miou"]),
        "pixel_accuracy": float(summary["pixel_accuracy"]),
        "checkpoint_sha_verified": True,
        "confusion_matrix_independently_matched": True,
    }
    (OUTPUT / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
