from __future__ import annotations

import argparse
import json
from pathlib import Path

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.checkpoint import load_initialization_checkpoint
from aic_dino_m2f.engine.validate import validate_fold0
from aic_dino_m2f.runtime import build_training_runtime


BASELINE_BEST = Path(
    "/root/autodl-tmp/aic/code3/baseline_v1/outputs/"
    "dinov3_vitl16_m2f_frozen_baseline_v1/checkpoints/best.pth"
)
BASELINE_METRICS = BASELINE_BEST.parent.parent / "best_metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify epoch-34 initialization on full Fold0")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_and_validate_config(args.config)
    runtime = build_training_runtime(config)
    payload = load_initialization_checkpoint(
        BASELINE_BEST,
        model=runtime["model"],
        expected_metadata=runtime["checkpoint_metadata"],
    )
    runtime["scheduler"].set_step_count(int(payload["global_step"]))
    metrics, _ = validate_fold0(
        model=runtime["model"],
        criterion=runtime["criterion"],
        loader=runtime["val_loader"],
        device=runtime["device"],
        expected_samples=1399,
        query_chunk=int(config["validation"]["query_chunk"]),
        description="verify epoch 34 Fold0",
        loss_seed=int(config["validation"]["loss_seed"]),
    )
    expected = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
    comparisons = [("miou", float(expected["miou"]), float(metrics["miou"]))]
    comparisons.extend(
        (
            f"iou_{name}",
            float(expected["per_class_iou_by_name"][name]),
            float(metrics["per_class_iou_by_name"][name]),
        )
        for name in expected["per_class_iou_by_name"]
    )
    mismatches = [
        {"metric": name, "expected": expected_value, "actual": actual_value}
        for name, expected_value, actual_value in comparisons
        if abs(expected_value - actual_value) > 1.0e-4
    ]
    if mismatches:
        raise RuntimeError(f"Initialization metric mismatch: {mismatches}")
    report = {
        "status": "passed",
        "checkpoint_epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "learning_rate": runtime["scheduler"].get_last_lr()[0],
        "metrics": {
            key: value.tolist() if hasattr(value, "tolist") else value
            for key, value in metrics.items()
        },
    }
    output = Path(config["project_root"]) / "artifacts" / "initialization_verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
