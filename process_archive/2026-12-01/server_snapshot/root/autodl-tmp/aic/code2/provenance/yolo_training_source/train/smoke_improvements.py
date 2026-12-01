from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common.custom_semantic import BaselineSemanticTrainer
from common.paths import CODE_ROOT, MODEL_PATH


def main() -> None:
    data_path = CODE_ROOT / "configs" / "smoke2.yaml"
    if not data_path.exists():
        raise FileNotFoundError("Run `python train/smoke_test.py` once to prepare smoke2.yaml")

    variants = {
        "ce_rotate": {
            "loss": {"name": "ce", "dice_weight": 0.0, "lovasz_weight": 0.0},
            "sampling": {"enabled": False},
        },
        "dice_rotate": {
            "loss": {"name": "ce_dice", "dice_weight": 0.5, "lovasz_weight": 0.0},
            "sampling": {"enabled": False},
        },
        "lovasz_rotate_sampler": {
            "loss": {"name": "ce_lovasz", "dice_weight": 0.0, "lovasz_weight": 0.5},
            "sampling": {
                "enabled": True,
                "class_multipliers": {"Barren": 2.5, "Agricultural": 1.5},
                "combined_cap": 3.0,
            },
        },
    }
    results = {}
    for name, variant in variants.items():
        cfg = {
            "model": str(MODEL_PATH),
            "data": str(data_path),
            "project": str(CODE_ROOT / "outputs" / "train"),
            "name": f"smoke_improvement_{name}",
            "task": "semantic",
            "imgsz": 1024,
            "epochs": 1,
            "patience": 0,
            "batch": 1,
            "workers": 0,
            "device": 0,
            "seed": 42,
            "deterministic": True,
            "amp": True,
            "optimizer": "SGD",
            "lr0": 0.001,
            "freeze": None,
            "cache": False,
            "val": False,
            "save": False,
            "exist_ok": True,
            "plots": False,
            "cls_pw": 0.0,
            "hsv_h": 0.015,
            "hsv_s": 0.2,
            "hsv_v": 0.2,
            "degrees": 0.0,
            "translate": 0.05,
            "scale": 0.15,
            "shear": 0.0,
            "perspective": 0.0,
            "flipud": 0.5,
            "fliplr": 0.5,
            "bgr": 0.0,
            "mosaic": 0.0,
            "mixup": 0.0,
            "cutmix": 0.0,
            "copy_paste": 0.0,
            "multi_scale": 0.0,
        }
        options = {
            "loss": variant["loss"],
            "augmentation": {"rotate90_p": 1.0},
            "sampling": variant["sampling"],
        }
        trainer = BaselineSemanticTrainer(overrides=cfg, experiment_options=options)
        trainer.train()
        finite = all(np.isfinite(float(value)) for value in trainer.tloss.values())
        if not finite:
            raise RuntimeError(f"Non-finite loss in {name}")
        results[name] = {
            "status": "PASS",
            "losses": {key: float(value) for key, value in trainer.tloss.items()},
            "sampling_summary": trainer.sampling_summary,
        }

    output = CODE_ROOT / "outputs" / "val" / "improvement_smoke"
    output.mkdir(parents=True, exist_ok=True)
    payload = {"status": "PASS", "variants": results}
    (output / "smoke_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

