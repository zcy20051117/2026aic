from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common.custom_semantic import BaselineSemanticTrainer
from common.paths import CODE_ROOT, MODEL_PATH, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, read_names


def area_fraction(mask: np.ndarray, official_class_id: int) -> float:
    valid = mask != 0
    return float(np.count_nonzero(mask == official_class_id) / np.count_nonzero(valid)) if valid.any() else 0.0


def select_smoke_names() -> list[str]:
    selected = []
    requirements = ((5, 0.001), (7, 0.01))
    for official_class_id, threshold in requirements:
        for name in read_names(SPLIT_ROOT / "train.txt"):
            if name in selected:
                continue
            mask = np.asarray(Image.open(TRAIN_MASKS / name))
            if area_fraction(mask, official_class_id) >= threshold:
                selected.append(name)
                break
    if len(selected) != 2:
        raise RuntimeError("Could not find distinct Barren and Agricultural smoke images")
    return selected


def ensure_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if link.exists() or link.is_symlink():
        raise RuntimeError(f"Unsafe existing smoke path: {link}")
    link.symlink_to(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices=('ce', 'ce_lovasz'), default='ce_lovasz')
    args = parser.parse_args()
    names = select_smoke_names()
    root = CODE_ROOT / "data_views" / "smoke_sampler_v2"
    for split in ("train", "val"):
        for name in names:
            ensure_link(root / "images" / split / name, TRAIN_IMAGES / name)
            ensure_link(root / "masks" / split / name, TRAIN_MASKS / name)

    data = yaml.safe_load((CODE_ROOT / "configs" / "aic_yolo26_semantic.yaml").read_text(encoding="utf-8"))
    data["path"] = str(root)
    data_path = CODE_ROOT / "configs" / "smoke_sampler_v2.yaml"
    data_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    cfg = {
        "model": str(MODEL_PATH),
        "data": str(data_path),
        "project": str(CODE_ROOT / "outputs" / "train"),
        "name": "smoke_sampler_v2_" + args.loss,
        "task": "semantic",
        "imgsz": 1024,
        "epochs": 1,
        "patience": 0,
        "batch": 2,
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
        "hsv_h": 0.01,
        "hsv_s": 0.12,
        "hsv_v": 0.12,
        "degrees": 0.0,
        "translate": 0.02,
        "scale": 0.08,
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
        "loss": {"name": args.loss, "dice_weight": 0.0, "lovasz_weight": 0.5 if args.loss == 'ce_lovasz' else 0.0},
        "augmentation": {"rotate90_p": 0.5},
        "sampling": {
            "enabled": True,
            "strategy": "coverage_extra",
            "extra_fraction": 0.5,
            "extra_class_shares": {"Barren": 1.0},
            "min_area_fractions": {"Barren": 0.001},
        },
    }
    trainer = BaselineSemanticTrainer(overrides=cfg, experiment_options=options)
    trainer.train()
    finite = all(np.isfinite(float(value)) for value in trainer.tloss.values())
    summary = trainer.sampling_summary or {}
    passed = finite and summary.get("full_base_coverage") is True and summary.get("samples_per_epoch") == 3
    if args.loss == 'ce':
        passed = passed and float(trainer.tloss['lovasz_loss']) == 0.0 and float(trainer.tloss['dice_loss']) == 0.0
    payload = {
        "status": "PASS" if passed else "FAIL",
        "images": names,
        "losses": {key: float(value) for key, value in trainer.tloss.items()},
        "sampling_summary": summary,
    }
    output = CODE_ROOT / "outputs" / "val" / ("sampler_v2_smoke_" + args.loss)
    output.mkdir(parents=True, exist_ok=True)
    (output / "status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not passed:
        raise RuntimeError("Sampler v2 smoke test failed")


if __name__ == "__main__":
    main()
