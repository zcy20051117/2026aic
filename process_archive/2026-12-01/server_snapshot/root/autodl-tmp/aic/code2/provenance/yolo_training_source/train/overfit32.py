from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import yaml

from common.custom_semantic import BaselineSemanticTrainer, attach_epoch_logger
from common.paths import CODE_ROOT, MODEL_PATH, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, read_names


def link(link: Path, target: Path):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if link.exists() or link.is_symlink():
        raise RuntimeError(f"Unsafe existing overfit path: {link}")
    link.symlink_to(target)


def main() -> None:
    names = random.Random(42).sample(read_names(SPLIT_ROOT / "train.txt"), 32)
    root = CODE_ROOT / "data_views" / "overfit32"
    for split in ("train", "val"):
        for name in names:
            link(root / "images" / split / name, TRAIN_IMAGES / name)
            link(root / "masks" / split / name, TRAIN_MASKS / name)
    data = yaml.safe_load((CODE_ROOT / "configs" / "aic_yolo26_semantic.yaml").read_text())
    data["path"] = str(root)
    data_path = CODE_ROOT / "configs" / "overfit32.yaml"
    data_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg = yaml.safe_load((CODE_ROOT / "configs" / "yolo26l_sem_baseline_v1.yaml").read_text())
    cfg.update({"data": str(data_path), "project": str(CODE_ROOT / "outputs" / "train"), "name": "overfit32", "epochs": 20, "patience": 0, "batch": 1, "workers": 2, "exist_ok": True, "plots": False})
    trainer = BaselineSemanticTrainer(overrides=cfg)
    trainer.add_callback("on_fit_epoch_end", attach_epoch_logger)
    trainer.train()
    csv_path = CODE_ROOT / "outputs" / "train" / "overfit32" / "epoch_metrics.csv"
    df = pd.read_csv(csv_path)
    finite = bool(df.select_dtypes("number").notna().all().all())
    loss_trend = float(df["train_loss"].tail(3).mean() - df["train_loss"].head(3).mean())
    miou_trend = float(df["miou"].tail(3).mean() - df["miou"].head(3).mean())
    status = {"status": "REVIEW", "mandatory_finite": finite, "loss_tail_minus_head": loss_trend, "miou_tail_minus_head": miou_trend, "note": "Trend and prediction panels are reviewed; no fixed percentage gate."}
    if finite and (loss_trend < 0 or miou_trend > 0):
        status["status"] = "PASS"
    (csv_path.parent / "overfit_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
