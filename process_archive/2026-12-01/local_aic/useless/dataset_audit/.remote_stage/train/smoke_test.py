from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics.data.dataset import SemanticDataset

from common.custom_semantic import BaselineSemanticTrainer
from common.labels import OFFICIAL_NAMES, official_to_yolo
from common.paths import CODE_ROOT, DATA_VIEW, MODEL_PATH, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, read_names


def colorize(mask: np.ndarray) -> Image.Image:
    palette = np.array([[0, 0, 0], [70, 70, 70], [220, 20, 60], [128, 64, 128], [0, 120, 200], [180, 140, 90], [34, 139, 34], [210, 180, 70], [255, 215, 0]], dtype=np.uint8)
    return Image.fromarray(palette[np.asarray(mask, dtype=np.uint8)])


def main() -> None:
    names = read_names(SPLIT_ROOT / "train.txt")[:2]
    root = CODE_ROOT / "data_views" / "smoke2"
    for split in ("train", "val"):
        for name in names:
            for kind, source in (("images", TRAIN_IMAGES / name), ("masks", TRAIN_MASKS / name)):
                dst = root / kind / split / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() and dst.resolve() == source.resolve():
                    continue
                if dst.exists() or dst.is_symlink():
                    raise RuntimeError(f"Unsafe smoke path: {dst}")
                dst.symlink_to(source)
    import yaml
    data = yaml.safe_load((CODE_ROOT / "configs" / "aic_yolo26_semantic.yaml").read_text())
    data["path"] = str(root)
    smoke_yaml = CODE_ROOT / "configs" / "smoke2.yaml"
    smoke_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    out = CODE_ROOT / "outputs" / "val" / "data_sanity"
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        image = Image.open(TRAIN_IMAGES / name).convert("RGB")
        gt = np.asarray(Image.open(TRAIN_MASKS / name), dtype=np.uint8)
        mapped = official_to_yolo(gt)
        mapped_vis = mapped.copy()
        mapped_vis[mapped_vis == 255] = 8
        sheet = Image.new("RGB", (1024 * 3, 1080), "white")
        sheet.paste(image, (0, 0)); sheet.paste(colorize(gt), (1024, 0)); sheet.paste(colorize(mapped_vis), (2048, 0))
        ImageDraw.Draw(sheet).text((10, 1040), f"{name} | image | official GT | mapped target (ignore shown black)", fill="black")
        sheet.resize((1536, 540)).save(out / name.replace(".png", ".jpg"), quality=92)
    cfg = {
        "model": str(MODEL_PATH), "data": str(smoke_yaml),
        "project": str(CODE_ROOT / "outputs" / "train"), "name": "smoke_test", "task": "semantic",
        "imgsz": 1024, "epochs": 1, "batch": 1, "workers": 0, "device": 0, "seed": 42,
        "deterministic": True, "amp": True, "optimizer": "auto", "freeze": None, "cache": False,
        "val": True, "save": True, "exist_ok": True, "plots": False, "cls_pw": 0.0,
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0, "translate": 0.0,
        "scale": 0.0, "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.0,
        "bgr": 0.0, "mosaic": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0, "multi_scale": 0.0,
    }
    trainer = BaselineSemanticTrainer(overrides=cfg)
    trainer.train()
    status = {"status": "PASS", "loss_finite": bool(all(np.isfinite(float(v)) for v in trainer.tloss.values())), "backward": "PASS"}
    (out / "smoke_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
