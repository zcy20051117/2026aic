from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch
import ultralytics
from PIL import Image

from common.paths import CODE_ROOT, SPLIT_ROOT, TEST1_IMAGES, TRAIN_IMAGES, TRAIN_MASKS, read_names


def listing_digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for root in paths:
        for p in sorted(x for x in root.glob("*.png") if x.is_file()):
            s = p.stat()
            h.update(f"{p.relative_to(root)}\0{s.st_size}\0{s.st_mtime_ns}\n".encode())
    return h.hexdigest()


def main() -> None:
    images = sorted(TRAIN_IMAGES.glob("*.png"))
    masks = sorted(TRAIN_MASKS.glob("*.png"))
    tests = sorted(TEST1_IMAGES.glob("*.png"))
    assert (len(images), len(masks), len(tests)) == (6996, 6996, 500)
    assert {p.name for p in images} == {p.name for p in masks}
    train = read_names(SPLIT_ROOT / "train.txt")
    val = read_names(SPLIT_ROOT / "val.txt")
    assert len(train) == 5597 and len(val) == 1399 and not (set(train) & set(val))
    rng = random.Random(42)
    sample = rng.sample(images, 12)
    sample_rows = []
    for p in sample:
        with Image.open(p) as im, Image.open(TRAIN_MASKS / p.name) as mask:
            ids = np.unique(np.asarray(mask)).tolist()
            assert im.size == (1024, 1024) and im.mode == "RGB"
            assert mask.size == (1024, 1024) and mask.mode == "L" and set(ids) <= set(range(9))
            sample_rows.append({"filename": p.name, "image_mode": im.mode, "mask_mode": mask.mode, "mask_ids": ids})
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    gpu = torch.cuda.get_device_name(0)
    info = {
        "status": "PASS", "os": platform.platform(), "python": sys.version.split()[0],
        "gpu": gpu, "vram_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3,
        "driver": driver, "pytorch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "ultralytics": ultralytics.__version__,
        "numpy": np.__version__, "Pillow": PIL.__version__, "opencv": cv2.__version__,
        "counts": {"train_images": len(images), "train_masks": len(masks), "test1_images": len(tests)},
        "split": {"train": len(train), "val": len(val)}, "samples": sample_rows,
        "official_listing_digest": listing_digest([TRAIN_IMAGES, TRAIN_MASKS, TEST1_IMAGES]),
    }
    (CODE_ROOT / "environment.txt").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (CODE_ROOT / "official_data_manifest.json").write_text(json.dumps({"digest": info["official_listing_digest"]}, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
