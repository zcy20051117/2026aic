from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from common.paths import TEST1_IMAGES, TEST_OUTPUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=TEST_OUTPUT / "predictions")
    parser.add_argument("--zip", type=Path, default=TEST_OUTPUT / "submission.zip")
    args = parser.parse_args()
    images = sorted(TEST1_IMAGES.glob("*.png"))
    preds = sorted(args.predictions.glob("*.png"))
    if len(images) != 500 or len(preds) != 500 or {p.name for p in images} != {p.name for p in preds}:
        raise RuntimeError("Prediction count or basename set mismatch")
    for p in preds:
        with Image.open(p) as im:
            arr = np.asarray(im)
            if im.mode != "L" or im.size != (1024, 1024) or arr.dtype != np.uint8:
                raise RuntimeError(f"Invalid PNG format: {p.name}, mode={im.mode}, size={im.size}, dtype={arr.dtype}")
            ids = np.unique(arr)
            if ids.min() < 1 or ids.max() > 8:
                raise RuntimeError(f"Invalid IDs in {p.name}: {ids.tolist()}")
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in preds:
            zf.write(p, arcname=p.name)
    print(f"PASS: {len(preds)} predictions; zip={args.zip}")


if __name__ == "__main__":
    main()
