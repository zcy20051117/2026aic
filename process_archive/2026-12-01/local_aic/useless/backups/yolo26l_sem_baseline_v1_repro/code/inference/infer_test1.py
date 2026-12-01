from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

from common.labels import yolo_to_official
from common.paths import TEST1_IMAGES, TEST_OUTPUT, TRAIN_OUTPUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=TRAIN_OUTPUT / "weights" / "best.pt")
    parser.add_argument("--output", type=Path, default=TEST_OUTPUT / "predictions")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Prediction directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(TEST1_IMAGES.glob("*.png"), key=lambda p: p.name)
    if len(paths) != 500:
        raise RuntimeError(f"Expected 500 Test1 images, got {len(paths)}")
    model = YOLO(str(args.model), task="semantic")
    results = model.predict(source=[str(p) for p in paths], imgsz=1024, batch=args.batch, device=args.device, augment=False, verbose=False, stream=True)
    for result, path in tqdm(zip(results, paths), total=500, desc="Test1"):
        if result.semantic_mask is None:
            raise RuntimeError(f"Missing semantic output for {path.name}")
        pred = result.semantic_mask.data.cpu().numpy().astype(np.uint8)
        official = yolo_to_official(pred)
        if official.shape != (1024, 1024):
            raise RuntimeError(f"Unexpected output shape for {path.name}: {official.shape}")
        Image.fromarray(official, mode="L").save(args.output / path.name)


if __name__ == "__main__":
    main()
