"""Plain full-resolution Test2 inference and flat official-label PNG ZIP."""

import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .data import MEAN, STD
from .engine import image_metas
from .model import build_model
from .weighted_experiment import load_model_only


CODE4 = Path("/root/autodl-tmp/aic/code4")
SOURCE = CODE4 / "baseline/outputs/barren_weight2_from_best/best.pth"
TEST2_IMAGES = Path("/root/autodl-tmp/aic/test_2/test_2/images")
OUTPUT = CODE4 / "baseline/outputs/test2_weight2_plain"


def expected_test2_names():
    return tuple(f"test2_{index}.png" for index in range(1, 1301))


def prediction_to_official(prediction):
    prediction = np.asarray(prediction)
    if (prediction.ndim != 2 or not np.issubdtype(prediction.dtype, np.integer)
            or prediction.size == 0 or prediction.min() < 0 or prediction.max() > 7):
        raise ValueError("model prediction must be a nonempty 2D integer mask with IDs 0..7")
    return prediction.astype(np.uint8) + np.uint8(1)


def validate_mask(path, expected_size=(1024, 1024)):
    with Image.open(path) as handle:
        if handle.format != "PNG" or handle.mode != "L" or handle.size != expected_size:
            raise ValueError(f"invalid PNG mode or size: {path.name}")
        mask = np.asarray(handle)
    if mask.dtype != np.uint8 or mask.min() < 1 or mask.max() > 8:
        raise ValueError(f"invalid official class IDs in {path.name}")
    return int(mask.min()), int(mask.max())


def validate_and_zip(masks_dir, zip_path, expected_names, expected_size=(1024, 1024)):
    masks_dir = Path(masks_dir)
    zip_path = Path(zip_path)
    names = tuple(expected_names)
    actual = {path.name for path in masks_dir.glob("*.png")}
    if len(actual) != len(names) or actual != set(names):
        raise ValueError(f"prediction names/count differ from Test2 input: {len(actual)} vs {len(names)}")
    minimum, maximum = 8, 1
    for name in names:
        low, high = validate_mask(masks_dir / name, expected_size)
        minimum, maximum = min(minimum, low), max(maximum, high)
    temporary = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=2, allowZip64=True) as archive:
        for name in names:
            archive.write(masks_dir / name, arcname=name)
    with zipfile.ZipFile(temporary) as archive:
        if archive.namelist() != list(names) or archive.testzip() is not None:
            raise RuntimeError("ZIP entry list or CRC validation failed")
    os.replace(temporary, zip_path)
    digest = hashlib.sha256()
    with zip_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"entries": len(names), "min_label": minimum, "max_label": maximum,
            "zip_bytes": zip_path.stat().st_size, "zip_sha256": digest.hexdigest()}


class Test2Dataset(Dataset):
    def __init__(self, image_dir, names):
        self.image_dir = Path(image_dir)
        self.names = tuple(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = cv2.imread(str(self.image_dir / name), cv2.IMREAD_COLOR)
        if image is None or image.shape != (1024, 1024, 3):
            raise ValueError(f"invalid 1024x1024 RGB Test2 image: {name}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image = (image - MEAN) / STD
        return torch.from_numpy(image).permute(2, 0, 1), name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=SOURCE)
    parser.add_argument("--images", type=Path, default=TEST2_IMAGES)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch size must be positive and workers nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Test2 inference")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint is missing: {args.checkpoint}")
    expected = expected_test2_names()
    actual = {path.name for path in args.images.glob("*.png")}
    if actual != set(expected):
        raise RuntimeError(f"Test2 expects exactly 1300 names test2_1..1300.png; found {len(actual)}")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is nonempty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = args.output_dir / "masks"
    masks_dir.mkdir(exist_ok=True)
    remaining = []
    for name in expected:
        existing = masks_dir / name
        if args.resume and existing.is_file():
            validate_mask(existing)
        else:
            remaining.append(name)
    print(json.dumps({"status": "TEST2_START", "source": str(args.checkpoint),
                      "images": len(expected), "remaining": len(remaining),
                      "mode": "plain", "official_output_ids": "1..8"}), flush=True)
    started = time.monotonic()
    peak_allocated = 0
    peak_reserved = 0
    if remaining:
        torch.set_num_threads(2)
        model, _ = build_model()
        source = load_model_only(model, args.checkpoint)
        if abs(source["source_best_miou"] - 0.7824567010161735) > 1e-6:
            raise RuntimeError("checkpoint does not match the selected 0.78246 model")
        model.cuda().eval()
        loader = DataLoader(Test2Dataset(args.images, remaining), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=True)
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for batch_index, (images, names) in enumerate(loader, 1):
                images = images.cuda(non_blocking=True)
                logits = model.encode_decode(images, image_metas(len(names)))
                predictions = logits.argmax(dim=1).cpu().numpy()
                for name, prediction in zip(names, predictions):
                    official = prediction_to_official(prediction)
                    if official.shape != (1024, 1024):
                        raise RuntimeError(f"prediction size changed for {name}: {official.shape}")
                    if not cv2.imwrite(str(masks_dir / name), official):
                        raise OSError(f"failed to write mask: {name}")
                if batch_index % 20 == 0 or batch_index == len(loader):
                    print(f"test2 progress={min(batch_index * args.batch_size, len(remaining))}/{len(remaining)}",
                          flush=True)
        peak_allocated = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        peak_reserved = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    zip_path = args.output_dir / "submission.zip"
    result = validate_and_zip(masks_dir, zip_path, expected)
    report = {"status": "TEST2_ZIP_READY", "checkpoint": str(args.checkpoint),
              "inference": "plain full-resolution 1024x1024", "images": len(expected),
              "seconds": round(time.monotonic() - started, 2),
              "peak_allocated_mib": peak_allocated, "peak_reserved_mib": peak_reserved,
              "zip": str(zip_path), **result}
    (args.output_dir / "submission_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
