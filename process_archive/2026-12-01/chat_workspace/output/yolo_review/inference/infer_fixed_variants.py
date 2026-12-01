"""Frozen Stage-C, FP32 single-model Test1 inference; never overwrites results."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import ultralytics
from ultralytics.engine.predictor import BasePredictor
from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.semantic.predict import SemanticSegmentationPredictor
from ultralytics.utils import ops

from common.paths import CODE_ROOT, TEST1_IMAGES

MODEL_SHA = "8e0e0c2007b9964e3f02f33b680a92e00a22c669d39fdc630dc80369a9d9580a"
VARIANTS = ("scale1536", "scale768", "tile768")
POSITIONS = ((0, 0), (0, 256), (256, 0), (256, 256))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


class LogitsPredictor(SemanticSegmentationPredictor):
    def postprocess(self, preds, img, orig_imgs):
        main = preds[0] if isinstance(preds, (tuple, list)) else preds
        if main.ndim != 4 or main.shape[0] != 1 or main.shape[1] != 8:
            raise RuntimeError(f"Expected main eight-class logits: {main.shape}")
        if main.dtype != torch.float32 or not torch.isfinite(main).all():
            raise RuntimeError("Expected finite FP32 logits")
        restored = main.float()
        if restored.shape[2:] != img.shape[2:]:
            restored = F.interpolate(restored, img.shape[2:], mode="bilinear", align_corners=False)
        self.restored_logits = ops.scale_masks(restored, orig_imgs[0].shape[:2])[0]
        return super().postprocess(preds, img, orig_imgs)


def center_weights(device="cpu"):
    axis = 1 - torch.abs(torch.arange(768, device=device, dtype=torch.float32) - 383.5) / 384
    return (axis[:, None] * axis[None, :]).clamp_min(0.01)


def blend_tiles(image, predict_logits):
    scores = total = None
    for y, x in POSITIONS:
        probs = predict_logits(image[y:y + 768, x:x + 768].copy(), 1024).softmax(0)
        if scores is None:
            scores = torch.zeros((8, 1024, 1024), device=probs.device)
            total = torch.zeros((1024, 1024), device=probs.device)
            weights = center_weights(probs.device)
        scores[:, y:y + 768, x:x + 768] += probs * weights
        total[y:y + 768, x:x + 768] += weights
    if not torch.all(total > 0):
        raise RuntimeError("Uncovered pixels")
    return scores / total


class Engine:
    def __init__(self, model, device):
        self.model = YOLO(str(model), task="semantic")
        self.model.model.float().eval()
        self.device = device

    @torch.inference_mode()
    def logits(self, image, size):
        self.model.predict(source=image, imgsz=size, batch=1, device=self.device,
                           half=False, augment=False, verbose=False, save=False,
                           predictor=LogitsPredictor)
        return self.model.predictor.restored_logits

    @torch.inference_mode()
    def predict(self, image, variant):
        if image.shape != (1024, 1024, 3):
            raise ValueError(f"Unexpected source shape: {image.shape}")
        if variant != "tile768":
            size = {"native1024": 1024, "scale1536": 1536, "scale768": 768}[variant]
            scores = self.logits(image, size)
        else:
            scores = blend_tiles(image, self.logits)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Nonfinite restored scores")
        return (scores.argmax(0).cpu().numpy() + 1).astype(np.uint8)


def validate(directory, names):
    if sorted(p.name for p in directory.iterdir()) != names:
        raise RuntimeError("Prediction filename set mismatch")
    hashes = {}
    counts = np.zeros(8, dtype=np.int64)
    for name in names:
        path = directory / name
        with Image.open(path) as image:
            arr = np.array(image)
            if image.mode != "L" or image.size != (1024, 1024) or arr.dtype != np.uint8:
                raise RuntimeError(f"Bad image format: {name}")
            if arr.min() < 1 or arr.max() > 8:
                raise RuntimeError(f"Bad labels: {name}")
            counts += np.bincount(arr.ravel(), minlength=9)[1:9]
        hashes[name] = sha(path)
    return hashes, (counts / counts.sum()).tolist()


def check_zip(path, hashes):
    with zipfile.ZipFile(path) as archive:
        if len(archive.namelist()) != 500 or sorted(archive.namelist()) != sorted(hashes):
            raise RuntimeError("ZIP members mismatch")
        if archive.testzip() is not None:
            raise RuntimeError("ZIP CRC failed")
        for name, digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise RuntimeError(f"ZIP member mismatch: {name}")


def preflight(engine, paths, model_path):
    import unittest
    from tests.test_fixed_variants import SpatialTests
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SpatialTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise RuntimeError("Spatial tests failed")
    reference = YOLO(str(model_path), task="semantic")
    reference.model.float().eval()
    report = {"parity": [], "smoke": {}}
    for path in paths[:3]:
        original = reference.predict(source=[str(path)], imgsz=1024, batch=1,
                                     device=engine.device, half=False, augment=False,
                                     verbose=False, save=False)[0].semantic_mask.data.cpu().numpy() + 1
        actual = engine.predict(cv2.imread(str(path)), "native1024")
        different = int(np.count_nonzero(original != actual))
        report["parity"].append({"file": path.name, "different_pixels": different})
        if different:
            raise RuntimeError(f"Original predictor parity failed: {path.name}: {different}")
    report["nonidentity_parity"] = []
    for variant, size in (("scale1536", 1536), ("scale768", 768)):
        original = reference.predict(source=[str(paths[0])], imgsz=size, batch=1,
                                     device=engine.device, half=False, augment=False,
                                     verbose=False, save=False)[0].semantic_mask.data.cpu().numpy() + 1
        actual = engine.predict(cv2.imread(str(paths[0])), variant)
        different = int(np.count_nonzero(original != actual))
        report["nonidentity_parity"].append({"variant": variant, "different_pixels": different})
        if different:
            raise RuntimeError(f"Resize parity failed: {variant}: {different}")
    del reference
    torch.cuda.empty_cache()
    for variant in VARIANTS:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for path in paths[:2]:
            arr = engine.predict(cv2.imread(str(path)), variant)
            assert arr.shape == (1024, 1024) and arr.dtype == np.uint8
            assert 1 <= arr.min() <= arr.max() <= 8
        torch.cuda.synchronize()
        report["smoke"][variant] = {"two_image_seconds": time.perf_counter() - start,
                                   "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    return report


def run_variant(engine, paths, variant, root, backup_root, fingerprint):
    output = root / variant
    archive_name = f"submission_hard_full_{variant}.zip"
    names = [p.name for p in paths]
    if output.exists():
        try:
            report = json.loads((output / "manifest.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Incomplete previous run at {output}; no overwrite permitted") from exc
        if report["fingerprint"] != fingerprint or report["variant"] != variant:
            raise RuntimeError("Existing output configuration mismatch")
        hashes, _ = validate(output / "predictions", names)
        if hashes != report["png_sha256"] or sha(output / archive_name) != report["zip_sha256"]:
            raise RuntimeError("Existing output hash mismatch")
        check_zip(output / archive_name, hashes)
    else:
        (output / "predictions").mkdir(parents=True)
        start = time.perf_counter()
        for index, path in enumerate(paths, 1):
            arr = engine.predict(cv2.imread(str(path)), variant)
            Image.fromarray(arr).save(output / "predictions" / path.name)
            if index % 50 == 0:
                print(f"{variant}: {index}/500, {time.perf_counter() - start:.1f}s", flush=True)
        hashes, fractions = validate(output / "predictions", names)
        with zipfile.ZipFile(output / archive_name, "x", zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(output / "predictions" / name, name)
        check_zip(output / archive_name, hashes)
        report = {"variant": variant, "fingerprint": fingerprint, "count": 500,
                  "seconds": time.perf_counter() - start, "class_pixel_fractions_1_to_8": fractions,
                  "png_sha256": hashes, "zip_sha256": sha(output / archive_name)}
        write_json(output / "manifest.json", report)
    backup = backup_root / variant
    if not backup.exists():
        shutil.copytree(output, backup)
    source_files = {p.relative_to(output) for p in output.rglob("*") if p.is_file()}
    backup_files = {p.relative_to(backup) for p in backup.rglob("*") if p.is_file()}
    if source_files != backup_files:
        raise RuntimeError(f"Backup file set mismatch: {backup}")
    for source in output.rglob("*"):
        if source.is_file() and sha(source) != sha(backup / source.relative_to(output)):
            raise RuntimeError(f"Backup mismatch: {source}")
    print(f"{variant}: COMPLETE, backup verified, ZIP {report['zip_sha256']}", flush=True)
    return {"variant": variant, "zip": str(output / archive_name), "backup": str(backup),
            "backup_verified": True, "zip_sha256": report["zip_sha256"], "seconds": report["seconds"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=(*VARIANTS, "all"), default="all")
    parser.add_argument("--model", type=Path, default=CODE_ROOT / "outputs/train/stage_c_v2_hard_full_fold0/weights/best.pt")
    parser.add_argument("--output-root", type=Path, default=CODE_ROOT / "outputs/test1/stage_c_fixed_variants")
    parser.add_argument("--backup-root", type=Path, default=Path("/root/autodl-fs/yolo26_test1_fixed_variants"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if sha(args.model) != MODEL_SHA:
        raise RuntimeError("Not the frozen Stage-C checkpoint")
    paths = sorted(TEST1_IMAGES.glob("*.png"))
    if len(paths) != 500:
        raise RuntimeError("Expected 500 test images")
    fingerprint = {"model_sha256": MODEL_SHA, "code_sha256": sha(__file__),
                   "predictor_sha256": sha(inspect.getfile(SemanticSegmentationPredictor)),
                   "base_predictor_sha256": sha(inspect.getfile(BasePredictor)),
                   "ops_sha256": sha(inspect.getfile(ops)),
                   "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda,
                   "torch": torch.__version__, "device": args.device, "fp32": True,
                   "batch": 1, "tta": False, "positions_yx": [list(p) for p in POSITIONS],
                   "tile_size": 768, "tile_input": 1024, "weight_floor": 0.01,
                   "input_sha256": {p.name: sha(p) for p in paths}}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = Engine(args.model, args.device)
    fingerprint["gpu"] = torch.cuda.get_device_name()
    checks = preflight(engine, paths, args.model)
    print(json.dumps(checks, indent=2), flush=True)
    summaries = []
    try:
        if not args.check_only:
            for variant in VARIANTS if args.variant == "all" else (args.variant,):
                summaries.append(run_variant(engine, paths, variant, args.output_root, args.backup_root, fingerprint))
    finally:
        if sha(args.model) != MODEL_SHA:
            raise RuntimeError("Checkpoint changed during inference")
    if not args.check_only:
        manifest = {"fingerprint": fingerprint, "checks": checks, "results": summaries,
                    "model_sha_verified_after": True, "baseline_official_score": 0.663500}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        name = f"delivery_{stamp}.json"
        write_json(args.output_root / name, manifest)
        shutil.copy2(args.output_root / name, args.backup_root / name)
        if sha(args.output_root / name) != sha(args.backup_root / name):
            raise RuntimeError("Delivery manifest backup mismatch")


if __name__ == "__main__":
    main()
