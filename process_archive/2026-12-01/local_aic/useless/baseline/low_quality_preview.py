"""Make a local, reviewable preview of low-quality AIC training images."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GROUPS = (
    ("barren", 5, 0.05),
    ("agricultural", 7, 0.20),
    ("water", 4, 0.20),
    ("building", 2, 0.20),
    ("vehicle", 8, 0.001),
)
V1_PARAMETERS = {
    "medium": {"target_brightness": 86, "scale": 0.72, "blur_sigma": 0.55,
               "gamma": 1.08, "bgr_gain": [1.07, 1.02, 0.91],
               "saturation": 1.12, "noise_sigma": 1.5},
    "heavy": {"target_brightness": 68, "scale": 0.52, "blur_sigma": 0.85,
              "gamma": 1.16, "bgr_gain": [1.12, 1.04, 0.86],
              "saturation": 1.25, "noise_sigma": 2.5},
}
V2_PARAMETERS = {
    "medium": {**V1_PARAMETERS["medium"], "target_brightness": 72,
               "scale": 0.50, "blur_sigma": 1.0},
    "heavy": {**V1_PARAMETERS["heavy"], "target_brightness": 57,
              "scale": 0.33, "blur_sigma": 1.5},
}
PROFILES = {"v1": V1_PARAMETERS, "v2": V2_PARAMETERS}


def select_samples(names, mask_dir: Path, per_group: int = 4):
    """Pick disjoint training images with five useful scene types."""
    shuffled = list(names)
    random.Random(42).shuffle(shuffled)
    counts = {group: 0 for group, _, _ in GROUPS}
    selected = []
    for name in shuffled:
        if all(count == per_group for count in counts.values()):
            break
        mask = cv2.imread(str(mask_dir / name), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError(f"missing or invalid mask: {name}")
        small = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
        fractions = np.bincount(small.ravel(), minlength=9) / small.size
        for group, class_id, threshold in GROUPS:
            if counts[group] < per_group and fractions[class_id] >= threshold:
                severity = "medium" if counts[group] < per_group // 2 else "heavy"
                selected.append({"name": name, "category": group, "severity": severity})
                counts[group] += 1
                break
    if any(count != per_group for count in counts.values()):
        raise ValueError(f"not enough scene candidates: {counts}")
    return selected


def degrade_image(image: np.ndarray, severity: str, seed: int,
                  profile: str = "v2") -> np.ndarray:
    """Apply camera-like color and detail loss without spatial displacement."""
    if profile not in PROFILES or severity not in PROFILES[profile]:
        raise ValueError(f"unknown severity: {severity}")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be uint8 BGR")
    p = PROFILES[profile][severity]
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, round(width * p["scale"])),
                               max(1, round(height * p["scale"]))),
                       interpolation=cv2.INTER_AREA)
    soft = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(soft, (0, 0), p["blur_sigma"])

    pixels = (soft.astype(np.float32) / 255.0) ** p["gamma"]
    pixels *= np.asarray(p["bgr_gain"], dtype=np.float32)
    original_brightness = float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())
    brightness_gain = min(1.0, p["target_brightness"] / max(original_brightness, 1.0))
    pixels *= brightness_gain
    colored = np.clip(pixels * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(colored, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * p["saturation"],
                           0, 255).astype(np.uint8)
    colored = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    noise = np.random.default_rng(seed).normal(0, p["noise_sigma"], colored.shape)
    return np.clip(colored.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def image_metrics(image: np.ndarray) -> dict:
    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    return {"brightness": round(float(gray.mean()), 2),
            "laplacian_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            "saturation": round(float(hsv[:, :, 1].mean()), 2)}


def comparison(original: np.ndarray, processed: np.ndarray, caption: str) -> np.ndarray:
    height, width = original.shape[:2]
    canvas = np.full((height + 42, width * 2, 3), 245, dtype=np.uint8)
    canvas[42:, :width] = original
    canvas[42:, width:] = processed
    cv2.putText(canvas, f"ORIGINAL  |  {caption}", (12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(canvas, "PROCESSED", (width + 12, 29), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (30, 30, 30), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="v2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or ROOT / f"dataset/low_quality_preview_{args.profile}").resolve()
    if output.exists():
        raise FileExistsError(f"output already exists; choose a fresh directory: {output}")

    images = ROOT / "dataset/train/train/images"
    masks = ROOT / "dataset/train/train/masks"
    names = [line.strip() for line in (ROOT / "splits/v1/train.txt").read_text(
        encoding="utf-8-sig").splitlines() if line.strip()]
    selected = select_samples(names, masks)
    (output / "processed").mkdir(parents=True)
    (output / "comparisons").mkdir()
    overview = np.full((4 * 282, 5 * 512, 3), 245, dtype=np.uint8)
    manifest = {"source_images": str(images), "reference_images": str(ROOT / "dataset/shit"),
                "selection_seed": 42, "profile": args.profile,
                "parameters": PROFILES[args.profile], "samples": []}

    for index, sample in enumerate(selected):
        name = sample["name"]
        original = cv2.imread(str(images / name), cv2.IMREAD_COLOR)
        if original is None or original.shape != (1024, 1024, 3):
            raise ValueError(f"missing or unexpected source image: {name}")
        seed = int.from_bytes(hashlib.sha256(name.encode("ascii")).digest()[:8], "big")
        processed = degrade_image(original, sample["severity"], seed, args.profile)
        stem = Path(name).stem
        caption = f"{stem}  {sample['category']}  {sample['severity']}"
        filename = f"{index + 1:02d}_{stem}_{sample['severity']}.png"
        processed_path = output / "processed" / filename
        comparison_path = output / "comparisons" / f"{index + 1:02d}_{stem}.jpg"
        if not cv2.imwrite(str(processed_path), processed):
            raise OSError(f"failed to write {processed_path}")
        pair = comparison(original, processed, caption)
        if not cv2.imwrite(str(comparison_path), pair, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f"failed to write {comparison_path}")
        tile = cv2.resize(pair[42:], (512, 256), interpolation=cv2.INTER_AREA)
        row, col = divmod(index, 5)
        y, x = row * 282, col * 512
        overview[y:y + 256, x:x + 512] = tile
        cv2.putText(overview, caption, (x + 7, y + 276), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (30, 30, 30), 1, cv2.LINE_AA)
        manifest["samples"].append({**sample, "processed": str(processed_path.relative_to(output)),
                                    "comparison": str(comparison_path.relative_to(output)),
                                    "original_metrics": image_metrics(original),
                                    "processed_metrics": image_metrics(processed)})
        print(f"{index + 1:02d}/20 {caption}", flush=True)

    if not cv2.imwrite(str(output / "overview.jpg"), overview,
                       [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError("failed to write overview")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"Preview saved to {output}")


if __name__ == "__main__":
    main()
