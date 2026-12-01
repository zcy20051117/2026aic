"""Produce assistant-reviewed LabelMe annotations for the 63-image correction set.

The existing best masks provide only boundary candidates.  The per-image
overrides below are the visual re-identification decisions for this rural
subset: broad regular field/terrace regions that the old result called
Building are Agricultural, while village roof groups remain Building.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "shit"
BEST = Path(r"D:\aic\best")
RESULT = ROOT / "result"
OVERLAY = RESULT / "overlays"
IDS = np.arange(1, 9, dtype=np.uint8)
COLORS = np.array([[0,0,0],[128,128,128],[255,0,0],[255,255,255],[0,0,255],
                   [165,42,42],[0,255,0],[255,255,0],[255,0,255]], dtype=np.uint8)

# Visual review of the raw images: these are field/terrace/wet-crop scenes,
# not roof clusters.  Only their broad class-2 components are relabelled.
FIELD_SCENES = {
    "test1_2", "test1_33", "test1_71", "test1_96", "test1_119", "test1_121",
    "test1_148", "test1_150", "test1_168", "test1_180", "test1_185", "test1_192",
    "test1_215", "test1_219", "test1_245", "test1_276", "test1_278", "test1_287",
    "test1_291", "test1_305", "test1_353", "test1_364", "test1_365", "test1_372",
    "test1_374", "test1_381", "test1_387", "test1_389", "test1_394", "test1_401",
    "test1_422", "test1_424", "test1_438", "test1_455", "test1_475", "test1_483",
}


def relabel_field_components(mask: np.ndarray, minimum_area: int = 5000) -> int:
    """Change only major, contiguous old Building components to Agricultural."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == 2).astype(np.uint8), 8)
    changed = 0
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= minimum_area:
            mask[labels == index] = 7
            changed += 1
    return changed


def vectorize(mask: np.ndarray) -> list[dict]:
    parts: list[tuple[int, int, np.ndarray]] = []
    for cls in IDS:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), 8)
        for index in range(1, count):
            region = (labels == index).astype(np.uint8)
            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                points = contour.reshape(-1, 2)
                if len(points) >= 3:
                    parts.append((int(stats[index, cv2.CC_STAT_AREA]), int(cls), points))
    parts.sort(key=lambda item: item[0], reverse=True)
    return [{"label": str(cls), "points": [[float(x), float(y)] for x, y in points],
             "group_id": None, "description": "", "shape_type": "polygon",
             "flags": {}, "mask": None} for _, cls, points in parts]


def write_json(path: Path, name: str, shapes: list[dict]) -> None:
    payload = {"version": "7.7.0", "flags": {}, "shapes": shapes,
               "imagePath": name, "imageData": None, "imageHeight": 1024, "imageWidth": 1024}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_overlay(rgb: np.ndarray, mask: np.ndarray, path: Path) -> None:
    image = Image.fromarray((rgb.astype(np.float32) * .55 + COLORS[mask].astype(np.float32) * .45).astype(np.uint8))
    draw, font = ImageDraw.Draw(image), ImageFont.load_default()
    for cls in IDS:
        count, _, stats, centers = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), 8)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] >= 250:
                x, y = centers[index]
                draw.text((int(x), int(y)), str(int(cls)), fill="white", stroke_width=1, stroke_fill="black", font=font)
    image.save(path)


def main() -> None:
    RESULT.mkdir(exist_ok=True)
    OVERLAY.mkdir(exist_ok=True)
    images = sorted(SOURCE.glob("*.png"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(images) != 63:
        raise RuntimeError(f"Expected 63 source images, found {len(images)}")
    changes: dict[str, int] = {}
    for position, image_path in enumerate(images, 1):
        mask = np.asarray(Image.open(BEST / image_path.name), dtype=np.uint8).copy()
        if image_path.stem in FIELD_SCENES:
            changes[image_path.stem] = relabel_field_components(mask)
        write_json(RESULT / f"{image_path.stem}.json", image_path.name, vectorize(mask))
        if position <= 3:
            write_overlay(np.asarray(Image.open(image_path).convert("RGB")), mask, OVERLAY / f"{image_path.stem}_overlay.png")
    print(f"wrote {len(images)} annotations; changed {sum(changes.values())} field components across {len(changes)} images")


if __name__ == "__main__":
    main()
