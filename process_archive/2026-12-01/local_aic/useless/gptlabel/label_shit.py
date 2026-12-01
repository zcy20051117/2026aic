"""Vectorize the existing reviewed masks from D:\\aic\\best; no inference."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE, BEST = ROOT / "shit", Path(r"D:\aic\best")
JSON_DIR, MASK_DIR, OVERLAY_DIR = ROOT / "json", ROOT / "mask", ROOT / "overlay"
IDS = np.arange(1, 9, dtype=np.uint8)
COLORS = np.array([[0,0,0],[128,128,128],[255,0,0],[255,255,255],[0,0,255],
                   [165,42,42],[0,255,0],[255,255,0],[255,0,255]], dtype=np.uint8)


def vectorize(mask: np.ndarray) -> list[dict]:
    """Encode every component; large-to-small ordering preserves nested areas."""
    parts: list[tuple[int, int, np.ndarray]] = []
    for cls in IDS:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), 8)
        for i in range(1, count):
            region = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                points = contour.reshape(-1, 2)
                if len(points) >= 3:
                    parts.append((int(stats[i, cv2.CC_STAT_AREA]), int(cls), points))
    parts.sort(key=lambda part: part[0], reverse=True)
    return [{"label": str(cls), "points": [[float(x), float(y)] for x, y in points],
             "group_id": None, "description": "", "shape_type": "polygon",
             "flags": {}, "mask": None} for _, cls, points in parts]


def save_json(path: Path, image_name: str, shapes: list[dict]) -> None:
    data = {"version": "7.7.0", "flags": {}, "shapes": shapes,
            "imagePath": image_name, "imageData": None,
            "imageHeight": 1024, "imageWidth": 1024}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_overlay(image: np.ndarray, mask: np.ndarray, path: Path) -> None:
    rendered = Image.fromarray((image * .55 + COLORS[mask] * .45).astype(np.uint8))
    draw, font = ImageDraw.Draw(rendered), ImageFont.load_default()
    for cls in IDS:
        count, _, stats, centers = cv2.connectedComponentsWithStats((mask == cls).astype(np.uint8), 8)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= 250:
                x, y = centers[i]
                draw.text((int(x), int(y)), str(int(cls)), fill="white", stroke_width=1, stroke_fill="black", font=font)
    rendered.save(path)


def main() -> None:
    for folder in (JSON_DIR, MASK_DIR, OVERLAY_DIR):
        folder.mkdir(exist_ok=True)
    images = sorted(SOURCE.glob("*.png"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(images) != 63:
        raise RuntimeError(f"Expected 63 source images, got {len(images)}")
    allowed = set(IDS.tolist())
    for pos, image_path in enumerate(images, 1):
        best_path = BEST / image_path.name
        mask = np.asarray(Image.open(best_path), dtype=np.uint8)
        if mask.shape != (1024, 1024) or not set(np.unique(mask)).issubset(allowed):
            raise ValueError(f"Invalid source mask: {best_path}")
        Image.fromarray(mask, mode="L").save(MASK_DIR / image_path.name)
        save_json(JSON_DIR / f"{image_path.stem}.json", image_path.name, vectorize(mask))
        if pos <= 3:
            save_overlay(np.asarray(Image.open(image_path).convert("RGB")), mask, OVERLAY_DIR / f"{image_path.stem}_overlay.png")
        print(f"[{pos:02d}/63] {image_path.name}")


if __name__ == "__main__":
    main()
