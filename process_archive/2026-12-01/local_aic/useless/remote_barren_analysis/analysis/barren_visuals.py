from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PALETTE = np.array(
    [
        [0, 0, 0],
        [70, 70, 70],
        [220, 20, 60],
        [128, 64, 128],
        [0, 120, 200],
        [180, 140, 90],
        [34, 139, 34],
        [210, 180, 70],
        [255, 215, 0],
    ],
    dtype=np.uint8,
)


def _font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _colorize(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.size and int(mask.max()) > 8:
        raise ValueError("Official mask contains an ID above 8")
    return PALETTE[mask]


def _error_overlay(image: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    overlay = (np.asarray(image, dtype=np.float32) * 0.42).astype(np.uint8)
    masks = [
        ((gt == 5) & (pred == 5), np.array([0, 255, 0], dtype=np.uint8)),
        ((gt == 5) & (pred != 5), np.array([255, 0, 0], dtype=np.uint8)),
        ((gt != 0) & (gt != 5) & (pred == 5), np.array([0, 100, 255], dtype=np.uint8)),
    ]
    for mask, color in masks:
        overlay[mask] = (0.2 * overlay[mask] + 0.8 * color).astype(np.uint8)
    return overlay


def render_panel(
    image_rgb: np.ndarray,
    gt_official: np.ndarray,
    pred_official: np.ndarray,
    record: Mapping[str, object],
    output_path: Path,
) -> Path:
    image = np.asarray(image_rgb, dtype=np.uint8)
    gt = np.asarray(gt_official, dtype=np.uint8)
    pred = np.asarray(pred_official, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[:2] != gt.shape or gt.shape != pred.shape:
        raise ValueError("RGB, GT, and prediction shapes must agree")
    height, width = gt.shape
    title_height = max(32, height // 8)
    canvas = Image.new("RGB", (width * 4, height + title_height), "white")
    panels = [image, _colorize(gt), _colorize(pred), _error_overlay(image, gt, pred)]
    for index, panel in enumerate(panels):
        canvas.paste(Image.fromarray(panel), (index * width, title_height))
    draw = ImageDraw.Draw(canvas)
    font = _font(max(10, title_height // 5))
    labels = ["Original RGB", "Ground Truth", "Prediction", "Barren: TP green | FN red | FP blue"]
    for index, label in enumerate(labels):
        draw.text((index * width + 8, 4), label, fill="black", font=font)
    lines = [
        f"{record['filename']} | IoU {float(record['iou']):.4f} | P {float(record['precision']):.4f} | R {float(record['recall']):.4f}",
        f"GT ratio {float(record['gt_barren_ratio']):.4%} | FP {int(record['fp'])} | FN {int(record['fn'])}",
        f"missed-as {record.get('dominant_barren_missed_as', '') or 'None'} | false-from {record.get('dominant_false_barren_from', '') or 'None'}",
    ]
    for line_index, line in enumerate(lines):
        draw.text((width + 8, 4 + line_index * max(10, title_height // 4)), line, fill="black", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=90, optimize=True)
    return output_path


def make_contact_sheets(
    panel_paths: list[Path],
    output_dir: Path,
    group_name: str,
    records: Mapping[str, Mapping[str, object]] | None = None,
    columns: int = 4,
    rows: int = 3,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_page = columns * rows
    cell_width, image_height, caption_height = 620, 180, 42
    font = _font(18)
    outputs: list[Path] = []
    for page_index in range(math.ceil(len(panel_paths) / per_page)):
        page_paths = panel_paths[page_index * per_page : (page_index + 1) * per_page]
        sheet = Image.new("RGB", (columns * cell_width, rows * (image_height + caption_height)), "white")
        draw = ImageDraw.Draw(sheet)
        for slot, panel_path in enumerate(page_paths):
            with Image.open(panel_path) as panel:
                panel = panel.convert("RGB")
                panel.thumbnail((cell_width - 12, image_height - 8), Image.Resampling.LANCZOS)
                x = (slot % columns) * cell_width + (cell_width - panel.width) // 2
                y = (slot // columns) * (image_height + caption_height)
                sheet.paste(panel, (x, y))
            stem = panel_path.stem
            caption = stem
            if records and stem in records:
                row = records[stem]
                caption = f"{stem} | IoU {float(row['iou']):.4f} | P {float(row['precision']):.4f} | R {float(row['recall']):.4f}"
            draw.text(((slot % columns) * cell_width + 8, y + image_height), caption, fill="black", font=font)
        output_path = output_dir / f"{group_name}_{page_index + 1:02d}.jpg"
        sheet.save(output_path, quality=90, optimize=True)
        outputs.append(output_path)
    return outputs
