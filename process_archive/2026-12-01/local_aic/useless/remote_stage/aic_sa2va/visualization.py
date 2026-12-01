from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw


PALETTE = np.array(
    [
        [255, 0, 255],
        [35, 35, 35],
        [230, 70, 70],
        [120, 120, 120],
        [55, 130, 240],
        [210, 170, 90],
        [50, 170, 80],
        [235, 210, 70],
        [250, 145, 40],
    ],
    dtype=np.uint8,
)


def deterministic_subset(names: Sequence[str], count: int, seed: int = 42) -> list[str]:
    unique = set(names)
    if len(unique) != len(names):
        raise ValueError("filenames must be unique")
    if count < 1 or count > len(names):
        raise ValueError("count must be between 1 and population size")
    return sorted(
        names,
        key=lambda name: (hashlib.sha256(f"{seed}:{name}".encode()).digest(), name),
    )[:count]


def colorize_semantic(semantic: np.ndarray) -> Image.Image:
    values = np.asarray(semantic)
    if values.ndim != 2 or values.size == 0 or values.min() < 0 or values.max() > 8:
        raise ValueError("semantic mask must be a non-empty 2D array with IDs 0..8")
    return Image.fromarray(PALETTE[values.astype(np.int64)])


def render_sanity_panel(
    image: Image.Image,
    semantic: np.ndarray,
    binary_target: np.ndarray,
    valid_mask: np.ndarray,
    *,
    title: str,
) -> Image.Image:
    rgb = image.convert("RGB")
    size = rgb.size
    semantic_panel = colorize_semantic(semantic).resize(size, Image.Resampling.NEAREST)
    target_rgb = np.zeros((semantic.shape[0], semantic.shape[1], 3), dtype=np.uint8)
    target_rgb[np.asarray(binary_target, dtype=bool)] = (255, 255, 255)
    target_panel = Image.fromarray(target_rgb).resize(size, Image.Resampling.NEAREST)

    ignore_overlay = np.asarray(rgb).copy()
    invalid = ~np.asarray(valid_mask, dtype=bool)
    ignore_overlay[invalid] = (
        0.35 * ignore_overlay[invalid] + 0.65 * np.array([255, 0, 255])
    ).astype(np.uint8)
    ignore_panel = Image.fromarray(ignore_overlay)

    header = 32
    canvas = Image.new("RGB", (size[0] * 2, size[1] * 2 + header), "black")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="white")
    canvas.paste(rgb, (0, header))
    canvas.paste(semantic_panel, (size[0], header))
    canvas.paste(target_panel, (0, size[1] + header))
    canvas.paste(ignore_panel, (size[0], size[1] + header))
    return canvas


def render_prediction_overlay(image: Image.Image, prediction: np.ndarray) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    colors = np.asarray(colorize_semantic(prediction), dtype=np.float32)
    return Image.fromarray((0.55 * base + 0.45 * colors).astype(np.uint8))
