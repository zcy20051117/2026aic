from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def degrade_fixed_v2_like(image: Image.Image, filename: str) -> Image.Image:
    """Deterministic, PIL-based diagnostic approximation of trainadd's heavy v2 profile."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    small_size = (max(1, round(width * 0.33)), max(1, round(height * 0.33)))
    soft = rgb.resize(small_size, Image.Resampling.BOX).resize(
        (width, height), Image.Resampling.BICUBIC
    ).filter(ImageFilter.GaussianBlur(radius=1.5))
    original = np.asarray(rgb, dtype=np.float32)
    pixels = (np.asarray(soft, dtype=np.float32) / 255.0) ** 1.16
    pixels *= np.asarray([0.86, 1.04, 1.12], dtype=np.float32)
    original_brightness = float(np.mean(
        original[..., 0] * 0.299 + original[..., 1] * 0.587 + original[..., 2] * 0.114
    ))
    pixels *= min(1.0, 57.0 / max(original_brightness, 1.0))
    colored = Image.fromarray(np.clip(pixels * 255.0, 0, 255).astype(np.uint8))
    saturated = ImageEnhance.Color(colored).enhance(1.25)
    seed = int.from_bytes(hashlib.sha256(filename.encode("utf-8")).digest()[:8], "big")
    noise = np.random.default_rng(seed).normal(0.0, 2.5, (height, width, 3))
    return Image.fromarray(
        np.clip(np.asarray(saturated, dtype=np.float32) + noise, 0, 255).astype(np.uint8),
    )
