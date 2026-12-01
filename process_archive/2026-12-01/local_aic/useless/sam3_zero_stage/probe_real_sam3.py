"""One-image, eight-prompt read-only probe for the frozen SAM3 protocol."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path("/root/autodl-tmp/aic")
SOURCE_ROOT = ROOT / "code2/models/sam3-main"
CHECKPOINT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"
VAL_LIST = ROOT / "splits/v1/val.txt"
PROMPTS = (
    "background",
    "building",
    "road",
    "water",
    "barren land",
    "vegetation",
    "agricultural land",
    "vehicle",
)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(SOURCE_ROOT))

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from sam3_inference import prompt_score_maps

    filename = next(name.strip() for name in VAL_LIST.read_text(encoding="utf-8").splitlines() if name.strip())
    image_path = ROOT / "train/images" / filename
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.0)
    loaded = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        maps = prompt_score_maps(processor, image, PROMPTS)
    finished = time.perf_counter()

    print(f"image={filename} image_size={image.size}")
    print(f"maps_shape={maps.shape} maps_dtype={maps.dtype} finite={bool(np.isfinite(maps).all())}")
    for prompt, score_map in zip(PROMPTS, maps, strict=True):
        nonzero = int(np.count_nonzero(score_map))
        print(
            f"prompt={prompt!r} min={float(score_map.min()):.8g} "
            f"max={float(score_map.max()):.8g} mean={float(score_map.mean()):.8g} "
            f"nonzero={nonzero}/{score_map.size}"
        )
    print(f"model_load_seconds={loaded - started:.3f}")
    print(f"eight_prompt_seconds={finished - loaded:.3f}")
    print(f"peak_vram_mib={torch.cuda.max_memory_allocated() / 1024**2:.1f}")
    print("REAL_EIGHT_PROMPT_PROBE_PASS")


if __name__ == "__main__":
    main()
