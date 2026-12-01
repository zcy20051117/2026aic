"""Compare one-call eight-concept grounding with the frozen sequential smoke result."""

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
REFERENCE = ROOT / "code2/zero/outputs/sam3_zero_v1/smoke_16/score_maps_samples/0000.npz"
PROMPTS = (
    "background", "building", "road", "water", "barren land", "vegetation",
    "agricultural land", "vehicle",
)


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(SOURCE_ROOT))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    from evaluate_sam3_zero import fuse_score_maps
    from sam3_inference import batched_prompt_score_maps

    if not REFERENCE.is_file():
        raise FileNotFoundError(f"Sequential smoke reference is missing: {REFERENCE}")
    reference = np.load(REFERENCE)["score_maps"].astype(np.float32)
    with Image.open(ROOT / "train/images/0000.png") as opened:
        image = opened.convert("RGB")

    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT), load_from_HF=False, device="cuda",
        eval_mode=True, enable_segmentation=True, enable_inst_interactivity=False,
        compile=False,
    )
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=0.0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        batched = batched_prompt_score_maps(model, processor, image, PROMPTS)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    difference = np.abs(batched - reference)
    batched_prediction = fuse_score_maps(batched)
    reference_prediction = fuse_score_maps(reference)
    agreement = float(np.mean(batched_prediction == reference_prediction))
    print(f"batched_shape={batched.shape} dtype={batched.dtype} finite={bool(np.isfinite(batched).all())}")
    print(f"max_abs_score_difference={float(difference.max()):.8g}")
    print(f"mean_abs_score_difference={float(difference.mean()):.8g}")
    print(f"prediction_pixel_agreement={agreement:.12f}")
    print(f"prediction_exact={bool(np.array_equal(batched_prediction, reference_prediction))}")
    print(f"one_call_eight_concept_seconds={elapsed:.3f}")
    print(f"peak_vram_mib={torch.cuda.max_memory_allocated() / 1024**2:.1f}")
    print("BATCHED_EIGHT_CONCEPT_PROBE_PASS")


if __name__ == "__main__":
    main()
