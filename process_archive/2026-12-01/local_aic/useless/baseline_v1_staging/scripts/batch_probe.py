"""Required full-FT AdamW memory probe for physical batch 2 then 1."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp


ROOT = Path("/root/autodl-tmp/aic")
CKPT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"


def load_samples(batch_size: int):
    files = sorted((ROOT / "train/images").glob("*.png"))[:batch_size]
    samples = []
    for path in files:
        image = torch.from_numpy(np.array(Image.open(path).convert("RGB"), dtype=np.float32, copy=True)).permute(2, 0, 1) / 255.0
        gt = torch.from_numpy(np.array(Image.open(ROOT / "train/masks" / path.name), dtype=np.uint8, copy=True))
        samples.append((image, gt, path.name))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, choices=(1, 2), required=True)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    report = args.report or Path(f"outputs/sam3_full_ft_baseline_v1/preflight/batch_probe_{args.batch_size}_status.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    def status(phase: str, **extra):
        report.write_text(json.dumps({"phase": phase, "batch_size": args.batch_size, **extra}, indent=2), encoding="utf-8")
    status("started")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    batch = move_aic_batch_to_device(collate_aic_semantic_samples(load_samples(args.batch_size)), "cuda")
    model = build_sam3_image_model(checkpoint_path=str(CKPT), load_from_HF=False, device="cuda", eval_mode=False, enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    status("model_loaded")
    patched_mlp_count = install_trainable_vit_mlp(model)
    criterion = OfficialMaskedSemanticCriterion(
        weight_dict={"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0},
        focal=True, focal_alpha=0.6, focal_gamma=2.0, downsample=False, presence_head=True, presence_loss=False,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.1)
    start = time.monotonic()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(batch["aic"])
        target = backconvert_aic_target(model, batch["aic"].find_targets[0])
        losses = criterion(out[0], target)
    status("forward_loss_complete", loss=float(losses["core_loss"].detach().cpu()))
    losses["core_loss"].backward()
    status("backward_complete")
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
    optimizer.step()
    status("optimizer_step_complete")
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    result = {
        "batch_size": args.batch_size, "loss": float(losses["core_loss"].detach().cpu()),
        "step_seconds": round(time.monotonic() - start, 3), "peak_allocated": torch.cuda.max_memory_allocated(),
        "peak_reserved": torch.cuda.max_memory_reserved(), "free_after_step": free, "total_vram": total,
        "patched_mlp_count": patched_mlp_count,
    }
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
