"""One real CUDA semantic forward/loss/backward integration check; no optimizer step."""

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import (
    backconvert_aic_target,
    collate_aic_semantic_samples,
    move_aic_batch_to_device,
)
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp


ROOT = Path("/root/autodl-tmp/aic")
CKPT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"


def main() -> None:
    image_path = next((ROOT / "train/images").glob("*.png"))
    mask_path = ROOT / "train/masks" / image_path.name
    image = torch.from_numpy(np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)).permute(2, 0, 1) / 255.0
    gt = torch.from_numpy(np.asarray(Image.open(mask_path), dtype=np.uint8))
    batch = collate_aic_semantic_samples([(image, gt, image_path.name)])
    batch = move_aic_batch_to_device(batch, "cuda")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    model = build_sam3_image_model(
        checkpoint_path=str(CKPT), load_from_HF=False, device="cuda", eval_mode=False,
        enable_segmentation=True, enable_inst_interactivity=False, compile=False,
    )
    patched_mlp_count = install_trainable_vit_mlp(model)
    criterion = OfficialMaskedSemanticCriterion(
        weight_dict={"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0},
        focal=True, focal_alpha=0.6, focal_gamma=2.0, downsample=False, presence_head=True, presence_loss=False,
    ).cuda()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(batch["aic"])
        # SAM3Image configures flattened iteration mode for this single image stage.
        final_out = out[0]
        target = backconvert_aic_target(model, batch["aic"].find_targets[0])
        loss = criterion(final_out, target)
    loss["core_loss"].backward()
    print({"loss": float(loss["core_loss"].detach().cpu()), "semantic_shape": list(final_out["semantic_seg"].shape), "patched_mlp_count": patched_mlp_count, "peak_allocated": torch.cuda.max_memory_allocated()})


if __name__ == "__main__":
    main()
