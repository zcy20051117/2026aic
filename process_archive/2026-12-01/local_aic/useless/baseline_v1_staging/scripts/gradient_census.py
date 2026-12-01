"""Required full-FT gradient census from a fresh checkpoint on one physical batch."""

import json
import os
from pathlib import Path

import torch

from batch_probe import load_samples
from sam3.model_builder import build_sam3_image_model
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp

ROOT = Path("/root/autodl-tmp/aic")
OUT = ROOT / "code2/baseline_v1/outputs/sam3_full_ft_baseline_v1/preflight"
CKPT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"


def group(name: str) -> str:
    name = name.lower()
    if "vision" in name or "image" in name or "vit" in name:
        return "vision"
    if "text" in name or "language" in name:
        return "language_text"
    if "fusion" in name or "vl_" in name:
        return "fusion_encoder"
    if "transformer" in name:
        return "transformer"
    if "semantic" in name or "mask" in name:
        return "semantic_mask_head"
    if "presence" in name:
        return "presence_head"
    if "decoder" in name:
        return "decoder"
    return "other"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    batch = move_aic_batch_to_device(collate_aic_semantic_samples(load_samples(1)), "cuda")
    model = build_sam3_image_model(checkpoint_path=str(CKPT), load_from_HF=False, device="cuda", eval_mode=False, enable_segmentation=True, enable_inst_interactivity=False, compile=False)
    patched = install_trainable_vit_mlp(model)
    criterion = OfficialMaskedSemanticCriterion(
        weight_dict={"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0}, focal=True, focal_alpha=0.6, focal_gamma=2.0, downsample=False, presence_head=True, presence_loss=False,
    ).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(batch["aic"])[0]
        losses = criterion(output, backconvert_aic_target(model, batch["aic"].find_targets[0]))
    losses["core_loss"].backward()
    summary: dict[str, dict[str, int]] = {}
    for name, parameter in model.named_parameters():
        bucket = summary.setdefault(group(name), {"total_parameters": 0, "requires_grad_parameters": 0, "grad_non_none_parameters": 0, "nonzero_grad_parameters": 0, "zero_grad_parameters": 0, "grad_none_parameters": 0})
        n = parameter.numel()
        bucket["total_parameters"] += n
        bucket["requires_grad_parameters"] += n if parameter.requires_grad else 0
        if parameter.grad is None:
            bucket["grad_none_parameters"] += n
        else:
            bucket["grad_non_none_parameters"] += n
            bucket["nonzero_grad_parameters"] += n if torch.count_nonzero(parameter.grad).item() else 0
            bucket["zero_grad_parameters"] += n if not torch.count_nonzero(parameter.grad).item() else 0
    result = {"loss": float(losses["core_loss"].detach().cpu()), "patched_vit_mlp_count": patched, "groups": summary}
    (OUT / "gradient_census.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = ["# Gradient Census", "", f"Semantic loss: {result['loss']}", f"External autograd MLP shims: {patched}", "", "| group | total | grad != None | nonzero grad | grad None |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {key} | {value['total_parameters']} | {value['grad_non_none_parameters']} | {value['nonzero_grad_parameters']} | {value['grad_none_parameters']} |" for key, value in summary.items()]
    (OUT / "GRADIENT_CENSUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
