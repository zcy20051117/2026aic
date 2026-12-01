"""Shared model, data, and loss construction for every v2 GPU workflow."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .frozen_backbone import install_no_grad_vision_trunk
from .injection import freeze_base_parameters, inject_seven_module_lora
from .loss import OfficialMaskedSemanticCriterion
from .sam3_training_compat import install_trainable_vit_mlp


ROOT = Path("/root/autodl-tmp/aic")
PROJECT = ROOT / "code2/lora_v2"
CHECKPOINT = ROOT / "code2/models/sam3_justin331_main/sam3.pt"
SAM3_SOURCE = ROOT / "code2/models/sam3-main"
OUTPUT = PROJECT / "outputs/sam3_lora_v2"
MODULE_MAP = OUTPUT / "preflight/non_backbone_module_map.csv"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def disable_activation_checkpointing(model: nn.Module) -> dict[str, int]:
    changed: Counter[str] = Counter()
    for module in model.modules():
        for attribute in ("act_ckpt", "gradient_checkpointing", "use_act_checkpoint"):
            if hasattr(module, attribute) and bool(getattr(module, attribute)):
                setattr(module, attribute, False)
                changed[attribute] += 1
    return dict(sorted(changed.items()))


def direct_module_wrapper(module: nn.Module):
    """Return a call-through wrapper compatible with SAM3 checkpoint call sites."""
    def call(*args, **kwargs):
        kwargs.pop("act_ckpt_enable", None)
        kwargs.pop("use_reentrant", None)
        return module(*args, **kwargs)
    return call


def install_effective_no_checkpointing(model: nn.Module) -> dict:
    """Disable checkpoint execution while satisfying SAM3 encoder's train assertion."""
    disabled = disable_activation_checkpointing(model)
    import sam3.model.decoder as decoder_module
    import sam3.model.encoder as encoder_module
    import sam3.model.maskformer_segmentation as segmentation_module
    import sam3.model.sam3_image as image_module

    for namespace in (decoder_module, encoder_module, segmentation_module, image_module):
        namespace.activation_ckpt_wrapper = direct_module_wrapper
    sentinels = 0
    sentinel_types = (encoder_module.TransformerEncoder, decoder_module.TransformerDecoder)
    for module in model.modules():
        if isinstance(module, sentinel_types):
            module.use_act_checkpoint = True
            sentinels += 1
    return {
        "disabled_flags": disabled,
        "encoder_assertion_sentinels": sentinels,
        "effective_activation_checkpointing": False,
    }


def load_sample(name: str):
    image = torch.from_numpy(
        np.array(Image.open(ROOT / "train/images" / name).convert("RGB"), dtype=np.float32, copy=True)
    ).permute(2, 0, 1) / 255
    target = torch.from_numpy(
        np.array(Image.open(ROOT / "train/masks" / name), dtype=np.uint8, copy=True)
    )
    return image, target, name


def split_names(kind: str) -> list[str]:
    if kind not in {"train", "val"}:
        raise ValueError("split kind must be train or val")
    names = [line.strip() for line in open(ROOT / f"splits/v1/{kind}.txt") if line.strip()]
    expected = 5597 if kind == "train" else 1399
    if len(names) != expected or len(set(names)) != expected:
        raise RuntimeError(f"{kind} split expected {expected} unique images, got {len(names)}")
    return names


def build_v2_model(device: str = "cuda"):
    from sam3.model_builder import build_sam3_image_model

    rows = list(csv.DictReader(MODULE_MAP.open(newline="", encoding="utf8")))
    model = build_sam3_image_model(
        checkpoint_path=str(CHECKPOINT), load_from_HF=False, device=device,
        eval_mode=False, enable_segmentation=True, enable_inst_interactivity=False, compile=False,
    )
    patched_mlp_count = install_trainable_vit_mlp(model)
    metadata = inject_seven_module_lora(model, rows)
    freeze_base_parameters(model)
    checkpoint_flags = install_effective_no_checkpointing(model)
    install_no_grad_vision_trunk(model)
    return model, metadata, {
        "patched_vit_mlp_count": patched_mlp_count,
        "checkpointing": checkpoint_flags,
    }


def make_criterion(device: str = "cuda"):
    return OfficialMaskedSemanticCriterion(
        {"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0},
        focal=True, focal_alpha=0.6, focal_gamma=2.0, downsample=False,
        presence_head=True, presence_loss=True,
    ).to(device)
