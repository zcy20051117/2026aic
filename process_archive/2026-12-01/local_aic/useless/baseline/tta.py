"""Deterministic 1024-pixel test-time augmentation for AIC validation."""

import torch

from .engine import image_metas
from .metrics import summarize_confusion, update_confusion


FLIPS = ((), (-1,), (-2,), (-2, -1))
BRIGHTNESS_FACTORS = (1.0, 0.9, 1.1)
MODE_NAMES = ("plain", "flips", "flips_brightness")
MEAN = (123.675, 116.28, 103.53)
STD = (58.395, 57.12, 57.375)


def brightness_normalized(images: torch.Tensor, factor: float):
    if factor == 1.0:
        return images
    mean = images.new_tensor(MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(STD).view(1, 3, 1, 1)
    rgb = (images * std + mean).mul(factor).clamp_(0, 255)
    return (rgb - mean) / std


@torch.inference_mode()
def predict_all_modes(model, images: torch.Tensor, metas):
    plain = None
    flip_sum = None
    full_sum = None
    for factor in BRIGHTNESS_FACTORS:
        adjusted = brightness_normalized(images, factor)
        for dims in FLIPS:
            view = adjusted.flip(dims) if dims else adjusted
            logits = model.encode_decode(view, metas)
            if logits.shape[0] != images.shape[0] or logits.shape[-2:] != images.shape[-2:]:
                raise ValueError("TTA logits do not match input image dimensions")
            probability = logits.float().softmax(dim=1)
            if dims:
                probability = probability.flip(dims)
            if factor == 1.0:
                if not dims:
                    plain = probability.argmax(dim=1)
                    flip_sum = probability
                else:
                    flip_sum += probability
            else:
                if full_sum is None:
                    full_sum = flip_sum.clone()
                full_sum += probability
            del logits, probability
    return {
        "plain": plain,
        "flips": flip_sum.argmax(dim=1),
        "flips_brightness": full_sum.argmax(dim=1),
    }


@torch.inference_mode()
def evaluate_all_modes(model, loader, device):
    model.eval()
    confusions = {name: torch.zeros((8, 8), dtype=torch.int64) for name in MODE_NAMES}
    for index, (images, target, _) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        predictions = predict_all_modes(model, images, image_metas(images.shape[0]))
        for name, prediction in predictions.items():
            update_confusion(confusions[name], prediction.cpu(), target[:, 0])
        if index % 20 == 0 or index == len(loader):
            print(f"TTA progress: {index}/{len(loader)} batches", flush=True)
    return {name: summarize_confusion(confusion) for name, confusion in confusions.items()}
