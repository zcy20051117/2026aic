"""Frozen-backbone training and evaluation primitives."""

import math

import torch

from .metrics import summarize_confusion, update_confusion
from .model import set_head_train_mode


def accumulation_steps(micro_batch: int, effective_batch: int = 8) -> int:
    if micro_batch <= 0 or effective_batch % micro_batch:
        raise ValueError("micro batch must be a positive divisor of effective batch")
    return effective_batch // micro_batch


def lr_factor(step: int, total_steps: int, warmup_steps: int = 100) -> float:
    if total_steps <= warmup_steps:
        raise ValueError("total optimizer steps must exceed warmup")
    if step < warmup_steps:
        return max(0.001, (step + 1) / warmup_steps)
    return max(0.0, (total_steps - step) / (total_steps - warmup_steps))


def image_metas(batch_size: int):
    return [
        {
            "ori_shape": (1024, 1024, 3),
            "img_shape": (1024, 1024, 3),
            "pad_shape": (1024, 1024, 3),
            "flip": False,
            "flip_direction": None,
        }
        for _ in range(batch_size)
    ]


def forward_loss(model, images, target, metas):
    # The frozen InternImage runs in FP32, keeping DCNv3 away from BF16 kernels.
    with torch.no_grad():
        features = model.extract_feat(images)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
        components = model._decode_head_forward_train(features, metas, target)
        if model.with_auxiliary_head:
            components.update(model._auxiliary_head_forward_train(features, metas, target))
        losses = [value.mean() for key, value in components.items() if "loss" in key]
        if not losses:
            raise RuntimeError("segmentor did not return a loss")
        total = sum(losses)
    scalars = {key: float(value.detach().mean()) for key, value in components.items()}
    return total, scalars


def make_optimizer(model, learning_rate: float = 1e-4, weight_decay: float = 0.05):
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable segmentation-head parameters")
    return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)


def train_epoch(model, loader, optimizer, scheduler, accumulation: int, device):
    set_head_train_mode(model)
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    total_images = 0
    group_start = 0
    for index, (images, target, _) in enumerate(loader):
        if index == group_start:
            group_size = min(accumulation, len(loader) - group_start)
            group_images = min(
                group_size * loader.batch_size,
                len(loader.dataset) - group_start * loader.batch_size,
            )
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        loss, _ = forward_loss(model, images, target, image_metas(images.shape[0]))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at microbatch {index}")
        (loss * images.shape[0] / group_images).backward()
        running_loss += float(loss.detach()) * images.shape[0]
        total_images += images.shape[0]
        if index + 1 == group_start + group_size:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=0.1,
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            group_start = index + 1
        if (index + 1) % 50 == 0 or index + 1 == len(loader):
            print(f"train progress: {index + 1}/{len(loader)} microbatches", flush=True)
    return running_loss / total_images


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    confusion = torch.zeros((8, 8), dtype=torch.int64)
    for images, target, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model.encode_decode(images, image_metas(images.shape[0]))
        prediction = logits.argmax(dim=1).cpu()
        update_confusion(confusion, prediction, target[:, 0])
    return summarize_confusion(confusion)


def total_optimizer_steps(loader_length: int, accumulation: int, epochs: int) -> int:
    return epochs * math.ceil(loader_length / accumulation)
