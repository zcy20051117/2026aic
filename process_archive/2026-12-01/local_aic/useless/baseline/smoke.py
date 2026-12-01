"""One real train step and two Fold0 validation images at a chosen microbatch."""

import argparse
import json
import sys
from torch.utils.data import DataLoader, Subset
import torch

from .data import AICDataset
from .engine import forward_loss, image_metas, make_optimizer, validate
from .model import build_model
from .preflight import require_host_memory
from .train import dataset_paths


def gradient_report(model):
    gradients = [p.grad for p in model.parameters()
                 if p.requires_grad and p.grad is not None]
    if not gradients:
        raise RuntimeError("no trainable head gradients")
    if any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise FloatingPointError("non-finite trainable head gradient")
    return len(gradients)


def run(batch_size: int):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU with BF16 support is required for smoke test")
    require_host_memory()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    train_paths, val_paths = dataset_paths()
    train_data = AICDataset(*train_paths)
    val_data = AICDataset(*val_paths)
    train_loader = DataLoader(Subset(train_data, range(batch_size)), batch_size=batch_size,
                              shuffle=False, num_workers=0, pin_memory=True)
    val_loader = DataLoader(Subset(val_data, range(2)), batch_size=min(batch_size, 2),
                            shuffle=False, num_workers=0, pin_memory=True)
    model, report = build_model()
    model.cuda()
    model.train()
    model.backbone.eval()
    optimizer = make_optimizer(model)
    images, target, names = next(iter(train_loader))
    images = images.cuda(non_blocking=True)
    target = target.cuda(non_blocking=True)
    loss, components = forward_loss(model, images, target, image_metas(batch_size))
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite smoke loss")
    loss.backward()
    head_gradients = gradient_report(model)
    backbone_gradients = sum(p.grad is not None for p in model.backbone.parameters())
    if head_gradients == 0 or backbone_gradients:
        raise RuntimeError("frozen-backbone gradient check failed")
    optimizer.step()
    del images, target, loss
    metrics = validate(model, val_loader, torch.device("cuda"))
    result = {
        "status": "SMOKE_OK", "batch_size": batch_size, "train_names": list(names),
        "loss_components": components, "head_gradient_tensors": head_gradients,
        "backbone_gradient_tensors": backbone_gradients, "val_images": 2,
        "val_mIoU": metrics["mIoU"], "val_pixel_accuracy": metrics["pixel_accuracy"],
        "val_per_class_iou": metrics["per_class_iou"], "checkpoint_load": report,
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), required=True)
    args = parser.parse_args(argv)
    try:
        run(args.batch_size)
    except torch.cuda.OutOfMemoryError as error:
        print(f"SMOKE_OOM batch_size={args.batch_size}: {error}", file=sys.stderr, flush=True)
        return 42
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            print(f"SMOKE_OOM batch_size={args.batch_size}: {error}", file=sys.stderr, flush=True)
            return 42
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
