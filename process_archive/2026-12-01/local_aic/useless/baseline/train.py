"""Five-epoch frozen-backbone AIC baseline. Execute as python -m baseline.train."""

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import AICDataset, CLASS_NAMES
from .engine import (
    accumulation_steps, lr_factor, make_optimizer, total_optimizer_steps,
    train_epoch, validate,
)
from .model import build_model
from .preflight import require_host_memory

ROOT = Path("/root/autodl-tmp/aic")
BASELINE = ROOT / "code4/baseline"
OUTPUT_DEFAULT = BASELINE / "outputs/frozen_backbone_v1"
EFFECTIVE_BATCH = 8
SEED = 42


def dataset_paths():
    image_dir = ROOT / "train/images"
    mask_dir = ROOT / "train/masks"
    return (
        (image_dir, mask_dir, ROOT / "splits/v1/train.txt"),
        (image_dir, mask_dir, ROOT / "splits/v1/val.txt"),
    )


def make_epoch_row(epoch, train_loss, metrics, lr, allocated, reserved,
                   train_seconds, val_seconds):
    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_mIoU": metrics["mIoU"],
        "val_pixel_accuracy": metrics["pixel_accuracy"],
        "lr": lr,
        "peak_allocated_mib": allocated,
        "peak_reserved_mib": reserved,
        "train_seconds": train_seconds,
        "validation_seconds": val_seconds,
    }
    row.update({
        "iou_" + name.replace(" ", "_"): value
        for name, value in zip(CLASS_NAMES, metrics["per_class_iou"])
    })
    return row


def rng_snapshot(generator):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state(),
    }


def restore_rng(state, generator):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gaussian = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), position,
                         has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator.set_state(state["loader_generator"])


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_miou, report,
                    args, generator):
    payload = {
        "epoch": epoch,
        "best_miou": best_miou,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "pretrained_load": report,
        "rng": rng_snapshot(generator),
        "config": {"batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
                   "epochs": args.epochs, "seed": SEED},
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; start a GPU instance before training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("this baseline requires BF16 support; do not silently switch precision")
    require_host_memory()
    if args.epochs < 1 or args.workers < 0:
        raise ValueError("epochs must be positive and workers nonnegative")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False

    train_paths, val_paths = dataset_paths()
    train_data = AICDataset(*train_paths)
    val_data = AICDataset(*val_paths)
    if (len(train_data), len(val_data)) != (5597, 1399):
        raise RuntimeError("fixed Fold1-4/Fold0 split count changed")
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, generator=generator,
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True,
    )
    model, report = build_model()
    model.cuda()
    optimizer = make_optimizer(model)
    accumulation = accumulation_steps(args.batch_size, EFFECTIVE_BATCH)
    total_steps = total_optimizer_steps(len(train_loader), accumulation, args.epochs)
    scheduler = LambdaLR(
        optimizer, lr_lambda=lambda step: lr_factor(step, total_steps, 100)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_miou = -1.0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["config"]["batch_size"] != args.batch_size or saved["config"]["epochs"] != args.epochs:
            raise ValueError("resume batch size/epoch count must match checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = saved["epoch"]
        best_miou = saved["best_miou"]
        restore_rng(saved["rng"], generator)
    print(json.dumps({
        "train_images": len(train_data), "val_images": len(val_data),
        "micro_batch": args.batch_size, "gradient_accumulation": accumulation,
        "effective_batch": EFFECTIVE_BATCH, "total_optimizer_steps": total_steps,
        "pretrained_load": report,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_parameters": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "gpu": torch.cuda.get_device_name(0),
    }, ensure_ascii=False), flush=True)

    csv_path = args.output_dir / "epoch_metrics.csv"
    for epoch in range(start_epoch, args.epochs):
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler,
                                 accumulation, torch.device("cuda"))
        train_seconds = time.monotonic() - started
        val_started = time.monotonic()
        metrics = validate(model, val_loader, torch.device("cuda"))
        val_seconds = time.monotonic() - val_started
        if metrics["mIoU"] is None:
            raise RuntimeError("validation has no non-ignored pixels")
        row = make_epoch_row(
            epoch + 1, train_loss, metrics, optimizer.param_groups[0]["lr"],
            round(torch.cuda.max_memory_allocated() / 2**20, 1),
            round(torch.cuda.max_memory_reserved() / 2**20, 1),
            round(train_seconds, 2), round(val_seconds, 2),
        )
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        improved = metrics["mIoU"] > best_miou
        best_miou = max(best_miou, metrics["mIoU"])
        save_checkpoint(args.output_dir / "last.pth", model, optimizer, scheduler,
                        epoch + 1, best_miou, report, args, generator)
        if improved:
            save_checkpoint(args.output_dir / "best.pth", model, optimizer, scheduler,
                            epoch + 1, best_miou, report, args, generator)
        (args.output_dir / "last_validation.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
