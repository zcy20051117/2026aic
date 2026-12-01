"""Continue the frozen-backbone baseline from its best model with barren CE weight 2."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from .data import AICDataset
from .engine import (
    accumulation_steps, forward_loss, image_metas, make_optimizer,
    total_optimizer_steps, train_epoch, validate,
)
from .model import build_model, set_head_train_mode
from .preflight import require_host_memory
from .smoke import gradient_report
from .train import ROOT, dataset_paths, make_epoch_row, save_checkpoint
from .trainadd_data import build_combined_train_data
from .weighted_experiment import (
    BARREN_CLASS_WEIGHTS, EarlyStopper, barren_precision_recall,
    configure_class_weights, finetune_lr_factor, load_model_only,
)


CODE4 = Path("/root/autodl-tmp/aic/code4")
SOURCE = CODE4 / "baseline/outputs/batch8_epoch50/best.pth"
OUTPUT = CODE4 / "baseline/outputs/barren_weight2_from_best"
EFFECTIVE_BATCH = 8
SEED = 42


def check_environment():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a CUDA GPU with BF16 support is required")
    require_host_memory()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def make_loaders(batch_size, workers, smoke_only, include_trainadd=False):
    train_paths, val_paths = dataset_paths()
    if include_trainadd:
        added_paths = (
            ROOT / "trainadd", ROOT / "train/masks", ROOT / "splits/v1/trainadd.txt"
        )
        train_data = build_combined_train_data(train_paths, added_paths)
    else:
        train_data = AICDataset(*train_paths)
    val_data = AICDataset(*val_paths)
    expected_train = 6624 if include_trainadd else 5597
    if (len(train_data), len(val_data)) != (expected_train, 1399):
        raise RuntimeError("fixed Fold1-4/Fold0 split count changed")
    if smoke_only:
        indices = list(range(batch_size))
        if include_trainadd:
            indices[-1] = 5597
        train_data = Subset(train_data, indices)
        val_data = Subset(val_data, range(2))
        workers = 0
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=not smoke_only,
        num_workers=workers, pin_memory=True, generator=generator,
    )
    val_loader = DataLoader(
        val_data, batch_size=min(batch_size, 2) if smoke_only else batch_size,
        shuffle=False, num_workers=workers, pin_memory=True,
    )
    return train_loader, val_loader, generator


def run_smoke(model, train_loader, val_loader, optimizer, source_report):
    torch.cuda.reset_peak_memory_stats()
    set_head_train_mode(model)
    images, target, names = next(iter(train_loader))
    images = images.cuda(non_blocking=True)
    target = target.cuda(non_blocking=True)
    loss, components = forward_loss(model, images, target, image_metas(len(names)))
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("non-finite weighted smoke loss")
    loss.backward()
    head_gradients = gradient_report(model)
    backbone_gradients = sum(p.grad is not None for p in model.backbone.parameters())
    if backbone_gradients:
        raise RuntimeError("frozen backbone received gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    del images, target, loss
    metrics = validate(model, val_loader, torch.device("cuda"))
    print(json.dumps({
        "status": "WEIGHTED_SMOKE_OK",
        "train_names": list(names), "loss_components": components,
        "head_gradient_tensors": head_gradients,
        "backbone_gradient_tensors": backbone_gradients,
        "class_weights": BARREN_CLASS_WEIGHTS,
        "source": source_report,
        "val_images": 2, "val_mIoU": metrics["mIoU"],
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--trainadd", action="store_true",
                        help="include trainadd.txt images using original train masks")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0 or args.learning_rate <= 0:
        parser.error("epochs and learning rate must be positive; workers must be nonnegative")
    if not args.init_from.is_file():
        parser.error(f"initial checkpoint does not exist: {args.init_from}")
    if not args.smoke_only and args.output_dir.exists() and list(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty; refusing to overwrite: {args.output_dir}")
    check_environment()
    train_loader, val_loader, generator = make_loaders(
        args.batch_size, args.workers, args.smoke_only, args.trainadd
    )
    model, ade_report = build_model()
    source_report = load_model_only(model, args.init_from)
    configure_class_weights(model)
    model.cuda()
    optimizer = make_optimizer(model, learning_rate=args.learning_rate)
    if args.smoke_only:
        run_smoke(model, train_loader, val_loader, optimizer, source_report)
        return 0
    accumulation = accumulation_steps(args.batch_size, EFFECTIVE_BATCH)
    total_steps = total_optimizer_steps(len(train_loader), accumulation, args.epochs)
    scheduler = LambdaLR(
        optimizer, lr_lambda=lambda step: finetune_lr_factor(step, total_steps)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiment.json").write_text(json.dumps({
        "source": source_report, "ade_load": ade_report,
        "class_weights": BARREN_CLASS_WEIGHTS, "ignore_index": 255,
        "learning_rate": args.learning_rate, "epochs": args.epochs,
        "batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
        "patience": args.patience, "seed": SEED,
        "trainadd": args.trainadd, "train_images": len(train_loader.dataset),
        "selection_metric": "plain_fold0_mIoU", "train_augmentation": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "WEIGHTED_TRAIN_START", "source": source_report,
        "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
        "trainadd": args.trainadd,
        "batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
        "class_weights": BARREN_CLASS_WEIGHTS,
    }, ensure_ascii=False), flush=True)
    stopper = EarlyStopper(patience=args.patience)
    csv_path = args.output_dir / "epoch_metrics.csv"
    for epoch in range(1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        loss = train_epoch(model, train_loader, optimizer, scheduler, accumulation,
                           torch.device("cuda"))
        train_seconds = time.monotonic() - start
        start = time.monotonic()
        metrics = validate(model, val_loader, torch.device("cuda"))
        val_seconds = time.monotonic() - start
        if metrics["mIoU"] is None:
            raise RuntimeError("validation has no non-ignored pixels")
        improved, should_stop = stopper.update(metrics["mIoU"])
        row = make_epoch_row(
            epoch, loss, metrics, optimizer.param_groups[0]["lr"],
            round(torch.cuda.max_memory_allocated() / 2**20, 1),
            round(torch.cuda.max_memory_reserved() / 2**20, 1),
            round(train_seconds, 2), round(val_seconds, 2),
        )
        row.update(barren_precision_recall(metrics))
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        report = {**source_report, "class_weights": BARREN_CLASS_WEIGHTS,
                  "learning_rate": args.learning_rate}
        save_checkpoint(args.output_dir / "last.pth", model, optimizer, scheduler,
                        epoch, stopper.best, report, args, generator)
        if improved:
            save_checkpoint(args.output_dir / "best.pth", model, optimizer, scheduler,
                            epoch, stopper.best, report, args, generator)
            (args.output_dir / "best_validation.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        (args.output_dir / "last_validation.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if should_stop:
            print(json.dumps({"status": "EARLY_STOP", "epoch": epoch,
                              "best_mIoU": stopper.best}, ensure_ascii=False), flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
