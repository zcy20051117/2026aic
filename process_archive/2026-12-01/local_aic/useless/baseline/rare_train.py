"""Frozen-backbone barren quota experiment; run as python -m baseline.rare_train."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from .data import AICDataset
from .engine import accumulation_steps, make_optimizer, total_optimizer_steps, train_epoch, validate
from .model import build_model
from .rare_sampling import BarrenQuotaSampler, classify_barren_indices
from .train import dataset_paths, make_epoch_row, rng_snapshot
from .weighted_experiment import (
    BARREN_CLASS_WEIGHTS, EarlyStopper, barren_precision_recall,
    configure_class_weights, finetune_lr_factor, load_model_only,
)
from .weighted_train import check_environment, run_smoke


CODE4 = Path("/root/autodl-tmp/aic/code4")
SOURCE = CODE4 / "baseline/outputs/batch8_epoch50/best.pth"
OUTPUT = CODE4 / "baseline/outputs/barren_sampling30_weight2_from_best"
SEED = 42
EFFECTIVE_BATCH = 8
BARREN_FRACTION = 0.30


def validate_split_pools(train_names, val_names, barren, other):
    if set(train_names) & set(val_names):
        raise ValueError("train and Fold0 validation splits overlap")
    if set(barren) & set(other) or set(barren) | set(other) != set(range(len(train_names))):
        raise ValueError("barren/non-barren pools do not partition training split")


def barren_selection_score(metrics):
    score = metrics["per_class_iou"][4]
    if score is None or not 0 <= score <= 1:
        raise ValueError("Fold0 barren IoU is unavailable or invalid")
    return score


def make_loaders(batch_size, workers, smoke_only):
    train_paths, val_paths = dataset_paths()
    train_data = AICDataset(*train_paths)
    val_data = AICDataset(*val_paths)
    if (len(train_data), len(val_data)) != (5597, 1399):
        raise RuntimeError("fixed Fold1-4/Fold0 split count changed")
    barren, other = classify_barren_indices(train_data.mask_dir, train_data.names)
    validate_split_pools(train_data.names, val_data.names, barren, other)
    if (len(barren), len(other)) != (878, 4719):
        raise RuntimeError(f"barren pool count differs from audited split: {len(barren)}, {len(other)}")
    sampler = BarrenQuotaSampler(barren, other, len(train_data), BARREN_FRACTION, SEED)
    if smoke_only:
        train_data = Subset(train_data, list(sampler)[:batch_size])
        val_data = Subset(val_data, range(2))
        workers = 0
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=False,
                                  num_workers=0, pin_memory=True)
    else:
        train_loader = DataLoader(train_data, batch_size=batch_size, sampler=sampler,
                                  num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=2 if smoke_only else batch_size,
                            shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, sampler, barren, other


def save_rare_checkpoint(path, model, optimizer, scheduler, epoch, stopper, source,
                         args, generator):
    payload = {
        "epoch": epoch, "best_barren_iou": stopper.best,
        "bad_epochs": stopper.bad_epochs, "selection_metric": "plain_fold0_barren_iou",
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "source": source,
        "rng": rng_snapshot(generator),
        "config": {"batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
                   "epochs": args.epochs, "seed": SEED, "barren_fraction": BARREN_FRACTION,
                   "learning_rate": args.learning_rate},
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0 or args.learning_rate <= 0 or args.patience < 1:
        parser.error("invalid epoch, worker, learning rate or patience setting")
    if not args.scan_only and not args.init_from.is_file():
        parser.error(f"missing initial checkpoint: {args.init_from}")
    if not (args.scan_only or args.smoke_only) and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"refusing to overwrite nonempty output directory: {args.output_dir}")
    if not args.scan_only:
        check_environment()
    train_loader, val_loader, sampler, barren, other = make_loaders(
        args.batch_size, args.workers, args.smoke_only if not args.scan_only else True
    )
    sample_summary = {
        "train_images": sampler.total, "validation_images": 1399,
        "barren_pool": len(barren), "other_pool": len(other),
        "draws_per_epoch": sampler.total, "barren_draws": sampler.barren_draws,
        "other_draws": sampler.total - sampler.barren_draws,
        "barren_fraction": BARREN_FRACTION, "replacement": True,
        "seed": SEED, "raw_barren_label": 5, "model_barren_class": 4,
    }
    if args.scan_only:
        print(json.dumps({"status": "SAMPLER_SCAN_OK", **sample_summary}), flush=True)
        return 0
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
    scheduler = LambdaLR(optimizer, lr_lambda=lambda step: finetune_lr_factor(step, total_steps))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "experiment.json").write_text(json.dumps({
        **sample_summary, "source": source_report, "ade_load": ade_report,
        "class_weights": BARREN_CLASS_WEIGHTS, "ignore_index": 255,
        "learning_rate": args.learning_rate, "final_learning_rate": args.learning_rate / 10,
        "weight_decay": 0.05, "optimizer": "AdamW", "epochs": args.epochs,
        "batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
        "patience": args.patience, "selection_metric": "plain_fold0_barren_iou",
        "train_augmentation": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "RARE_TRAIN_START", **sample_summary,
                      "source": source_report}, ensure_ascii=False), flush=True)
    stopper = EarlyStopper(patience=args.patience)
    csv_path = args.output_dir / "epoch_metrics.csv"
    generator = torch.Generator().manual_seed(SEED)
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch - 1)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        loss = train_epoch(model, train_loader, optimizer, scheduler, accumulation,
                           torch.device("cuda"))
        train_seconds = time.monotonic() - started
        started = time.monotonic()
        metrics = validate(model, val_loader, torch.device("cuda"))
        val_seconds = time.monotonic() - started
        score = barren_selection_score(metrics)
        improved, should_stop = stopper.update(score)
        row = make_epoch_row(
            epoch, loss, metrics, optimizer.param_groups[0]["lr"],
            round(torch.cuda.max_memory_allocated() / 2**20, 1),
            round(torch.cuda.max_memory_reserved() / 2**20, 1),
            round(train_seconds, 2), round(val_seconds, 2),
        )
        row.update(barren_precision_recall(metrics))
        row["selection_score_barren_iou"] = score
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        save_rare_checkpoint(args.output_dir / "last.pth", model, optimizer, scheduler,
                             epoch, stopper, source_report, args, generator)
        if improved:
            save_rare_checkpoint(args.output_dir / "best.pth", model, optimizer, scheduler,
                                 epoch, stopper, source_report, args, generator)
            (args.output_dir / "best_validation.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "last_validation.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if should_stop:
            print(json.dumps({"status": "EARLY_STOP", "epoch": epoch,
                              "best_barren_iou": stopper.best}), flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
