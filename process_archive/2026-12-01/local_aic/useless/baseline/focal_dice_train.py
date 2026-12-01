"""Five-epoch frozen-backbone Focal CE + barren Dice experiment, no augmentation."""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from .barren_dice import BarrenDiceLoss
from .data import AICDataset
from .engine import (accumulation_steps, forward_loss, image_metas, make_optimizer,
                     total_optimizer_steps, train_epoch, validate)
from .focal_ce import FocalCrossEntropyLoss
from .model import build_model, set_head_train_mode
from .smoke import gradient_report
from .train import dataset_paths, make_epoch_row, rng_snapshot
from .weighted_experiment import (BARREN_CLASS_WEIGHTS, EarlyStopper,
                                  barren_precision_recall, finetune_lr_factor,
                                  load_model_only)
from .weighted_train import check_environment


CODE4 = Path("/root/autodl-tmp/aic/code4")
SOURCE = CODE4 / "baseline/outputs/barren_weight2_from_best/best.pth"
OUTPUT = CODE4 / "baseline/outputs/barren_focalce_dice_from_weight2"
SEED = 42
EFFECTIVE_BATCH = 8
class DualBest:
    def __init__(self, patience=4):
        self.best_miou = -float("inf")
        self.barren_stopper = EarlyStopper(patience=patience)

    @property
    def best_barren_iou(self):
        return self.barren_stopper.best

    @property
    def bad_epochs(self):
        return self.barren_stopper.bad_epochs

    def update(self, miou, barren_iou):
        if miou is None or barren_iou is None:
            raise ValueError("validation mIoU and barren IoU must be defined")
        miou_improved = miou > self.best_miou
        if miou_improved:
            self.best_miou = miou
        barren_improved, should_stop = self.barren_stopper.update(barren_iou)
        return miou_improved, barren_improved, should_stop


def attach_focal_dice(model):
    if isinstance(model.decode_head.loss_decode, nn.ModuleList):
        raise ValueError("expected one original decode loss before replacement")
    model.decode_head.loss_decode = nn.ModuleList([
        FocalCrossEntropyLoss(gamma=2, class_weight=BARREN_CLASS_WEIGHTS,
                              loss_weight=1.0),
        BarrenDiceLoss(loss_weight=0.5),
    ])
    model.auxiliary_head.loss_decode = FocalCrossEntropyLoss(
        gamma=2, class_weight=BARREN_CLASS_WEIGHTS, loss_weight=0.4,
    )
    return model


def make_loaders(batch_size, workers, smoke_only):
    train_paths, val_paths = dataset_paths()
    train_data = AICDataset(*train_paths)
    val_data = AICDataset(*val_paths)
    if set(train_data.names) & set(val_data.names):
        raise RuntimeError("training and Fold0 validation names overlap")
    if smoke_only:
        train_data = Subset(train_data, range(batch_size))
        val_data = Subset(val_data, range(2))
        workers = 0
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=not smoke_only,
        num_workers=workers, pin_memory=True, generator=generator,
    )
    val_loader = DataLoader(
        val_data, batch_size=2 if smoke_only else batch_size,
        shuffle=False, num_workers=workers, pin_memory=True,
    )
    return train_loader, val_loader, generator


def save_checkpoint(path, model, optimizer, scheduler, epoch, selector,
                    source_report, args, generator, metric):
    payload = {
        "epoch": epoch, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "best_miou": selector.best_miou, "best_barren_iou": selector.best_barren_iou,
        "barren_bad_epochs": selector.bad_epochs, "selection_metric": metric,
        "source": source_report, "rng": rng_snapshot(generator),
        "config": {"batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
                   "epochs": args.epochs, "seed": SEED, "learning_rate": args.learning_rate,
                   "gamma": 2.0, "dice_coefficient": 0.5,
                   "class_weights": BARREN_CLASS_WEIGHTS},
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def run_smoke(model, train_loader, val_loader, optimizer, source_report):
    torch.cuda.reset_peak_memory_stats()
    set_head_train_mode(model)
    images, target, names = next(iter(train_loader))
    images = images.cuda(non_blocking=True)
    target = target.cuda(non_blocking=True)
    loss, components = forward_loss(model, images, target, image_metas(len(names)))
    expected = {"decode.loss_focal_ce", "decode.loss_barren_dice", "aux.loss_focal_ce"}
    if not bool(torch.isfinite(loss)) or not expected.issubset(components):
        raise RuntimeError(f"non-finite loss or missing expected components: {components}")
    loss.backward()
    head_gradients = gradient_report(model)
    backbone_gradients = sum(p.grad is not None for p in model.backbone.parameters())
    if backbone_gradients or not head_gradients:
        raise RuntimeError("unexpected frozen-backbone/head gradient state")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    del images, target, loss
    metrics = validate(model, val_loader, torch.device("cuda"))
    print(json.dumps({
        "status": "FOCAL_DICE_SMOKE_OK", "source": source_report,
        "train_names": list(names), "loss_components": components,
        "head_gradient_tensors": head_gradients,
        "backbone_gradient_tensors": backbone_gradients,
        "val_images": 2, "val_mIoU": metrics["mIoU"],
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0 or args.learning_rate <= 0 or args.patience < 1:
        parser.error("invalid epochs, workers, learning rate or patience")
    if not args.init_from.is_file():
        parser.error(f"missing source checkpoint: {args.init_from}")
    if not args.smoke_only and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"refusing to overwrite nonempty output: {args.output_dir}")
    check_environment()
    train_loader, val_loader, generator = make_loaders(
        args.batch_size, args.workers, args.smoke_only,
    )
    model, ade_report = build_model()
    source_report = load_model_only(model, args.init_from)
    attach_focal_dice(model)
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
        "source": source_report, "ade_load": ade_report,
        "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
        "train_sampler": "uniform_shuffle", "train_augmentation": False,
        "copy_paste": False, "seed": SEED,
        "class_weights": BARREN_CLASS_WEIGHTS, "ignore_index": 255,
        "main_loss": "weighted_multiclass_FocalCE_gamma2 + 0.5*barren_SoftDice",
        "auxiliary_loss": "0.4*weighted_multiclass_FocalCE_gamma2",
        "focal_reduction": "sum_valid_pixel_losses / valid_pixel_count",
        "learning_rate": args.learning_rate, "final_learning_rate": args.learning_rate / 10,
        "optimizer": "AdamW", "weight_decay": 0.05, "epochs": args.epochs,
        "batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
        "patience": args.patience, "early_stop_metric": "plain_fold0_barren_iou",
        "best_checkpoints": ["best_miou.pth", "best_barren_iou.pth"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "FOCAL_DICE_TRAIN_START", "source": source_report,
                      "train_images": 5597, "val_images": 1399,
                      "batch_size": args.batch_size, "effective_batch": EFFECTIVE_BATCH,
                      "epochs": args.epochs}, ensure_ascii=False), flush=True)
    selector = DualBest(patience=args.patience)
    csv_path = args.output_dir / "epoch_metrics.csv"
    for epoch in range(1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        loss = train_epoch(model, train_loader, optimizer, scheduler, accumulation,
                           torch.device("cuda"))
        train_seconds = time.monotonic() - started
        started = time.monotonic()
        metrics = validate(model, val_loader, torch.device("cuda"))
        val_seconds = time.monotonic() - started
        miou_improved, barren_improved, should_stop = selector.update(
            metrics["mIoU"], metrics["per_class_iou"][4],
        )
        row = make_epoch_row(
            epoch, loss, metrics, optimizer.param_groups[0]["lr"],
            round(torch.cuda.max_memory_allocated() / 2**20, 1),
            round(torch.cuda.max_memory_reserved() / 2**20, 1),
            round(train_seconds, 2), round(val_seconds, 2),
        )
        row.update(barren_precision_recall(metrics))
        row["best_miou"] = selector.best_miou
        row["best_barren_iou"] = selector.best_barren_iou
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        save_checkpoint(args.output_dir / "last.pth", model, optimizer, scheduler,
                        epoch, selector, source_report, args, generator, "last")
        if miou_improved:
            save_checkpoint(args.output_dir / "best_miou.pth", model, optimizer,
                            scheduler, epoch, selector, source_report, args,
                            generator, "plain_fold0_mIoU")
            (args.output_dir / "best_validation_miou.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if barren_improved:
            save_checkpoint(args.output_dir / "best_barren_iou.pth", model, optimizer,
                            scheduler, epoch, selector, source_report, args,
                            generator, "plain_fold0_barren_iou")
            (args.output_dir / "best_validation_barren.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.output_dir / "last_validation.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        if should_stop:
            print(json.dumps({"status": "EARLY_STOP", "epoch": epoch,
                              "best_barren_iou": selector.best_barren_iou,
                              "best_miou": selector.best_miou}), flush=True)
            break
    print(json.dumps({"status": "FOCAL_DICE_TRAIN_FINISHED",
                      "best_miou": selector.best_miou,
                      "best_barren_iou": selector.best_barren_iou}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
