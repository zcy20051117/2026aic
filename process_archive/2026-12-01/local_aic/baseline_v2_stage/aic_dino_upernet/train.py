from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data.constants import CLASS_NAMES
from .data.dataset import AICDataset, build_records
from .engine.optim import PolynomialWarmupScheduler, build_adamw
from .losses.semantic import CLASS_WEIGHTS, LOSS_COEFFICIENTS, SemanticCriterion
from .metrics.confusion import ConfusionMatrix8
from .runtime import build_model, load_config, seed_all, seed_worker


def make_loader(dataset: AICDataset, batch_size: int, workers: int, seed: int, *, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      num_workers=workers, worker_init_fn=seed_worker, generator=generator,
                      pin_memory=True, persistent_workers=False)


def run_epoch(model, loader, criterion, device, *, optimizer=None, scheduler=None, clip_norm=1.0, bf16=True, label="train", require_all_classes=True):
    training = optimizer is not None
    model.train(training)
    metrics = ConfusionMatrix8() if not training else None
    sums = Counter()
    total = 0
    source_counts = Counter()
    source_loss_sums = Counter()
    bar = tqdm(loader, desc=label, dynamic_ncols=True)
    for batch in bar:
        images = batch["image"].to(device, non_blocking=True)
        target = batch["semantic"].to(device, non_blocking=True)
        sources = list(batch["source"])
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(images)
            loss, details = criterion(logits, target, sources, training=training)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {label} loss")
            if training:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    (parameter for parameter in model.parameters() if parameter.requires_grad), clip_norm,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                scheduler.step()
        count = images.shape[0]
        total += count
        key = "trainloss" if training else "valloss"
        sums[key] += details[key] * count
        for name in LOSS_COEFFICIENTS:
            sums[name] += details[name] * count
        for source in ("original", "trainadd"):
            source_counts[source] += details[f"{source}_count"]
            source_loss_sums[source] += details[f"{source}_loss"] * details[f"{source}_count"]
        if not training:
            with torch.no_grad():
                prediction = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False).argmax(1)
                for true, pred in zip(target, prediction, strict=True):
                    metrics.update(true.cpu().numpy(), pred.cpu().numpy())
        postfix = {key: f"{sums[key] / total:.4f}"}
        if training:
            postfix["lr"] = f"{scheduler.get_last_lr()[0]:.2e}"
            postfix["grad"] = f"{float(grad_norm):.2f}"
        bar.set_postfix(postfix)
    result = {name: sums[name] / total for name in (["trainloss" if training else "valloss"] + list(LOSS_COEFFICIENTS))}
    for source in ("original", "trainadd"):
        result[f"{source}_count"] = source_counts[source]
        result[f"{source}_loss"] = source_loss_sums[source] / source_counts[source] if source_counts[source] else 0.0
    if training:
        result["learning_rate"] = scheduler.get_last_lr()[0]
    else:
        result.update(metrics.compute(require_all_classes=require_all_classes))
    return result


def checkpoint_state(model, optimizer, scheduler, epoch: int, best_miou: float, bad_epochs: int, config: dict):
    downstream = {key: value.detach().cpu() for key, value in model.state_dict().items() if not key.startswith("adapter.backbone.")}
    return {
        "epoch": epoch, "model": downstream, "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "best_miou": best_miou, "bad_epochs": bad_epochs,
        "config": config, "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
    }


def save_atomic(payload, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def output_row(epoch: int, train: dict, val: dict) -> dict:
    row = {"epoch": epoch, "learning_rate": train["learning_rate"],
           "trainloss": train["trainloss"], "valloss": val["valloss"],
           "miou": val["miou"], "pixel_accuracy": val["pixel_accuracy"]}
    for source in ("original", "trainadd"):
        row[f"train_{source}_loss"] = train[f"{source}_loss"]
        row[f"train_{source}_count"] = train[f"{source}_count"]
    for part in LOSS_COEFFICIENTS:
        row[f"train_{part}"] = train[part]
        row[f"val_{part}"] = val[part]
    for index, name in enumerate(CLASS_NAMES):
        row[f"{name}_iou"] = val["per_class_iou"][index]
        row[f"{name}_precision"] = val["per_class_precision"][index]
        row[f"{name}_recall"] = val["per_class_recall"][index]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_v2.yaml")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for formal training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The available GPU does not support BF16")
    if config["loss"]["class_weights"] != list(CLASS_WEIGHTS) or config["loss"]["coefficients"] != LOSS_COEFFICIENTS:
        raise ValueError("Loss config differs from the verified semantic criterion")
    seed_all(int(config["seed"]))
    records, val_records = build_records(config["data"])
    if len(records) != 6488 or len(val_records) != 1368:
        raise ValueError("Dataset count mismatch")
    batch_size = int(config["training"]["batch_size"])
    steps_per_epoch = math.ceil(len(records) / batch_size)
    max_epochs = int(config["training"]["max_epochs"])
    warmup_epochs = int(config["training"]["warmup_epochs"])
    output = Path(config["training"]["output_dir"])
    if output.exists() and args.resume is None:
        raise FileExistsError(f"Output already exists; use --resume or a new output_dir: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    (output / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model = build_model(config).cuda()
    if any(parameter.requires_grad for parameter in model.adapter.backbone.parameters()):
        raise RuntimeError("DINOv3 backbone is not frozen")
    criterion = SemanticCriterion(hard_weight=float(config["data"]["hard_source_weight"])).cuda()
    optimizer = build_adamw(model, learning_rate=float(config["training"]["learning_rate"]), weight_decay=float(config["training"]["weight_decay"]))
    scheduler = PolynomialWarmupScheduler(
        optimizer, total_steps=max_epochs * steps_per_epoch, warmup_steps=warmup_epochs * steps_per_epoch,
        warmup_start_factor=float(config["training"]["warmup_start_factor"]),
        power=float(config["training"]["poly_power"]), min_learning_rate=float(config["training"]["min_learning_rate"]),
    )
    start_epoch, best_miou, bad_epochs = 1, -1.0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("Resume configuration differs from checkpoint")
        loaded = model.load_state_dict(saved["model"], strict=False)
        if loaded.unexpected_keys or any(not key.startswith("adapter.backbone.") for key in loaded.missing_keys):
            raise RuntimeError(f"Checkpoint key mismatch: {loaded}")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start_epoch = int(saved["epoch"]) + 1
        best_miou, bad_epochs = float(saved["best_miou"]), int(saved["bad_epochs"])
    workers = int(config["training"]["num_workers"])
    train_dataset = AICDataset(records, augment=True)
    val_loader = make_loader(AICDataset(val_records, augment=False), int(config["training"]["val_batch_size"]), workers, int(config["seed"]), shuffle=False)
    csv_path = output / "epoch_metrics.csv"
    for epoch in range(start_epoch, max_epochs + 1):
        train_loader = make_loader(train_dataset, batch_size, workers, int(config["seed"]) + epoch, shuffle=True)
        train = run_epoch(model, train_loader, criterion, "cuda", optimizer=optimizer, scheduler=scheduler,
                          clip_norm=float(config["training"]["gradient_clip_norm"]), bf16=bool(config["training"]["bf16"]), label=f"train {epoch}/{max_epochs}")
        if (train["original_count"], train["trainadd_count"]) != (5464, 1024):
            raise RuntimeError("An epoch did not use every source record once")
        val = run_epoch(model, val_loader, criterion, "cuda", bf16=bool(config["training"]["bf16"]), label=f"val {epoch}/{max_epochs}")
        row = output_row(epoch, train, val)
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        improved = val["miou"] > best_miou
        if improved:
            best_miou, bad_epochs = val["miou"], 0
            save_atomic({"epoch": epoch, "miou": best_miou,
                         "model": {key: value.detach().cpu() for key, value in model.state_dict().items() if not key.startswith("adapter.backbone.")},
                         "config": config}, output / "checkpoints" / "best.pth")
        elif epoch > warmup_epochs:
            bad_epochs += 1
        save_atomic(checkpoint_state(model, optimizer, scheduler, epoch, best_miou, bad_epochs, config), output / "checkpoints" / "last.pth")
        print(f"epoch={epoch} trainloss={train['trainloss']:.5f} valloss={val['valloss']:.5f} val_miou={val['miou']:.5f} best={best_miou:.5f} bad={bad_epochs}", flush=True)
        class_iou = "  ".join(f"{name}={val['per_class_iou'][index]:.4f}" for index, name in enumerate(CLASS_NAMES))
        print(f"val_class_iou: {class_iou}", flush=True)
        if epoch > warmup_epochs and bad_epochs >= int(config["training"]["patience"]):
            print("Early stopping after patience threshold", flush=True)
            break


if __name__ == "__main__":
    main()
