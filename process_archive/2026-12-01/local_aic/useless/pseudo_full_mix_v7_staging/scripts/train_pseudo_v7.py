"""Full-source test2 pseudo-label fine-tune initialized from v5 best."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from aic_dino_m2f.data.augmentation import apply_d4, build_train_barren_augmenter
from aic_dino_m2f.data.dataset import AICSegmentationDataset, _read_names
from aic_dino_m2f.data.loveda_mix import MultiSourceDataset
from aic_dino_m2f.engine.checkpoint import (
    load_finetune_weights, load_training_checkpoint, save_training_checkpoint,
)
from aic_dino_m2f.engine.manifest import assert_project_path, sha256_file
from aic_dino_m2f.engine.optim import PolynomialWarmupScheduler, build_adamw
from aic_dino_m2f.engine.safety import prepare_run_directory
from aic_dino_m2f.engine.state import EarlyStoppingState
from aic_dino_m2f.engine.train_epoch import collate_samples
from aic_dino_m2f.engine.validate import validate_fold0
from aic_dino_m2f.pseudo_full_v7 import (
    epoch_source_indices, grouped_criterion_losses, pseudo_weight_at_step,
    select_hard_names, should_stop_after_epoch, smoke_source_indices,
)
from aic_dino_m2f.runtime import build_criterion, build_model, checkpoint_metadata
from aic_dino_m2f.config import load_and_validate_config


def pseudo_d4(image, mask):
    return apply_d4(image, mask, transform_index=random.randrange(8))


def _device_targets(targets, device):
    return [
        {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
         for key, value in target.items()}
        for target in targets
    ]


def load_settings(path: Path) -> dict[str, object]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("v7 configuration must be a mapping")
    training = loaded["training"]
    if int(training["epochs"]) != 6 or int(training["batch_size"]) != 3:
        raise ValueError("v7 experiment requires at most six epochs and batch 3")
    if int(training["pseudo_warmup_epochs"]) != 2 or int(training["lr_warmup_epochs"]) != 1:
        raise ValueError("v7 warmup must be two pseudo epochs and one LR epoch")
    if float(training["pseudo_weight_start"]) != 0.5 or float(training["pseudo_weight_end"]) != 2.0:
        raise ValueError("v7 pseudo weight must warm from 0.5 to 2.0")
    return loaded


def build_datasets(settings, teacher_config):
    train_names = _read_names(Path(settings["train_list"]))
    val_names = _read_names(Path(settings["val_list"]))
    hard_dir = Path(settings["trainadd_images_dir"])
    hard_names = sorted(path.name for path in hard_dir.glob("*.png") if path.is_file())
    hard_names = select_hard_names(train_names, hard_names, val_names)
    if len(train_names) != 5464 or len(val_names) != 1368 or len(hard_names) != 1024:
        raise ValueError("AIC/trainadd split counts do not match the verified source data")
    pseudo_root = Path(settings["pseudo_root"]).resolve(strict=True)
    pseudo_names = _read_names(pseudo_root / "pseudo_train.txt")
    if len(pseudo_names) != 1280 or len(set(pseudo_names)) != 1280:
        raise ValueError("Expected exactly 1280 unique agreement pseudo labels")
    test_names = {path.name for path in Path(settings["test_images_dir"]).glob("*.png")}
    if not pseudo_names or set(pseudo_names) - test_names:
        raise ValueError("Pseudo manifest is empty or contains non-test2 names")
    for name in pseudo_names:
        if not (pseudo_root / "pseudo_masks" / name).is_file():
            raise FileNotFoundError(f"Missing pseudo mask: {name}")
    augmentation = build_train_barren_augmenter(teacher_config["augmentation"])
    pseudo = AICSegmentationDataset(
        pseudo_root / "pseudo_train.txt", Path(settings["test_images_dir"]),
        pseudo_root / "pseudo_masks", pair_transform=pseudo_d4, source="pseudo",
    )
    aic = AICSegmentationDataset(
        Path(settings["train_list"]), Path(settings["train_images_dir"]),
        Path(settings["train_masks_dir"]), selected_names=train_names,
        pair_transform=augmentation, source="aic",
    )
    hard = AICSegmentationDataset(
        Path(settings["train_list"]), hard_dir, Path(settings["train_masks_dir"]),
        selected_names=hard_names, pair_transform=augmentation, source="hard",
    )
    val = AICSegmentationDataset(
        Path(settings["val_list"]), Path(settings["train_images_dir"]),
        Path(settings["train_masks_dir"]), source="val",
    )
    return MultiSourceDataset((pseudo, aic, hard)), val, (len(pseudo), len(aic), len(hard))


def append_metrics(path: Path, row: dict[str, object]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def train_epoch(model, criterion, loader, optimizer, scheduler, device, settings, epoch, sizes):
    model.train()
    totals: dict[str, float] = {}
    source_totals = {"pseudo": 0.0, "aic": 0.0, "hard": 0.0}
    source_counts = {"pseudo": 0, "aic": 0, "hard": 0}
    samples = 0
    first_weight = pseudo_weight_at_step(
        scheduler.step_count,
        warmup_steps=math.ceil(sum(sizes) / int(settings["batch_size"])) * int(settings["pseudo_warmup_epochs"]),
    )
    last_weight = first_weight
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(loader, desc=f"full pseudo train {epoch}/{settings['epochs']}", dynamic_ncols=True)
    for batch in progress:
        last_weight = pseudo_weight_at_step(
            scheduler.step_count,
            warmup_steps=math.ceil(sum(sizes) / int(settings["batch_size"])) * int(settings["pseudo_warmup_epochs"]),
        )
        images = batch["image"].to(device, non_blocking=True)
        targets = _device_targets(batch["target"], device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(settings["bf16"])):
            output = model(images)
            losses, source_losses = grouped_criterion_losses(
                output, targets, batch["source"], criterion,
                pseudo_weight=last_weight, pseudo_count=sizes[0],
                labeled_count=sizes[1] + sizes[2],
            )
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            float(settings["gradient_clip_norm"]),
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        count = len(batch["source"])
        samples += count
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * count
        for source in source_totals:
            source_count = batch["source"].count(source)
            source_counts[source] += source_count
            if source_count:
                source_totals[source] += source_losses[source] * source_count
        progress.set_postfix(
            trainloss=f"{totals['loss_total']/samples:.4f}",
            pseudo=source_counts["pseudo"], aic=source_counts["aic"],
            hard=source_counts["hard"], lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            wp=f"{last_weight:.3f}",
            refresh=True,
        )
    result = {f"train_{key}": value / samples for key, value in totals.items()}
    result.update({f"train_{source}_loss": source_totals[source] / max(source_counts[source], 1)
                   for source in source_totals})
    result.update({f"train_{source}_samples": source_counts[source] for source in source_counts})
    if tuple(source_counts[source] for source in ("pseudo", "aic", "hard")) != tuple(sizes):
        if len(loader) > 1:
            raise RuntimeError(f"Epoch source counts differ from full dataset: {source_counts} != {sizes}")
    result.update(train_pseudo_weight_first=first_weight, train_pseudo_weight_last=last_weight,
                  train_lr_last=float(optimizer.param_groups[0]["lr"]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="One optimizer batch, no run output")
    parser.add_argument("--initial-validation-only", action="store_true", help="Check v5 baseline without creating run output")
    parser.add_argument("--resume", type=Path, help="Explicitly resume a v7 last.pth checkpoint")
    args = parser.parse_args()
    if sum((bool(args.smoke), bool(args.initial_validation_only), args.resume is not None)) > 1:
        parser.error("--smoke, --initial-validation-only and --resume are mutually exclusive")
    settings = load_settings(args.config)
    training = settings["training"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for v7 training")
    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    random.seed(int(training["seed"]))
    teacher_config = load_and_validate_config(Path(settings["teacher_config"]))
    pseudo_summary = json.loads((Path(settings["pseudo_root"]) / "summary.json").read_text(encoding="utf-8"))
    checkpoint = Path(settings["teacher_checkpoint"])
    if pseudo_summary["teacher_checkpoint_sha256"] != sha256_file(checkpoint):
        raise ValueError("Pseudo labels were generated by a different teacher checkpoint")
    if pseudo_summary["external_zip_sha256"] != sha256_file(Path(settings["external_zip"])):
        raise ValueError("External 70.4 ZIP changed after pseudo-label generation")
    dataset, val_dataset, sizes = build_datasets(settings, teacher_config)
    if sizes != (1280, 5464, 1024) or len(dataset) != 7768:
        raise ValueError(f"Unexpected full-source dataset counts: {sizes}")
    source_indices = epoch_source_indices(*sizes, seed=int(training["seed"]), epoch=1)
    if args.smoke:
        source_indices = smoke_source_indices(*sizes)
    workers = 0 if args.smoke else int(training["workers"])
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=workers,
        pin_memory=True, collate_fn=collate_samples,
    )
    device = torch.device("cuda", 0)
    model = build_model(teacher_config).to(device)
    criterion = build_criterion(teacher_config).to(device)
    metadata = checkpoint_metadata(teacher_config)
    load_finetune_weights(checkpoint, model=model, expected_metadata=metadata)
    optimizer = build_adamw(
        model, learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    steps_per_epoch = math.ceil(len(dataset) / int(training["batch_size"]))
    scheduler = PolynomialWarmupScheduler(
        optimizer, total_steps=steps_per_epoch * int(training["epochs"]),
        warmup_steps=steps_per_epoch * int(training["lr_warmup_epochs"]),
        warmup_start_factor=float(training["lr_warmup_start_factor"]),
        power=0.9, min_learning_rate=float(training["min_learning_rate"]),
    )
    if args.smoke:
        loader = DataLoader(dataset, batch_size=len(source_indices), sampler=source_indices,
                            num_workers=0, collate_fn=collate_samples)
        result = train_epoch(model, criterion, loader, optimizer, scheduler, device, training, 1, sizes)
        print("SMOKE_OK", json.dumps(result), flush=True)
        return

    project_root = Path(__file__).resolve().parents[1]
    metadata = {
        **metadata,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "pseudo_manifest_sha256": sha256_file(Path(settings["pseudo_root"]) / "pseudo_train.txt"),
        "external_zip_sha256": pseudo_summary["external_zip_sha256"],
        "source_counts": sizes,
    }
    output = assert_project_path(Path(settings["output_dir"]), project_root)
    checkpoints = output / "checkpoints"
    if args.resume is not None:
        output = prepare_run_directory(project_root, output, resume=True)
        if args.resume.resolve(strict=True) != (checkpoints / "last.pth").resolve(strict=True):
            raise ValueError("Resume must target this v7 run's last.pth")
        payload = load_training_checkpoint(
            args.resume, model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
            expected_metadata=metadata, restore_rng=True,
        )
        early = EarlyStoppingState.from_state_dict(payload["early_stopping"])
        start_epoch = int(payload["epoch"]) + 1
        print("RESUMED", json.dumps({"epoch": payload["epoch"], "global_step": payload["global_step"]}), flush=True)
    else:
        initial, confusion = validate_fold0(
            model=model, criterion=criterion, loader=val_loader, device=device,
            expected_samples=1368, query_chunk=int(teacher_config["validation"]["query_chunk"]),
            description="initial v5 best Fold0", loss_seed=int(teacher_config["validation"]["loss_seed"]),
        )
        print("INITIAL_VALIDATION", json.dumps({"miou": initial["miou"], "valloss": initial["loss_total"]}), flush=True)
        if abs(float(initial["miou"]) - float(training["expected_initial_miou"])) > float(training["initial_miou_tolerance"]):
            raise RuntimeError(f"Initial validation mIoU differs from v5 baseline: {initial['miou']}")
        if args.initial_validation_only:
            return
        output = prepare_run_directory(project_root, output, resume=False)
        checkpoints.mkdir()
        early = EarlyStoppingState(patience=int(training["patience"]))
        early.update(float(initial["miou"]), epoch=0)
        (output / "initial_metrics.json").write_text(json.dumps(initial, default=str, indent=2), encoding="utf-8")
        np.savetxt(output / "confusion_epoch_000.csv", confusion, fmt="%d", delimiter=",")
        save_training_checkpoint(
            checkpoints / "best.pth", model=model, optimizer=None, scheduler=None, scaler=None,
            epoch=0, global_step=0, early_stopping=early, metadata=metadata, include_optimizer=False,
        )
        start_epoch = 1
    for epoch in range(start_epoch, int(training["epochs"]) + 1):
        indices = epoch_source_indices(*sizes, seed=int(training["seed"]), epoch=epoch)
        loader = DataLoader(
            dataset, batch_size=int(training["batch_size"]), sampler=indices,
            num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
            collate_fn=collate_samples,
        )
        train = train_epoch(model, criterion, loader, optimizer, scheduler, device, training, epoch, sizes)
        val, confusion = validate_fold0(
            model=model, criterion=criterion, loader=val_loader, device=device,
            expected_samples=1368, query_chunk=int(teacher_config["validation"]["query_chunk"]),
            loss_seed=int(teacher_config["validation"]["loss_seed"]),
        )
        improved = early.update(float(val["miou"]), epoch=epoch)
        if epoch <= int(training["pseudo_warmup_epochs"]):
            early.bad_epochs = 0
        row = {"epoch": epoch, **train, "val_loss_total": val["loss_total"],
               "val_miou": val["miou"], "val_pixel_accuracy": val["pixel_accuracy"],
               **{f"val_iou_{name}": value for name, value in val["per_class_iou_by_name"].items()},
               **{f"val_precision_{name}": value for name, value in val["per_class_precision_by_name"].items()},
               **{f"val_recall_{name}": value for name, value in val["per_class_recall_by_name"].items()},
               "best_miou": early.best_score, "best_epoch": early.best_epoch,
               "bad_epochs": early.bad_epochs}
        append_metrics(output / "epoch_metrics.csv", row)
        np.savetxt(output / f"confusion_epoch_{epoch:03d}.csv", confusion, fmt="%d", delimiter=",")
        if improved:
            save_training_checkpoint(
                checkpoints / "best.pth", model=model, optimizer=None, scheduler=None, scaler=None,
                epoch=epoch, global_step=scheduler.step_count, early_stopping=early,
                metadata=metadata, include_optimizer=False,
            )
        save_training_checkpoint(
            checkpoints / "last.pth", model=model, optimizer=optimizer, scheduler=scheduler, scaler=None,
            epoch=epoch, global_step=scheduler.step_count, early_stopping=early,
            metadata=metadata, include_optimizer=True,
        )
        print(json.dumps(row), flush=True)
        if should_stop_after_epoch(epoch=epoch, bad_epochs=early.bad_epochs,
                                   patience=int(training["patience"]),
                                   min_epochs=int(training["min_epochs"])):
            break
    print("TRAINING_COMPLETE", json.dumps(early.state_dict()), flush=True)


if __name__ == "__main__":
    main()
