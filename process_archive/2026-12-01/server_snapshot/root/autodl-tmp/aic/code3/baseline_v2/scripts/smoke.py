#!/usr/bin/env python3
"""Read-only data checks and one real 1024px GPU training/validation step."""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from aic_dino_upernet.data.constants import CLASS_NAMES, IGNORE_INTERNAL_ID, map_official_to_internal
from aic_dino_upernet.data.dataset import AICDataset, augment_light, build_records
from aic_dino_upernet.engine.optim import PolynomialWarmupScheduler, build_adamw
from aic_dino_upernet.losses.semantic import CLASS_WEIGHTS, SemanticCriterion
from aic_dino_upernet.metrics.confusion import ConfusionMatrix8
from aic_dino_upernet.runtime import build_model, load_config, seed_all
from aic_dino_upernet.train import output_row, run_epoch


def check_data(config: dict) -> tuple[list, list]:
    records, val = build_records(config["data"])
    assert len(records) == 6488 and len(val) == 1368
    assert Counter(item[2] for item in records) == {"original": 5464, "trainadd": 1024}
    assert len({(item[0], item[2]) for item in records}) == len(records)
    assert not {Path(item[0]).name for item in records} & {Path(item[0]).name for item in val}
    permutation = torch.randperm(len(records), generator=torch.Generator().manual_seed(43)).tolist()
    assert len(permutation) == len(set(permutation)) == len(records)
    for index, (image, mask, _) in enumerate(records + val):
        with Image.open(image) as source, Image.open(mask) as target:
            if source.size != (1024, 1024) or target.size != (1024, 1024):
                raise ValueError(f"Shape mismatch: {image}, {mask}")
        if (index + 1) % 2000 == 0:
            print(f"checked {index + 1}/{len(records) + len(val)} image/mask headers", flush=True)
    hard = [entry for entry in records if entry[2] == "trainadd"]
    comparisons = []
    for sample_index in np.linspace(0, len(hard) - 1, 64, dtype=int):
        hard_image = Path(hard[int(sample_index)][0])
        original_image = Path(config["data"]["images_dir"]) / hard_image.name
        with Image.open(hard_image) as changed, Image.open(original_image) as original:
            first = np.asarray(changed.convert("L").resize((64, 64)), dtype=np.float32).reshape(-1)
            second = np.asarray(original.convert("L").resize((64, 64)), dtype=np.float32).reshape(-1)
        if first.std() > 1 and second.std() > 1:
            comparisons.append(float(np.corrcoef(first, second)[0, 1]))
    if len(comparisons) < 32 or float(np.median(comparisons)) < 0.5:
        raise ValueError("trainadd image geometry does not reliably align with original-image masks")
    print(f"TRAINADD_ALIGNMENT_OK sampled=64 median_image_correlation={np.median(comparisons):.3f}", flush=True)
    print("DATA_OK original=5464 trainadd=1024 val=1368 epoch_coverage=6488", flush=True)
    return records, val


def check_units() -> None:
    assert CLASS_NAMES == ("Background", "Building", "Road", "Water", "Barren", "Vegetation", "Agricultural", "Vehicle")
    assert tuple(CLASS_WEIGHTS) == (0.535, 0.662, 0.948, 1.129, 2.090, 0.528, 1.062, 3.0)
    assert np.array_equal(map_official_to_internal(np.arange(9, dtype=np.uint8)[None])[0], np.array([255, 0, 1, 2, 3, 4, 5, 6, 7]))
    criterion = SemanticCriterion()
    base = torch.randn(1, 8, 16, 16)
    target = torch.randint(0, 8, (1, 16, 16))
    target[0, :3, :] = IGNORE_INTERNAL_ID
    gradients = {}
    for source in ("original", "trainadd"):
        logits = base.clone().requires_grad_()
        loss, _ = criterion(logits, target, [source])
        loss.backward()
        gradients[source] = logits.grad.clone()
    assert torch.allclose(gradients["trainadd"], 0.5 * gradients["original"], atol=1e-5, rtol=1e-5)
    assert float(gradients["original"][0, :, :3, :].abs().max()) == 0
    logits = base.repeat(2, 1, 1, 1).requires_grad_()
    mixed, _ = criterion(logits, target.repeat(2, 1, 1), ["original", "trainadd"])
    mixed.backward()
    assert torch.allclose(logits.grad[1], logits.grad[0] * 0.5, atol=1e-5, rtol=1e-5)
    synthetic_label = torch.zeros(1024, 1024, dtype=torch.long)
    synthetic_label[280:740, 280:740] = 5
    synthetic_image = synthetic_label.float().repeat(3, 1, 1) / 5
    random.seed(123)
    aug_image, aug_label = augment_light(synthetic_image, synthetic_label, force_crop=True)
    assert aug_image.shape == (3, 1024, 1024) and aug_label.shape == (1024, 1024)
    assert set(torch.unique(aug_label).tolist()) <= {0, 5}
    assert aug_image[:, aug_label == 5].mean() > aug_image[:, aug_label == 0].mean() + 0.1
    confusion = ConfusionMatrix8()
    confusion.update(np.array([[255, 0, 4, 7]]), np.array([[2, 0, 4, 7]]))
    assert confusion.matrix.sum() == 3
    print("UNITS_OK classes ignore augmentation source_weight_gradient", flush=True)


def check_gpu(config: dict, records: list, val_records: list, batch_size: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GPU smoke has not passed")
    seed_all(config["seed"])
    train_indices = [0, 1, 5464][:batch_size]
    if batch_size == 2:
        train_indices = [0, 5464]
    train_batch = next(iter(DataLoader(AICDataset([records[index] for index in train_indices], augment=True), batch_size=batch_size, num_workers=0)))
    val_batch = next(iter(DataLoader(AICDataset(val_records[:1], augment=False), batch_size=1, num_workers=0)))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(config).cuda()
    criterion = SemanticCriterion().cuda()
    optimizer = build_adamw(model, learning_rate=config["training"]["learning_rate"], weight_decay=config["training"]["weight_decay"])
    steps = math.ceil(6488 / batch_size)
    scheduler = PolynomialWarmupScheduler(optimizer, total_steps=40 * steps, warmup_steps=3 * steps,
        warmup_start_factor=0.001, power=0.9, min_learning_rate=1e-6)
    assert abs(scheduler.get_last_lr()[0] - 1e-7) < 1e-12
    scheduler.set_step_count(3 * steps)
    assert abs(scheduler.get_last_lr()[0] - 1e-4) < 1e-12
    scheduler.set_step_count(40 * steps)
    assert abs(scheduler.get_last_lr()[0] - 1e-6) < 1e-12
    scheduler.set_step_count(0)
    model.train()
    assert not model.adapter.backbone.training
    assert not any(parameter.requires_grad for parameter in model.adapter.backbone.parameters())
    images, target = train_batch["image"].cuda(), train_batch["semantic"].cuda()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(images)
    assert logits.shape == (batch_size, 8, 256, 256)
    loss, details = criterion(logits, target, list(train_batch["source"]))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert grads and all(grad is not None and bool(torch.isfinite(grad).all()) for grad in grads)
    assert all(parameter.grad is None for parameter in model.adapter.backbone.parameters())
    torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        val_logits = model(val_batch["image"].cuda())
    val_loss, _ = criterion(val_logits, val_batch["semantic"].cuda(), training=False)
    assert torch.isfinite(val_loss)
    full_pred = F.interpolate(val_logits.float(), size=(1024, 1024), mode="bilinear", align_corners=False).argmax(1)
    confusion = ConfusionMatrix8()
    confusion.update(val_batch["semantic"][0].numpy(), full_pred[0].cpu().numpy())
    assert confusion.matrix.sum() > 0
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"GPU_OK batch={batch_size} trainloss={float(loss.detach()):.5f} valloss={float(val_loss.detach()):.5f} peak_allocated_gib={peak:.2f} lr_steps_per_epoch={steps}", flush=True)
    del logits, loss, val_logits, val_loss, full_pred
    tiny_train = DataLoader(AICDataset([records[index] for index in train_indices], augment=True), batch_size=batch_size, num_workers=0)
    tiny_val = DataLoader(AICDataset(val_records[:1], augment=False), batch_size=1, num_workers=0)
    train_result = run_epoch(model, tiny_train, criterion, "cuda", optimizer=optimizer, scheduler=scheduler, label="engine train smoke")
    val_result = run_epoch(model, tiny_val, criterion, "cuda", label="engine val smoke", require_all_classes=False)
    row = output_row(1, train_result, val_result)
    assert math.isfinite(row["trainloss"]) and math.isfinite(row["valloss"])
    assert train_result["trainadd_count"] == 1
    assert all(f"{name}_iou" in row and f"{name}_precision" in row and f"{name}_recall" in row for name in CLASS_NAMES)
    print("ENGINE_OK train_val_tqdm csv_fields source_counts", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_v2.yaml")
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    records, val = check_data(config)
    check_units()
    if not args.data_only:
        check_gpu(config, records, val, args.batch)


if __name__ == "__main__":
    main()
