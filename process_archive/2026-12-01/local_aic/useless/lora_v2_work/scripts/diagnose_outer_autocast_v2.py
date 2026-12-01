"""Measure reuse of the autocast weight cache across accumulation micro-steps."""

import json
import os
import statistics
import time

import torch
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

from sam3_lora_v2.frozen_backbone import install_no_grad_vision_trunk
from sam3_lora_v2.official_adapter import (
    backconvert_aic_target,
    collate_aic_semantic_samples,
    move_aic_batch_to_device,
)
from sam3_lora_v2.runtime import (
    build_v2_model,
    load_sample,
    make_criterion,
    set_seed,
    split_names,
)
from sam3_lora_v2.training import build_adapter_optimizer


def optimizer_update(model, criterion, optimizer, scheduler, names, offset, step):
    model.train()
    install_no_grad_vision_trunk(model)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for micro in range(4):
            name = names[(offset + micro) % len(names)]
            batch = move_aic_batch_to_device(
                collate_aic_semantic_samples([load_sample(name)]), "cuda"
            )
            output = model(batch["aic"])[0]
            losses = criterion(
                output,
                backconvert_aic_target(model, batch["aic"].find_targets[0]),
            )
            (losses["core_loss"] / 4).backward()
    torch.nn.utils.clip_grad_norm_(
        [parameter for group in optimizer.param_groups for parameter in group["params"]],
        0.1,
    )
    for group, schedule in zip(optimizer.param_groups, scheduler):
        group["lr"] = schedule(step=step, where=step / (40 * ((5597 + 3) // 4)))
    optimizer.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / 4


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(42)
    model, _metadata, _runtime = build_v2_model("cuda")
    criterion = make_criterion("cuda")
    optimizer = build_adapter_optimizer(model)
    scheduler = [
        InverseSquareRootParamScheduler(
            base_lr=group["lr"], timescale=20, warmup_steps=20, cooldown_steps=20
        )
        for group in optimizer.param_groups
    ]
    names = split_names("train")
    for index in range(3):
        optimizer_update(model, criterion, optimizer, scheduler, names, index * 4, index + 1)
    torch.cuda.reset_peak_memory_stats()
    values = [
        optimizer_update(
            model, criterion, optimizer, scheduler, names, (index + 3) * 4, index + 4
        )
        for index in range(10)
    ]
    print(json.dumps({
        "mode": "outer_autocast_batch1_accum4",
        "mean_sec_per_image": statistics.mean(values),
        "median_sec_per_image": statistics.median(values),
        "peak_allocated_vram": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram": torch.cuda.max_memory_reserved(),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
