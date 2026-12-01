"""Benchmark real online-backbone v2 optimizer updates for required effective-batch layouts."""

import csv
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

from sam3_lora_v2.frozen_backbone import install_no_grad_vision_trunk
from sam3_lora_v2.official_adapter import (
    backconvert_aic_target,
    collate_aic_semantic_samples,
    move_aic_batch_to_device,
)
from sam3_lora_v2.runtime import OUTPUT, build_v2_model, load_sample, make_criterion, set_seed, split_names
from sam3_lora_v2.training import build_adapter_optimizer


CONFIGURATIONS = ((4, 1), (2, 2), (1, 4))
WARMUP_UPDATES = 5
MEASURED_UPDATES = 50


def lora_v1_seconds_per_image() -> float:
    path = Path("/root/autodl-tmp/aic/code2/lora_v1/outputs/sam3_lora_v1/logs/train_history.csv")
    rows = list(csv.DictReader(path.open(newline="", encoding="utf8")))
    seconds = [float(row["train_seconds"]) for row in rows if row.get("train_seconds")]
    if not seconds:
        raise RuntimeError("LoRA v1 train timing artifact is empty")
    return statistics.median(seconds) / 5597


def optimizer_update(model, criterion, optimizer, scheduler, names, batch_size, accumulation, offset, step):
    model.train()
    install_no_grad_vision_trunk(model)
    optimizer.zero_grad(set_to_none=True)
    load_seconds = 0.0
    forward_backward_seconds = 0.0
    started = time.perf_counter()
    for micro in range(accumulation):
        load_started = time.perf_counter()
        raw = [load_sample(names[(offset + micro * batch_size + index) % len(names)]) for index in range(batch_size)]
        batch = move_aic_batch_to_device(collate_aic_semantic_samples(raw), "cuda")
        load_seconds += time.perf_counter() - load_started
        compute_started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch["aic"])[0]
            losses = criterion(output, backconvert_aic_target(model, batch["aic"].find_targets[0]))
            (losses["core_loss"] / accumulation).backward()
        forward_backward_seconds += time.perf_counter() - compute_started
    torch.nn.utils.clip_grad_norm_([parameter for group in optimizer.param_groups for parameter in group["params"]], 0.1)
    for group, schedule in zip(optimizer.param_groups, scheduler):
        group["lr"] = schedule(step=step, where=step / (40 * ((5597 + 3) // 4)))
    optimizer_started = time.perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    total_seconds = time.perf_counter() - started
    return {
        "seconds_per_update": total_seconds,
        "seconds_per_image": total_seconds / (batch_size * accumulation),
        "load_seconds": load_seconds,
        "forward_backward_seconds": forward_backward_seconds,
        "optimizer_seconds": time.perf_counter() - optimizer_started,
    }


def benchmark_configuration(names, batch_size, accumulation, output_dir):
    record = {
        "mode": "online_frozen_backbone_no_grad",
        "batch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_batch": batch_size * accumulation,
        "warmup_optimizer_updates": WARMUP_UPDATES,
        "measured_optimizer_updates": MEASURED_UPDATES,
        "oom": False,
    }
    status_path = output_dir / f"batch{batch_size}_accum{accumulation}_status.json"
    status_path.write_text(json.dumps({"phase": "building", **record}, indent=2), encoding="utf8")
    model = criterion = optimizer = None
    try:
        model, _metadata, runtime = build_v2_model("cuda")
        criterion = make_criterion("cuda")
        optimizer = build_adapter_optimizer(model)
        scheduler = [
            InverseSquareRootParamScheduler(base_lr=group["lr"], timescale=20, warmup_steps=20, cooldown_steps=20)
            for group in optimizer.param_groups
        ]
        for update_index in range(WARMUP_UPDATES):
            optimizer_update(
                model, criterion, optimizer, scheduler, names, batch_size, accumulation,
                update_index * 4, update_index + 1,
            )
        torch.cuda.reset_peak_memory_stats()
        measurements = []
        status_path.write_text(json.dumps({"phase": "measuring", "completed": 0, **record}, indent=2), encoding="utf8")
        for update_index in range(MEASURED_UPDATES):
            measurements.append(
                optimizer_update(
                    model, criterion, optimizer, scheduler, names, batch_size, accumulation,
                    (WARMUP_UPDATES + update_index) * 4, WARMUP_UPDATES + update_index + 1,
                )
            )
            if (update_index + 1) % 5 == 0:
                status_path.write_text(
                    json.dumps({"phase": "measuring", "completed": update_index + 1, **record}, indent=2),
                    encoding="utf8",
                )
                print(f"batch={batch_size} accum={accumulation} {update_index + 1}/{MEASURED_UPDATES}", flush=True)
        record.update(
            {
                "runtime": runtime,
                "mean_sec_per_image": statistics.mean(item["seconds_per_image"] for item in measurements),
                "median_sec_per_image": statistics.median(item["seconds_per_image"] for item in measurements),
                "mean_sec_per_update": statistics.mean(item["seconds_per_update"] for item in measurements),
                "median_sec_per_update": statistics.median(item["seconds_per_update"] for item in measurements),
                "mean_load_seconds_per_update": statistics.mean(item["load_seconds"] for item in measurements),
                "mean_forward_backward_seconds_per_update": statistics.mean(item["forward_backward_seconds"] for item in measurements),
                "mean_optimizer_seconds_per_update": statistics.mean(item["optimizer_seconds"] for item in measurements),
                "peak_allocated_vram": torch.cuda.max_memory_allocated(),
                "peak_reserved_vram": torch.cuda.max_memory_reserved(),
            }
        )
    except torch.OutOfMemoryError as error:
        record.update({"oom": True, "error": str(error)})
    finally:
        status_path.write_text(json.dumps({"phase": "complete", "result": record}, indent=2), encoding="utf8")
        del model, criterion, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    return record


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(42)
    names = split_names("train")
    output_dir = OUTPUT / "preflight/speed_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [benchmark_configuration(names, batch, accumulation, output_dir) for batch, accumulation in CONFIGURATIONS]
    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    viable = [result for result in results if not result["oom"]]
    if not viable:
        raise RuntimeError("all required benchmark configurations OOM")
    best = min(viable, key=lambda result: result["mean_sec_per_image"])
    v1 = lora_v1_seconds_per_image()
    improvement = (v1 - best["mean_sec_per_image"]) / v1
    gate = {
        "phase": "complete",
        "gate_passed": improvement >= 0.20,
        "selected_batch_size": best["batch_size"],
        "selected_gradient_accumulation": best["gradient_accumulation"],
        "selected_sec_per_image": best["mean_sec_per_image"],
        "estimated_train_sec_per_epoch": best["mean_sec_per_image"] * 5597,
        "lora_v1_sec_per_image": v1,
        "improvement_fraction_vs_lora_v1": improvement,
    }
    (output_dir / "speed_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf8")
    print(json.dumps(gate), flush=True)
    if not gate["gate_passed"]:
        raise RuntimeError("LoRA v2 speed improvement is below 20%")


if __name__ == "__main__":
    main()
