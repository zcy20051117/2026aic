"""Benchmark required optimizer-update layouts using real BF16 disk feature records."""

import gc
import json
import os
import statistics
import time

import torch
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

from sam3_lora_v2.cache import CachedTrunkController, cast_feature_tree, combine_feature_records
from sam3_lora_v2.frozen_backbone import install_no_grad_vision_trunk
from sam3_lora_v2.official_adapter import (
    backconvert_aic_target,
    collate_aic_semantic_samples,
    move_aic_batch_to_device,
)
from sam3_lora_v2.runtime import OUTPUT, PROJECT, build_v2_model, load_sample, make_criterion, set_seed, split_names
from sam3_lora_v2.training import build_adapter_optimizer
from scripts.speed_benchmark_v2 import lora_v1_seconds_per_image


CONFIGURATIONS = ((4, 1), (2, 2), (1, 4))
CACHE_DIR = PROJECT / ".cache/backbone_features/benchmark8"


def build_records(names):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    model, _metadata, _runtime = build_v2_model("cuda")
    model.eval()
    trunk = model.backbone.vision_backbone.trunk
    live_forward = trunk.forward
    for name in names:
        path = CACHE_DIR / f"{name}.pt"
        batch = move_aic_batch_to_device(collate_aic_semantic_samples([load_sample(name)]), "cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = live_forward(batch["aic"].img_batch)
        torch.save(cast_feature_tree(features, torch.bfloat16), path)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def cached_update(model, controller, criterion, optimizer, scheduler, names, batch_size, accumulation, offset, step):
    model.train()
    install_no_grad_vision_trunk(model)
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    cache_load_seconds = 0.0
    for micro in range(accumulation):
        selected = [names[(offset + micro * batch_size + index) % len(names)] for index in range(batch_size)]
        raw = [load_sample(name) for name in selected]
        batch = move_aic_batch_to_device(collate_aic_semantic_samples(raw), "cuda")
        load_started = time.perf_counter()
        records = [torch.load(CACHE_DIR / f"{name}.pt", map_location="cpu", weights_only=True) for name in selected]
        controller.set_output(combine_feature_records(records, torch.device("cuda")))
        cache_load_seconds += time.perf_counter() - load_started
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch["aic"])[0]
            losses = criterion(output, backconvert_aic_target(model, batch["aic"].find_targets[0]))
            (losses["core_loss"] / accumulation).backward()
    torch.nn.utils.clip_grad_norm_([parameter for group in optimizer.param_groups for parameter in group["params"]], 0.1)
    for group, schedule in zip(optimizer.param_groups, scheduler):
        group["lr"] = schedule(step=step, where=step / (40 * ((5597 + 3) // 4)))
    optimizer.step()
    torch.cuda.synchronize()
    total = time.perf_counter() - started
    return {"seconds_per_update": total, "seconds_per_image": total / 4, "cache_load_seconds": cache_load_seconds}


def benchmark(names, batch_size, accumulation, output_dir):
    record = {
        "mode": "bf16_disk_feature_cache", "batch_size": batch_size,
        "gradient_accumulation": accumulation, "effective_batch": 4,
        "warmup_optimizer_updates": 5, "measured_optimizer_updates": 50, "oom": False,
    }
    path = output_dir / f"batch{batch_size}_accum{accumulation}.json"
    model = criterion = optimizer = controller = None
    try:
        model, _metadata, runtime = build_v2_model("cuda")
        controller = CachedTrunkController(model.backbone.vision_backbone.trunk)
        criterion = make_criterion("cuda")
        optimizer = build_adapter_optimizer(model)
        scheduler = [
            InverseSquareRootParamScheduler(base_lr=group["lr"], timescale=20, warmup_steps=20, cooldown_steps=20)
            for group in optimizer.param_groups
        ]
        for index in range(5):
            cached_update(model, controller, criterion, optimizer, scheduler, names, batch_size, accumulation, index * 4, index + 1)
        torch.cuda.reset_peak_memory_stats()
        values = []
        for index in range(50):
            values.append(cached_update(
                model, controller, criterion, optimizer, scheduler, names, batch_size, accumulation,
                (index + 5) * 4, index + 6,
            ))
            if (index + 1) % 5 == 0:
                path.write_text(json.dumps({"phase": "measuring", "completed": index + 1, **record}, indent=2), encoding="utf8")
                print(f"cache batch={batch_size} accum={accumulation} {index + 1}/50", flush=True)
        record.update({
            "runtime": runtime,
            "mean_sec_per_image": statistics.mean(value["seconds_per_image"] for value in values),
            "median_sec_per_image": statistics.median(value["seconds_per_image"] for value in values),
            "mean_sec_per_update": statistics.mean(value["seconds_per_update"] for value in values),
            "mean_cache_load_seconds_per_update": statistics.mean(value["cache_load_seconds"] for value in values),
            "peak_allocated_vram": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram": torch.cuda.max_memory_reserved(),
        })
    except torch.OutOfMemoryError as error:
        record.update({"oom": True, "error": str(error)})
    finally:
        if controller is not None:
            controller.restore()
        path.write_text(json.dumps({"phase": "complete", "result": record}, indent=2), encoding="utf8")
        del model, criterion, optimizer, controller
        gc.collect()
        torch.cuda.empty_cache()
    return record


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(42)
    names = split_names("train")[:8]
    output_dir = OUTPUT / "preflight/speed_benchmark/cache"
    output_dir.mkdir(parents=True, exist_ok=True)
    build_records(names)
    results = [benchmark(names, batch, accumulation, output_dir) for batch, accumulation in CONFIGURATIONS]
    viable = [result for result in results if not result["oom"]]
    if not viable:
        raise RuntimeError("all cached benchmark configurations OOM")
    best = min(viable, key=lambda result: result["mean_sec_per_image"])
    v1 = lora_v1_seconds_per_image()
    improvement = (v1 - best["mean_sec_per_image"]) / v1
    gate = {
        "phase": "complete", "gate_passed": improvement >= 0.20,
        "selected_mode": "bf16_disk_feature_cache",
        "selected_batch_size": best["batch_size"],
        "selected_gradient_accumulation": best["gradient_accumulation"],
        "selected_sec_per_image": best["mean_sec_per_image"],
        "estimated_train_sec_per_epoch": best["mean_sec_per_image"] * 5597,
        "lora_v1_sec_per_image": v1, "improvement_fraction_vs_lora_v1": improvement,
        "results": results,
    }
    (output_dir / "speed_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf8")
    print(json.dumps(gate), flush=True)
    if not gate["gate_passed"]:
        raise RuntimeError("cached LoRA v2 speed improvement is below 20%")


if __name__ == "__main__":
    main()
