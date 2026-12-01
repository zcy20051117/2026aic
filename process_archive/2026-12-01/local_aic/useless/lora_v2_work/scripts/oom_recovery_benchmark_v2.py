"""Benchmark the protocol's ordered activation-checkpoint OOM recovery modes."""

import gc
import json
import os
import statistics

import torch
from sam3.model.act_ckpt_utils import activation_ckpt_wrapper as official_checkpoint_wrapper
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

from sam3_lora_v2.runtime import OUTPUT, build_v2_model, make_criterion, set_seed, split_names
from sam3_lora_v2.training import build_adapter_optimizer
from scripts.speed_benchmark_v2 import lora_v1_seconds_per_image, optimizer_update


RECOVERY_MODES = (
    ("pixel_decoder",),
    ("pixel_decoder", "transformer_decoder"),
    ("pixel_decoder", "transformer_decoder", "fusion_encoder"),
)


def configure(model, enabled):
    import sam3.model.decoder as decoder_module
    import sam3.model.encoder as encoder_module

    model.segmentation_head.act_ckpt = "pixel_decoder" in enabled
    if "transformer_decoder" in enabled:
        decoder_module.activation_ckpt_wrapper = official_checkpoint_wrapper
        model.transformer.decoder.use_act_checkpoint = True
    if "fusion_encoder" in enabled:
        encoder_module.activation_ckpt_wrapper = official_checkpoint_wrapper
        model.transformer.encoder.use_act_checkpoint = True


def benchmark(names, mode, output_dir):
    batch_size, accumulation = 2, 2
    record = {
        "mode": list(mode), "batch_size": batch_size, "gradient_accumulation": accumulation,
        "effective_batch": 4, "oom": False, "measured_optimizer_updates": 50,
    }
    path = output_dir / ("_plus_".join(mode) + ".json")
    model = criterion = optimizer = None
    try:
        model, _metadata, runtime = build_v2_model("cuda")
        configure(model, mode)
        criterion = make_criterion("cuda")
        optimizer = build_adapter_optimizer(model)
        scheduler = [
            InverseSquareRootParamScheduler(base_lr=group["lr"], timescale=20, warmup_steps=20, cooldown_steps=20)
            for group in optimizer.param_groups
        ]
        optimizer_update(model, criterion, optimizer, scheduler, names, batch_size, accumulation, 0, 1)
        for index in range(5):
            optimizer_update(model, criterion, optimizer, scheduler, names, batch_size, accumulation, (index + 1) * 4, index + 2)
        torch.cuda.reset_peak_memory_stats()
        values = []
        for index in range(50):
            values.append(
                optimizer_update(
                    model, criterion, optimizer, scheduler, names, batch_size, accumulation,
                    (index + 6) * 4, index + 7,
                )
            )
            if (index + 1) % 5 == 0:
                path.write_text(json.dumps({"phase": "measuring", "completed": index + 1, **record}, indent=2), encoding="utf8")
                print(f"{'+'.join(mode)} {index + 1}/50", flush=True)
        record.update({
            "runtime": runtime,
            "mean_sec_per_image": statistics.mean(value["seconds_per_image"] for value in values),
            "median_sec_per_image": statistics.median(value["seconds_per_image"] for value in values),
            "mean_sec_per_update": statistics.mean(value["seconds_per_update"] for value in values),
            "peak_allocated_vram": torch.cuda.max_memory_allocated(),
            "peak_reserved_vram": torch.cuda.max_memory_reserved(),
        })
    except torch.OutOfMemoryError as error:
        record.update({"oom": True, "error": str(error)})
    finally:
        path.write_text(json.dumps({"phase": "complete", "result": record}, indent=2), encoding="utf8")
        del model, criterion, optimizer
        gc.collect()
        torch.cuda.empty_cache()
    return record


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(42)
    names = split_names("train")
    output_dir = OUTPUT / "preflight/speed_benchmark/oom_recovery"
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for mode in RECOVERY_MODES:
        result = benchmark(names, mode, output_dir)
        results.append(result)
        if not result["oom"]:
            break
    viable = [result for result in results if not result["oom"]]
    if not viable:
        raise RuntimeError("all ordered batch=2 recovery modes OOM")
    best = min(viable, key=lambda result: result["mean_sec_per_image"])
    v1 = lora_v1_seconds_per_image()
    improvement = (v1 - best["mean_sec_per_image"]) / v1
    gate = {
        "phase": "complete", "gate_passed": improvement >= 0.20,
        "selected_mode": best["mode"], "selected_batch_size": 2,
        "selected_gradient_accumulation": 2,
        "selected_sec_per_image": best["mean_sec_per_image"],
        "estimated_train_sec_per_epoch": best["mean_sec_per_image"] * 5597,
        "lora_v1_sec_per_image": v1, "improvement_fraction_vs_lora_v1": improvement,
    }
    (output_dir / "speed_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf8")
    print(json.dumps(gate), flush=True)
    if not gate["gate_passed"]:
        raise RuntimeError("ordered OOM recovery speed improvement is below 20%")


if __name__ == "__main__":
    main()
