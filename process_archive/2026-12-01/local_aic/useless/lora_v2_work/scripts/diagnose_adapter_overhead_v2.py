"""Measure adapter-family overhead by bypassing one family in memory only."""

import argparse
import json
import os
import statistics

import torch
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler

from sam3_lora_v2.adapters import LinearLoRA, PackedQKVLoRA, WeightLoRA
from sam3_lora_v2.runtime import build_v2_model, make_criterion, set_seed, split_names
from sam3_lora_v2.training import build_adapter_optimizer
from scripts.speed_benchmark_v2 import optimizer_update


def install_bypass(mode):
    if mode == "qkv":
        WeightLoRA.forward = lambda self, base_weight: base_weight
        PackedQKVLoRA.forward = lambda self, base_weight: base_weight
    elif mode == "linear":
        LinearLoRA.forward = lambda self, inputs: self.base(inputs)
        LinearLoRA.weight = property(lambda self: self.base.weight)
    elif mode == "compile":
        return
    else:
        raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("qkv", "linear", "compile"))
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    set_seed(42)
    install_bypass(args.mode)
    model, _metadata, _runtime = build_v2_model("cuda")
    if args.mode == "compile":
        model.transformer.decoder.forward = torch.compile(
            model.transformer.decoder.forward,
            mode="reduce-overhead",
            fullgraph=False,
            dynamic=False,
        )
    criterion = make_criterion("cuda")
    optimizer = build_adapter_optimizer(model)
    scheduler = [
        InverseSquareRootParamScheduler(
            base_lr=group["lr"], timescale=20, warmup_steps=20, cooldown_steps=20
        )
        for group in optimizer.param_groups
    ]
    names = split_names("train")
    warmup_updates = 5 if args.mode == "compile" else 3
    for index in range(warmup_updates):
        optimizer_update(model, criterion, optimizer, scheduler, names, 1, 4, index * 4, index + 1)
    torch.cuda.reset_peak_memory_stats()
    values = [
        optimizer_update(
            model, criterion, optimizer, scheduler, names,
            1, 4, (index + warmup_updates) * 4, index + warmup_updates + 1,
        )
        for index in range(10)
    ]
    print(json.dumps({
        "mode": f"bypass_{args.mode}_adapter_family",
        "mean_sec_per_image": statistics.mean(item["seconds_per_image"] for item in values),
        "median_sec_per_image": statistics.median(item["seconds_per_image"] for item in values),
        "peak_allocated_vram": torch.cuda.max_memory_allocated(),
        "peak_reserved_vram": torch.cuda.max_memory_reserved(),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
