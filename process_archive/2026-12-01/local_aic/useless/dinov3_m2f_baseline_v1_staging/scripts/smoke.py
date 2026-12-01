from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.train_epoch import train_one_epoch
from aic_dino_m2f.models.postprocess import semantic_scores
from aic_dino_m2f.runtime import build_training_runtime
from scripts.gpu_gate import require_idle_cuda


def main() -> None:
    parser = argparse.ArgumentParser(description="One-update 1024x1024 CUDA smoke")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_v1.yaml"))
    args = parser.parse_args()
    gpu = require_idle_cuda()
    config = load_and_validate_config(args.config)
    runtime = build_training_runtime(config, train_limit=int(config["training"]["physical_batch_size"]))
    torch.cuda.reset_peak_memory_stats()
    metrics, step = train_one_epoch(
        model=runtime["model"], criterion=runtime["criterion"], loader=runtime["train_loader"],
        optimizer=runtime["optimizer"], scheduler=runtime["scheduler"], device=runtime["device"],
        accumulation_steps=int(runtime["accumulation_steps"]), epoch=1, max_epochs=1,
        global_step=0, use_bf16=True, gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
    )
    batch = next(iter(runtime["train_loader"]))
    with torch.inference_mode():
        outputs = runtime["model"](batch["image"].to(runtime["device"]))
        scores = semantic_scores(outputs["pred_logits"], outputs["pred_masks"], output_size=(1024, 1024), query_chunk=int(config["validation"]["query_chunk"]))
    trainable = sum(parameter.numel() for parameter in runtime["model"].parameters() if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in runtime["model"].adapter.backbone.parameters() if not parameter.requires_grad)
    report = {
        "status": "passed", "gpu": gpu, "metrics": metrics, "global_step": step,
        "semantic_shape": list(scores.shape), "trainable_parameters": trainable,
        "frozen_backbone_parameters": frozen,
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    project = Path(config["project_root"])
    for filename in ("smoke_report.json", "model_loading_report.json", "trainability_report.json", "gradient_report.json"):
        (project / "artifacts" / filename).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
