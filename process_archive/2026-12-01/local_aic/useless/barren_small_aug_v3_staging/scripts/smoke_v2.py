from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.checkpoint import load_initialization_checkpoint
from aic_dino_m2f.runtime import build_training_runtime


V2_EPOCH40_BEST = Path("/root/autodl-tmp/aic/code3/baseline_v1/barren_weight_v2/outputs/dinov3_vitl16_m2f_barren_weight_v2/checkpoints/best.pth")


def _target_to_device(target: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in target.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Barren augmentation V3 checkpoint/loss CUDA smoke")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, default=V2_EPOCH40_BEST)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; enable the GPU before this stage")

    config = load_and_validate_config(args.config)
    runtime = build_training_runtime(config, train_limit=8)
    payload = load_initialization_checkpoint(
        args.init_checkpoint,
        model=runtime["model"],
        expected_metadata=runtime["checkpoint_metadata"],
    )
    if int(payload["epoch"]) != 40:
        raise RuntimeError(
            f"V3 smoke requires the V2 epoch-40 best checkpoint, got epoch {payload['epoch']}"
        )
    runtime["scheduler"].set_step_count(int(payload["global_step"]))
    batch = next(iter(runtime["train_loader"]))
    images = batch["image"].to(runtime["device"], non_blocking=True)
    targets = [_target_to_device(target, runtime["device"]) for target in batch["target"]]
    runtime["optimizer"].zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        outputs = runtime["model"](images)
        losses = runtime["criterion"](
            outputs,
            targets,
            generator=torch.Generator(device=runtime["device"]).manual_seed(
                int(config["validation"]["loss_seed"])
            ),
        )
    losses["loss_total"].backward()
    torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in runtime["model"].parameters() if parameter.requires_grad],
        float(config["training"]["gradient_clip_norm"]),
    )
    report = {
        "status": "passed",
        "checkpoint_epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "learning_rate": runtime["scheduler"].get_last_lr()[0],
        "semantic_class_weights": runtime["criterion"].empty_weight.detach().cpu().tolist(),
        "trainloss": float(losses["loss_total"].detach()),
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
