from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from mmengine.config import Config
from xtuner.registry import BUILDER

from aic_sa2va.model_checks import (
    assert_bf16_frozen_base,
    assert_expected_gradients,
    assert_parameter_policy,
)
from scripts.train import resolve_collate_fn


ROOT = Path(__file__).resolve().parents[1]


def move_to_cuda(value: object) -> object:
    if isinstance(value, torch.Tensor):
        return value.cuda(non_blocking=True)
    if isinstance(value, list):
        return [move_to_cuda(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cuda(item) for item in value)
    if isinstance(value, dict):
        return {key: move_to_cuda(item) for key, item in value.items()}
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "sa2va_aic_v1.py"))
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("GPU_GATE_BLOCKED: CUDA is unavailable; restart AutoDL with a GPU")
    args = parse_args()
    cfg = Config.fromfile(args.config)
    for required in (
        Path(cfg.HF_SNAPSHOT) / "model.safetensors.index.json",
        Path(cfg.QWEN_VIEW) / "config.json",
    ):
        if not required.is_file():
            raise SystemExit(f"PRETRAINED_GATE_BLOCKED: missing {required}; run scripts/prepare_pretrained.py")

    dataset = BUILDER.build(cfg.train_dataset)
    collate = resolve_collate_fn(cfg.train_dataloader.collate_fn)
    model = BUILDER.build(cfg.model)
    precision = assert_bf16_frozen_base(model)
    model = model.cuda()
    model.train()
    policy = assert_parameter_policy(model)
    batch = move_to_cuda(collate([dataset[0]])["data"])
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        losses = model(data=batch, mode="loss")
    for name in ("loss_mask", "loss_dice", "llm_loss"):
        value = losses[name]
        if not bool(torch.isfinite(value)):
            raise AssertionError(f"{name} is not finite")
    if float(losses["loss_mask"].detach()) <= 0 or float(losses["loss_dice"].detach()) <= 0:
        raise AssertionError("mask and Dice losses must both be positive")
    total = sum(losses.values())
    gradients = assert_expected_gradients(model, total)
    report = {
        "losses": {name: float(value.detach()) for name, value in losses.items()},
        "total_loss": float(total.detach()),
        "parameter_policy": policy,
        "bf16_frozen_parameters": precision,
        "gradient_policy": gradients,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    output = ROOT / "reports" / "loss_gradient_gate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
