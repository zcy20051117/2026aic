from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config
from PIL import Image
from xtuner.registry import BUILDER

from aic_sa2va.model_checks import (
    assert_bf16_frozen_base,
    assert_expected_gradients,
    assert_parameter_policy,
)
from scripts.train import resolve_collate_fn


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_QUERY_MODES = (
    "foreground_positive",
    "background_positive",
    "foreground_absent",
)


def _mask_labels(dataset: object, index: int) -> set[int]:
    data_root = Path(getattr(dataset, "data_root"))
    filename = str(getattr(dataset, "filenames")[index])
    with Image.open(data_root / "masks" / filename) as source:
        semantic = np.asarray(source.convert("L"), dtype=np.uint8)
    return {int(value) for value in np.unique(semantic)}


def find_pure_background_index(dataset: object) -> int:
    for index in range(len(getattr(dataset, "filenames"))):
        labels = _mask_labels(dataset, index)
        if 1 in labels and not labels.intersection(range(2, 9)):
            return index
    raise RuntimeError("training split contains no pure-Background sample")


def find_foreground_index(dataset: object) -> int:
    for index in range(len(getattr(dataset, "filenames"))):
        if _mask_labels(dataset, index).intersection(range(2, 9)):
            return index
    raise RuntimeError("training split contains no foreground sample")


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

    def check_sample(index: int, epoch: int) -> tuple[str, dict[str, object]]:
        dataset.set_epoch(epoch)
        record = dataset[index]
        mode = str(record["query_mode"])
        batch = move_to_cuda(collate([record])["data"])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = model(data=batch, mode="loss")
        for name in ("loss_mask", "loss_dice", "llm_loss"):
            value = losses[name]
            if not bool(torch.isfinite(value)):
                raise AssertionError(f"{mode}: {name} is not finite")
        if (
            float(losses["loss_mask"].detach()) <= 0
            or float(losses["loss_dice"].detach()) <= 0
        ):
            raise AssertionError(f"{mode}: mask and Dice losses must both be positive")
        total = sum(losses.values())
        gradients = assert_expected_gradients(model, total)
        result = {
            "filename": str(record["filename"]),
            "epoch": epoch,
            "target_class_id": int(record["target_class_id"]),
            "positive": bool(record["positive"]),
            "losses": {name: float(value.detach()) for name, value in losses.items()},
            "total_loss": float(total.detach()),
            "gradient_policy": gradients,
        }
        del batch, losses, total
        torch.clear_autocast_cache()
        return mode, result

    foreground_index = find_foreground_index(dataset)
    background_index = find_pure_background_index(dataset)
    checks: dict[str, dict[str, object]] = {}
    for index, epoch in (
        (foreground_index, 0),
        (background_index, 0),
        (background_index, 1),
    ):
        mode, result = check_sample(index, epoch)
        checks[mode] = result
    if set(checks) != set(REQUIRED_QUERY_MODES):
        raise AssertionError(
            f"gradient gate did not cover all query modes: {sorted(checks)}"
        )
    report = {
        "checked_query_modes": sorted(checks),
        "checks": checks,
        "parameter_policy": policy,
        "bf16_frozen_parameters": precision,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
    }
    output = ROOT / "reports" / "loss_gradient_gate.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
