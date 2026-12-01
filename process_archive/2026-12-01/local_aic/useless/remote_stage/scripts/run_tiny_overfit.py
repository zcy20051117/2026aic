from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from aic_sa2va.checkpointing import sha256_file
from scripts.train import checkpoint_metadata


ROOT = Path(__file__).resolve().parents[1]
MIN_FREE_BYTES = 12 * 1024**3


def write_gate(path: Path, *, status: str, **details: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"status": status, **details}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume")
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if not 32 <= args.images <= 64:
        raise SystemExit("--images must be between 32 and 64")
    if not 2 <= args.epochs <= 8:
        raise SystemExit("--epochs must be between 2 and 8")
    report_path = ROOT / "tiny_overfit" / "report.md"
    gate_path = ROOT / "tiny_overfit" / "gate.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        report_path.write_text(
            "# Tiny-overfit Gate\n\n- Status: BLOCKED\n"
            "- Reason: CUDA is unavailable; restart AutoDL with a GPU.\n",
            encoding="utf-8",
        )
        write_gate(
            gate_path,
            status="BLOCKED",
            reason="CUDA is unavailable; restart AutoDL with a GPU",
            images=args.images,
            epochs=args.epochs,
        )
        raise SystemExit("GPU_GATE_BLOCKED: CUDA is unavailable; restart AutoDL with a GPU")
    free_bytes = shutil.disk_usage(ROOT).free
    if free_bytes < MIN_FREE_BYTES:
        free_gib = free_bytes / 1024**3
        write_gate(
            gate_path,
            status="BLOCKED",
            reason=f"only {free_gib:.1f} GiB free; tiny-overfit requires at least 12 GiB",
            images=args.images,
            epochs=args.epochs,
        )
        raise SystemExit(
            f"DISK_GATE_BLOCKED: only {free_gib:.1f} GiB free; provide at least 12 GiB"
        )
    config = json.loads((ROOT / "configs" / "tiny_overfit_v1.json").read_text(encoding="utf-8"))
    config["train_images"] = args.images
    config["validation_images"] = args.images
    config["max_epochs"] = args.epochs
    runtime_config = ROOT / "tiny_overfit" / "runtime_config.json"
    runtime_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    metrics_path = ROOT / "runs" / "tiny_overfit_v1" / "metrics.jsonl"
    if metrics_path.exists() and not args.resume:
        write_gate(
            gate_path,
            status="BLOCKED",
            reason="existing tiny-overfit metrics require --resume or an explicit archive",
            images=args.images,
            epochs=args.epochs,
        )
        raise SystemExit("TINY_OVERFIT_GATE_BLOCKED: existing metrics; use --resume or archive them")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--config",
        str(runtime_config),
    ]
    if args.resume:
        command.extend(["--resume", args.resume])
    return_code = subprocess.call(command, cwd=ROOT)
    if return_code:
        report_path.write_text(
            f"# Tiny-overfit Gate\n\n- Status: FAIL\n- Training exit code: {return_code}\n",
            encoding="utf-8",
        )
        write_gate(
            gate_path,
            status="FAIL",
            reason=f"training exited with code {return_code}",
            images=args.images,
            epochs=args.epochs,
        )
        raise SystemExit(return_code)
    records = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    first, last = records[0], records[-1]
    loss_decreased = last["loss_mask"] < first["loss_mask"]
    iou_increased = last["miou"] > first["miou"]
    passed = loss_decreased and iou_increased
    checkpoint = ROOT / "checkpoints" / "tiny_overfit_v1" / "best.pt"
    report_path.write_text(
        "# Tiny-overfit Gate\n\n"
        f"- Status: {'PASS' if passed else 'FAIL'}\n"
        f"- Epochs: {len(records)}\n"
        f"- Mask loss: {first['loss_mask']:.6f} -> {last['loss_mask']:.6f}\n"
        f"- Binary IoU: {first['miou']:.6f} -> {last['miou']:.6f}\n",
        encoding="utf-8",
    )
    write_gate(
        gate_path,
        status="PASS" if passed else "FAIL",
        images=args.images,
        epochs=len(records),
        first_mask_loss=first["loss_mask"],
        last_mask_loss=last["loss_mask"],
        first_miou=first["miou"],
        last_miou=last["miou"],
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256_file(checkpoint),
        checkpoint_metadata=checkpoint_metadata(config),
    )
    if not passed:
        raise SystemExit("TINY_OVERFIT_FAIL: loss decrease and IoU increase were not both observed")


if __name__ == "__main__":
    main()
