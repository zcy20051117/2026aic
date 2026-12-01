from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aic_sa2va.checkpointing import load_trainable_checkpoint, sha256_file
from scripts.train import (
    build_real_components,
    checkpoint_metadata,
    load_run_config,
    make_evaluator,
    seed_everything,
)


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=64)
    parser.add_argument("--all-prompts", action="store_true", required=True)
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "tiny_overfit_v1" / "best.pt"),
    )
    args = parser.parse_args()
    report_path = ROOT / "reports" / "validation_throughput.md"
    gate_path = ROOT / "reports" / "validation_throughput.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        report_path.write_text(
            "# Validation Throughput Dry-run\n\n- Status: BLOCKED\n"
            "- Reason: CUDA is unavailable; restart AutoDL with a GPU.\n",
            encoding="utf-8",
        )
        gate_path.write_text(
            json.dumps({"status": "BLOCKED", "reason": "CUDA unavailable"}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise SystemExit("GPU_GATE_BLOCKED: CUDA is unavailable; restart AutoDL with a GPU")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        gate_path.write_text(
            json.dumps({"status": "BLOCKED", "reason": f"missing {checkpoint}"}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise SystemExit(f"TINY_OVERFIT_GATE_BLOCKED: missing {checkpoint}")
    config = json.loads((ROOT / "configs" / "formal_v1.json").read_text(encoding="utf-8"))
    config["validation_images"] = args.images
    seed_everything(config["seed"])
    _, _, _, model, processor = build_real_components(config)
    tiny_runtime = ROOT / "tiny_overfit" / "runtime_config.json"
    if not tiny_runtime.is_file():
        raise SystemExit(f"TINY_OVERFIT_GATE_BLOCKED: missing {tiny_runtime}")
    tiny_config = load_run_config(tiny_runtime)
    tiny_metadata = checkpoint_metadata(tiny_config)
    load_trainable_checkpoint(
        checkpoint,
        model,
        restore_rng=False,
        expected_metadata=tiny_metadata,
    )
    run_dir = ROOT / "runs" / "throughput_dry_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluator = make_evaluator(model, processor, config, run_dir)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        result = evaluator(model.eval(), 0)
    elapsed = time.perf_counter() - started
    prompt_count = args.images * 7
    prompts_per_second = prompt_count / elapsed
    extrapolated_seconds = 9793 / prompts_per_second
    report = (
        "# Validation Throughput Dry-run\n\n"
        "- Status: PASS\n"
        f"- Images / prompts measured: {args.images} / {prompt_count}\n"
        f"- Elapsed seconds: {elapsed:.3f}\n"
        f"- Prompts/second: {prompts_per_second:.6f}\n"
        f"- Seconds per image (7 prompts): {elapsed / args.images:.3f}\n"
        f"- Extrapolated Fold0 seconds/hours: {extrapolated_seconds:.1f} / {extrapolated_seconds / 3600:.3f}\n"
        f"- Peak VRAM bytes: {torch.cuda.max_memory_allocated()}\n"
    )
    report_path.write_text(report, encoding="utf-8")
    gate_path.write_text(
        json.dumps(
            {
                "status": "PASS",
                "images": args.images,
                "prompt_count": prompt_count,
                "elapsed_seconds": elapsed,
                "prompts_per_second": prompts_per_second,
                "extrapolated_fold0_seconds": extrapolated_seconds,
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "checkpoint_sha256": sha256_file(checkpoint),
                "checkpoint_metadata": tiny_metadata,
                "formal_metadata": checkpoint_metadata(
                    json.loads((ROOT / "configs" / "formal_v1.json").read_text(encoding="utf-8"))
                ),
                "tiny_gate_sha256": sha256_file(ROOT / "tiny_overfit" / "gate.json"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
