from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.train_epoch import train_one_epoch
from aic_dino_m2f.engine.validate import validate_fold0
from aic_dino_m2f.runtime import build_training_runtime
from scripts.gpu_gate import require_idle_cuda


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe physical batches 1, 2, and 4")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_v1.yaml"))
    args = parser.parse_args()
    gpu = require_idle_cuda()
    config = load_and_validate_config(args.config)
    results = []
    for batch_size in tqdm((1, 2, 4), desc="batch probe", dynamic_ncols=True):
        try:
            runtime = build_training_runtime(config, train_limit=8, physical_batch_size=batch_size)
            torch.cuda.reset_peak_memory_stats()
            metrics, _ = train_one_epoch(
                model=runtime["model"], criterion=runtime["criterion"], loader=runtime["train_loader"],
                optimizer=runtime["optimizer"], scheduler=runtime["scheduler"], device=runtime["device"],
                accumulation_steps=8 // batch_size, epoch=1, max_epochs=1, global_step=0,
                use_bf16=True, gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
            )
            results.append({"batch_size": batch_size, "status": "passed", "metrics": metrics, "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30})
        except torch.OutOfMemoryError as error:
            results.append({"batch_size": batch_size, "status": "oom", "error": str(error)})
        finally:
            if "runtime" in locals():
                del runtime
            gc.collect()
            torch.cuda.empty_cache()
    stable = [
        item for item in results
        if item["status"] == "passed" and gpu["total_memory_gib"] - item["peak_memory_gib"] >= 2.5
    ]
    if not stable:
        raise RuntimeError("No physical batch has the required 2.5 GiB memory margin")
    selected = max(stable, key=lambda item: item["batch_size"])
    runtime = build_training_runtime(config, physical_batch_size=int(selected["batch_size"]))
    torch.cuda.reset_peak_memory_stats()
    validation_metrics, _ = validate_fold0(
        model=runtime["model"], loader=runtime["val_loader"], device=runtime["device"],
        expected_samples=1399, query_chunk=int(config["validation"]["query_chunk"]),
        description="probe full Fold0",
    )
    validation_peak = torch.cuda.max_memory_allocated() / 2**30
    serializable_validation = {
        key: value.tolist() if hasattr(value, "tolist") else value
        for key, value in validation_metrics.items()
    }
    estimated_train_seconds = float(selected["metrics"]["seconds"]) * 5597 / 8
    report = {
        "gpu": gpu,
        "results": results,
        "selection": {
            "physical_batch_size": int(selected["batch_size"]),
            "accumulation_steps": 8 // int(selected["batch_size"]),
            "effective_batch_size": 8,
            "training_margin_gib": gpu["total_memory_gib"] - float(selected["peak_memory_gib"]),
        },
        "full_fold0_validation": {
            "metrics": serializable_validation,
            "peak_memory_gib": validation_peak,
        },
        "estimated_epoch_seconds": estimated_train_seconds + float(validation_metrics["seconds"]),
        "estimated_150_epoch_hours": (estimated_train_seconds + float(validation_metrics["seconds"])) * 150 / 3600,
    }
    path = Path(config["project_root"]) / "artifacts/probe_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
