from __future__ import annotations

import argparse
import json
from pathlib import Path

from aic_dino_m2f.config import load_and_validate_config
from aic_dino_m2f.engine.train_epoch import train_one_epoch
from aic_dino_m2f.runtime import build_training_runtime
from scripts.gpu_gate import require_idle_cuda


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded eight-image learning diagnostic")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline_v1.yaml"))
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    gpu = require_idle_cuda()
    config = load_and_validate_config(args.config)
    runtime = build_training_runtime(config, train_limit=8)
    history = []
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        metrics, global_step = train_one_epoch(
            model=runtime["model"], criterion=runtime["criterion"], loader=runtime["train_loader"],
            optimizer=runtime["optimizer"], scheduler=runtime["scheduler"], device=runtime["device"],
            accumulation_steps=int(runtime["accumulation_steps"]), epoch=epoch, max_epochs=args.epochs,
            global_step=global_step, use_bf16=True,
            gradient_clip_norm=float(config["training"]["gradient_clip_norm"]),
        )
        history.append({"epoch": epoch, **metrics})
    report = {"status": "completed_diagnostic", "gpu": gpu, "samples": 8, "history": history}
    path = Path(config["project_root"]) / "artifacts/overfit_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
