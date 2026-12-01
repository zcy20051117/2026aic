from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import yaml
from ultralytics.utils.metrics import SemanticMetrics

from common.custom_semantic import BaselineSemanticTrainer, attach_epoch_logger, attach_resolved_config
from common.paths import CODE_ROOT, SPLIT_ROOT

EXPECTED_SPLIT_SHA = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"


def check_fitness() -> None:
    source = inspect.getsource(SemanticMetrics.fitness.fget)
    metric = SemanticMetrics(names={i: str(i) for i in range(8)})
    metric._miou = 0.4321
    if metric.fitness != metric.miou or "return self.miou" not in source:
        raise RuntimeError("SemanticMetrics.fitness is not confirmed to be mIoU")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CODE_ROOT / "configs" / "yolo26l_sem_baseline_v1.yaml")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    check_fitness()
    sha = hashlib.sha256((SPLIT_ROOT / "fold_assignment.csv").read_bytes()).hexdigest()
    if sha != EXPECTED_SPLIT_SHA:
        raise RuntimeError(f"Split SHA mismatch: {sha}")
    cfg = yaml.safe_load(args.config.read_text())
    experiment_options = cfg.pop("experiment", None)
    if args.batch:
        cfg["batch"] = args.batch
    if args.workers is not None:
        cfg["workers"] = args.workers
    train_output = Path(cfg["project"]) / cfg["name"]
    if args.resume:
        last = train_output / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(last)
        cfg = {"resume": str(last), "task": "semantic"}
    elif train_output.exists():
        if not args.overwrite:
            raise FileExistsError(f"Training output exists: {train_output}. Use --resume or --overwrite explicitly.")
        cfg["exist_ok"] = True
    trainer = BaselineSemanticTrainer(overrides=cfg, experiment_options=experiment_options)
    trainer.add_callback("on_train_start", attach_resolved_config)
    trainer.add_callback("on_fit_epoch_end", attach_epoch_logger)
    trainer.train()


if __name__ == "__main__":
    main()
