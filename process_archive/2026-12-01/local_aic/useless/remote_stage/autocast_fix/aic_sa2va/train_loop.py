from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpointing import save_trainable_checkpoint
from .run_state import EarlyStopping, RunState


BatchFactory = Callable[[int], Iterable[dict[str, Any]]]
Evaluator = Callable[[nn.Module, int], dict[str, float]]


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_csv(path: Path, record: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def run_training(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    batches_for_epoch: BatchFactory,
    evaluate: Evaluator,
    output_dir: str | Path,
    checkpoint_dir: str | Path | None = None,
    max_epochs: int,
    accumulation_steps: int,
    initial_state: RunState | None = None,
    early_stopping_patience: int = 2,
    early_stopping_min_delta: float = 0.001,
    gradient_clip: float = 1.0,
    checkpoint_metadata: dict[str, Any] | None = None,
) -> RunState:
    if max_epochs < 1 or accumulation_steps < 1:
        raise ValueError("max_epochs and accumulation_steps must be positive")
    destination = Path(output_dir)
    checkpoints = Path(checkpoint_dir) if checkpoint_dir is not None else destination / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    state = initial_state or RunState()
    stopping = EarlyStopping(
        patience=early_stopping_patience,
        min_delta=early_stopping_min_delta,
        best_score=state.best_miou,
        non_improving_epochs=state.non_improving_epochs,
    )

    for epoch_index in range(state.epoch, max_epochs):
        started = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums: dict[str, float] = {}
        batch_count = 0
        pending = 0
        uses_cuda = any(parameter.is_cuda for parameter in model.parameters())
        for batch in batches_for_epoch(epoch_index):
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=uses_cuda,
            ):
                losses = model(data=batch, mode="loss")
            total = sum(losses.values())
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"non-finite loss at epoch {epoch_index + 1}")
            (total / accumulation_steps).backward()
            pending += 1
            batch_count += 1
            state.samples_seen += 1
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
            if pending == accumulation_steps:
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    gradient_clip,
                    error_if_nonfinite=True,
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                state.global_step += 1
                pending = 0
        if batch_count == 0:
            raise ValueError("training epoch yielded no batches")
        if pending:
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                gradient_clip,
                error_if_nonfinite=True,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            state.global_step += 1

        model.eval()
        with torch.inference_mode():
            validation = evaluate(model, epoch_index + 1)
        torch.clear_autocast_cache()
        miou = float(validation["miou"])
        if not math.isfinite(miou):
            raise FloatingPointError("validation mIoU is non-finite")
        improved, should_stop = stopping.update(miou)
        state.epoch = epoch_index + 1
        state.best_miou = stopping.best_score
        state.non_improving_epochs = stopping.non_improving_epochs
        if improved:
            state.best_epoch = state.epoch

        record: dict[str, Any] = {
            "epoch": state.epoch,
            "global_step": state.global_step,
            "samples_seen": state.samples_seen,
            "train_seconds": time.perf_counter() - started,
            "miou": miou,
            "best_miou": state.best_miou,
            "best_epoch": state.best_epoch,
            "non_improving_epochs": state.non_improving_epochs,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        record.update({name: value / batch_count for name, value in sums.items()})
        for name, value in validation.items():
            if name != "miou" and isinstance(value, (int, float)):
                record[f"val_{name}"] = value
        _append_jsonl(destination / "metrics.jsonl", record)
        _append_csv(destination / "metrics.csv", record)

        if improved:
            save_trainable_checkpoint(
                checkpoints / "best.pt",
                model,
                optimizer,
                scheduler,
                state,
                metadata=checkpoint_metadata,
                include_optimizer_state=False,
            )
        save_trainable_checkpoint(
            checkpoints / "last.pt",
            model,
            optimizer,
            scheduler,
            state,
            metadata=checkpoint_metadata,
        )
        if should_stop:
            break
    return state
