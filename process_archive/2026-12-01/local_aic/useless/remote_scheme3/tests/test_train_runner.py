from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from aic_sa2va.checkpointing import load_trainable_checkpoint
from aic_sa2va.run_state import RunState
from aic_sa2va.train_loop import run_training
from scripts.train import INTEGRATION_SOURCE_PATHS, make_training_factory


class FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, data, mode="loss"):
        loss = (self.weight - data["target"]).square()
        return {"loss_mask": loss, "loss_dice": loss * 0.5, "llm_loss": loss * 0.25}


def components():
    model = FakeModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return model, optimizer, scheduler


def batches(epoch: int):
    return [{"target": torch.tensor(1.0)}, {"target": torch.tensor(1.0)}]


def test_cpu_smoke_loop_writes_metrics_checkpoints_and_resumes(tmp_path: Path) -> None:
    model, optimizer, scheduler = components()
    state = run_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        batches_for_epoch=batches,
        evaluate=lambda model, epoch: {"miou": 0.1 + epoch},
        output_dir=tmp_path,
        max_epochs=1,
        accumulation_steps=1,
    )
    assert state.epoch == 1
    assert state.samples_seen == 2
    assert (tmp_path / "checkpoints" / "last.pt").is_file()
    assert (tmp_path / "checkpoints" / "best.pt").is_file()
    best_payload = torch.load(
        tmp_path / "checkpoints" / "best.pt", map_location="cpu", weights_only=False
    )
    last_payload = torch.load(
        tmp_path / "checkpoints" / "last.pt", map_location="cpu", weights_only=False
    )
    assert best_payload["optimizer"] is None
    assert best_payload["scheduler"] is None
    assert last_payload["optimizer"] is not None

    resumed_model, resumed_optimizer, resumed_scheduler = components()
    restored = load_trainable_checkpoint(
        tmp_path / "checkpoints" / "last.pt",
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
    )
    final = run_training(
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        batches_for_epoch=batches,
        evaluate=lambda model, epoch: {"miou": 0.1 + epoch},
        output_dir=tmp_path,
        max_epochs=2,
        accumulation_steps=1,
        initial_state=restored,
    )
    assert final.epoch == 2
    assert final.samples_seen == 4
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in records] == [1, 2]


def test_training_clears_autocast_cache_after_each_validation(
    monkeypatch, tmp_path: Path
) -> None:
    events: list[str] = []

    class RecordingModel(FakeModel):
        def forward(self, data, mode="loss"):
            events.append(f"train:{data['epoch']}")
            return super().forward(data, mode)

    model = RecordingModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    monkeypatch.setattr(torch, "clear_autocast_cache", lambda: events.append("clear"))

    run_training(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        batches_for_epoch=lambda epoch: [
            {"target": torch.tensor(1.0), "epoch": epoch}
        ],
        evaluate=lambda model, epoch: events.append(f"eval:{epoch}")
        or {"miou": float(epoch)},
        output_dir=tmp_path,
        max_epochs=2,
        accumulation_steps=1,
    )

    for evaluation in ("eval:1", "eval:2"):
        evaluation_index = events.index(evaluation)
        assert events[evaluation_index + 1] == "clear"


def test_formal_and_tiny_configs_have_distinct_validation_contracts() -> None:
    root = Path(__file__).resolve().parents[1]
    formal = json.loads((root / "configs" / "formal_v1.json").read_text())
    tiny = json.loads((root / "configs" / "tiny_overfit_v1.json").read_text())
    assert formal["max_epochs"] == 8
    assert formal["validation_images"] == 1399
    assert formal["validation_mode"] == "all_prompts"
    assert formal["validation_source"] == "fold0"
    assert tiny["max_epochs"] == 3
    assert tiny["scheduler_max_epochs"] == 8
    assert tiny["train_images"] == 64
    assert tiny["validation_images"] == 64
    assert tiny["validation_mode"] == "positive"
    assert tiny["validation_source"] == "train"
    assert tiny["fixed_dataset_epoch"] == 0


def test_training_factory_logs_query_mode_counts(capsys) -> None:
    class QueryDataset:
        filenames = ("foreground.png", "background.png", "absent.png")

        def __init__(self) -> None:
            self.epoch = -1

        def __len__(self) -> int:
            return len(self.filenames)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __getitem__(self, index: int) -> dict[str, object]:
            modes = (
                "foreground_positive",
                "background_positive",
                "foreground_absent",
            )
            return {"query_mode": modes[index], "value": torch.tensor(index)}

    dataset = QueryDataset()
    config = {
        "train_images": None,
        "seed": 42,
        "fixed_dataset_epoch": None,
    }
    factory, size = make_training_factory(
        dataset,
        lambda instances: {"data": {"value": instances[0]["value"]}},
        config,
        torch.device("cpu"),
    )
    assert size == 3
    assert len(list(factory(2))) == 3
    assert dataset.epoch == 2
    output = capsys.readouterr().out
    assert '"event": "training_query_counts"' in output
    assert '"foreground_positive": 1' in output
    assert '"background_positive": 1' in output
    assert '"foreground_absent": 1' in output


def test_checkpoint_source_manifest_includes_query_policy_and_prompts() -> None:
    assert "aic_sa2va/sampling.py" in INTEGRATION_SOURCE_PATHS
    assert "prompts/prompts_v1.json" in INTEGRATION_SOURCE_PATHS
