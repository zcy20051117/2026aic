from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from aic_sa2va.checkpointing import (
    load_trainable_checkpoint,
    save_trainable_checkpoint,
    sha256_file,
)
from aic_sa2va.run_state import RunState
from scripts.train import checkpoint_metadata, immutable_run_config_sha256


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.frozen = nn.Linear(2, 2)
        self.trainable = nn.Linear(2, 1)
        self.frozen.requires_grad_(False)


def test_trainable_checkpoint_round_trip_excludes_frozen_base(tmp_path: Path) -> None:
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.trainable.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    state = RunState(epoch=2, global_step=11, best_miou=0.42, best_epoch=1)
    expected = {name: value.detach().clone() for name, value in model.trainable.state_dict().items()}
    path = tmp_path / "last.pt"

    digest = save_trainable_checkpoint(path, model, optimizer, scheduler, state)
    payload = torch.load(path, map_location="cpu", weights_only=False)

    assert len(digest) == 64
    assert set(payload["trainable_state"]) == {
        "trainable.weight",
        "trainable.bias",
    }
    assert not any(name.startswith("frozen.") for name in payload["trainable_state"])

    with torch.no_grad():
        model.trainable.weight.zero_()
        model.trainable.bias.zero_()
    restored = load_trainable_checkpoint(path, model, optimizer, scheduler)
    assert restored == state
    for name, value in model.trainable.state_dict().items():
        torch.testing.assert_close(value, expected[name])


def test_checkpoint_rejects_metadata_mismatch_before_restoring_weights(tmp_path: Path) -> None:
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.trainable.parameters(), lr=0.1)
    path = tmp_path / "last.pt"
    metadata = {
        "run_name": "formal_v1",
        "model_id": "ByteDance/Sa2VA-Qwen3-VL-4B-SAM3",
        "model_revision": "pinned-sha",
        "split_sha256": "split-a",
        "config_sha256": "config-a",
    }
    save_trainable_checkpoint(
        path,
        model,
        optimizer,
        None,
        RunState(epoch=1),
        metadata=metadata,
    )
    original = model.trainable.weight.detach().clone()
    with torch.no_grad():
        model.trainable.weight.add_(10)
    changed = model.trainable.weight.detach().clone()

    wrong = {**metadata, "split_sha256": "split-b"}
    try:
        load_trainable_checkpoint(path, model, optimizer, expected_metadata=wrong)
    except ValueError as error:
        assert "checkpoint metadata mismatch" in str(error)
        assert "split_sha256" in str(error)
    else:
        raise AssertionError("metadata mismatch was accepted")

    torch.testing.assert_close(model.trainable.weight, changed)
    assert not torch.equal(original, changed)


def test_stop_horizon_does_not_change_immutable_run_contract() -> None:
    first = {"run_name": "tiny", "max_epochs": 3, "scheduler_max_epochs": 8}
    extended = {**first, "max_epochs": 5}
    assert immutable_run_config_sha256(first) == immutable_run_config_sha256(extended)


def test_checkpoint_contract_fingerprints_live_official_patch() -> None:
    root = Path(__file__).resolve().parents[1]
    config = json.loads(
        (root / "configs" / "tiny_overfit_v1.json").read_text(encoding="utf-8")
    )
    metadata = checkpoint_metadata(config)
    assert metadata["sa2va_patch_sha256"] == sha256_file(
        root / "patches" / "sa2va_valid_mask.patch"
    )
    assert len(metadata["integration_source_sha256"]) == 64


def test_model_only_checkpoint_refuses_optimizer_resume(tmp_path: Path) -> None:
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.trainable.parameters(), lr=0.1)
    path = tmp_path / "best.pt"
    save_trainable_checkpoint(
        path,
        model,
        optimizer,
        None,
        RunState(epoch=1),
        include_optimizer_state=False,
    )
    try:
        load_trainable_checkpoint(path, model, optimizer)
    except ValueError as error:
        assert "resume from last.pt" in str(error)
    else:
        raise AssertionError("model-only best checkpoint was accepted for optimizer resume")
