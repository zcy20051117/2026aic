from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from aic_sa2va.contracts import assert_project_contract
from scripts.resolve_model_revision import build_hf_api


ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return json.loads((ROOT / "run_config.json").read_text(encoding="utf-8"))


def test_contract_accepts_only_frozen_v1_definition() -> None:
    cfg = load_config()
    assert_project_contract(cfg)
    assert cfg["model_id"] == "ByteDance/Sa2VA-Qwen3-VL-4B-SAM3"
    assert cfg["positive_only"] is True
    assert cfg["foreground_probability_threshold"] == 0.5
    assert cfg["train_count"] == 5597
    assert cfg["val_count"] == 1399


@pytest.mark.parametrize("key", ["train_root", "split_root", "train_list", "val_list"])
def test_contract_rejects_test1_paths(key: str) -> None:
    cfg = load_config()
    cfg[key] = "/root/autodl-tmp/aic/test_1"
    with pytest.raises(ValueError, match="Test1"):
        assert_project_contract(cfg)


def test_contract_rejects_augmentation() -> None:
    cfg = load_config()
    cfg["augmentation"]["horizontal_flip"] = True
    with pytest.raises(ValueError, match="augmentation"):
        assert_project_contract(cfg)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_id", "HarborYuan/Sa2VA-Qwen3-VL-4B-SAM3", "model_id"),
        ("positive_only", False, "positive_only"),
        ("foreground_probability_threshold", 0.4, "threshold"),
        ("train_count", 5596, "train_count"),
        ("val_count", 1400, "val_count"),
        ("fold_assignment_sha256", "bad", "split SHA"),
    ],
)
def test_contract_rejects_changed_baseline(field: str, value: object, message: str) -> None:
    cfg = copy.deepcopy(load_config())
    cfg[field] = value
    with pytest.raises(ValueError, match=message):
        assert_project_contract(cfg)


def test_revision_resolver_uses_reachable_hf_mirror_transport() -> None:
    assert build_hf_api().endpoint == "https://hf-mirror.com"
