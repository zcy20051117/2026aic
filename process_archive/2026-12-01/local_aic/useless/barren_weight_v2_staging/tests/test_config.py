from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from aic_dino_m2f.config import load_and_validate_config, validate_config


def test_baseline_config_locks_architecture_data_and_training_protocol() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "baseline_v1.yaml"
    config = load_and_validate_config(path)
    assert config["data"]["image_size"] == 1024
    assert config["data"]["train_count"] == 5597
    assert config["data"]["val_count"] == 1399
    assert config["model"]["backbone"] == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert config["model"]["interaction_indexes"] == [4, 11, 17, 23]
    assert config["model"]["hidden_dim"] == 256
    assert config["model"]["num_queries"] == 100
    assert config["model"]["transformer_decoder_layers"] == 9
    assert config["training"]["max_epochs"] == 150
    assert config["training"]["patience"] == 20
    assert config["training"]["target_effective_batch"] == 8
    assert config["loss"]["semantic_class_weights"] == [
        1.0,
        1.0,
        1.0,
        1.0,
        1.5,
        1.0,
        1.0,
        1.0,
    ]
    assert config["validation"]["loss_seed"] == 20260918
    assert "test_1" not in str(config).lower()

    changed = deepcopy(config)
    changed["data"]["image_size"] = 512
    with pytest.raises(ValueError, match="locked"):
        validate_config(changed)
