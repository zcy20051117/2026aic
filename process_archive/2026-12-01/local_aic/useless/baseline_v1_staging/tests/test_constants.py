from pathlib import Path


def test_protocol_constants_are_frozen():
    from sam3_baseline_v1.constants import (
        INPUT_SIZE,
        MAX_EPOCHS,
        PATIENCE,
        PROMPTS,
        SEED,
        TRAINING_PROTOCOL,
    )

    assert PROMPTS == (
        "background",
        "building",
        "road",
        "water",
        "barren land",
        "vegetation",
        "agricultural land",
        "vehicle",
    )
    assert INPUT_SIZE == 1008
    assert SEED == 42
    assert MAX_EPOCHS == 40
    assert PATIENCE == 8
    assert TRAINING_PROTOCOL["freeze"] == "none"
    assert TRAINING_PROTOCOL["lora"] is False
    assert TRAINING_PROTOCOL["random_augmentation"] is False
    assert TRAINING_PROTOCOL["class_weighting"] is False


def test_yaml_config_carries_official_optimizer_contract():
    config = Path(__file__).parents[1] / "configs" / "baseline_v1.yaml"
    text = config.read_text(encoding="utf-8")

    assert "optimizer: AdamW" in text
    assert "transformer: 8.0e-05" in text
    assert "vision: 2.5e-05" in text
    assert "language: 5.0e-06" in text
    assert "gradient_accumulation: 4" in text
