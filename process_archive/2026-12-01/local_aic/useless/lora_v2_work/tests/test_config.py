from pathlib import Path

import yaml

from sam3_lora_v2 import constants
from sam3_lora_v2.constants import (
    ALPHA,
    BASE_FINE_TUNING,
    DROPOUT,
    GRADIENT_CLIP,
    LORA_LR,
    MAX_EPOCHS,
    MIN_DELTA,
    PATIENCE,
    PROMPTS,
    RANK,
    REQUIRED_GROUPS,
    SAM3_INPUT_SIZE,
    SEED,
    SOURCE_SIZE,
    TRAIN_COUNT,
    VAL_COUNT,
    WEIGHT_DECAY,
    OPTIMIZER_ADAPTER_ONLY,
    RANDOM_AUGMENTATION,
)
from sam3_lora_v2.prompt_protocol import PROMPTS as PROTOCOL_PROMPTS


def test_frozen_v2_protocol_constants():
    assert constants.PROMPTS is PROTOCOL_PROMPTS
    assert PROMPTS == (
        "background", "building", "road", "water", "barren land",
        "vegetation", "agricultural land", "vehicle",
    )
    assert (SOURCE_SIZE, SAM3_INPUT_SIZE) == (1024, 1008)
    assert (RANK, ALPHA, DROPOUT) == (8, 16, 0.0)
    assert (GRADIENT_CLIP, LORA_LR, WEIGHT_DECAY) == (0.1, 1.0e-4, 0.0)
    assert (TRAIN_COUNT, VAL_COUNT, SEED) == (5597, 1399, 42)
    assert (MAX_EPOCHS, PATIENCE, MIN_DELTA) == (40, 8, 1.0e-4)
    assert REQUIRED_GROUPS == (
        "Vision Neck", "Text Encoder", "Fusion Encoder",
        "Transformer Decoder", "Pixel Decoder", "Semantic Head",
        "Presence Head",
    )


def test_yaml_matches_frozen_protocol_constants():
    config_path = Path(__file__).parents[1] / "configs" / "lora_v2.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["protocol"] == {
        "prompt_config": "configs/prompt_config.yaml",
        "text_prompt_execution": "one_batched_call_8_concepts",
    }
    assert config["source_size"] == SOURCE_SIZE
    assert config["model"]["input_size"] == SAM3_INPUT_SIZE
    assert config["model"]["base_fine_tuning"] is BASE_FINE_TUNING
    assert config["data"]["random_augmentation"] is RANDOM_AUGMENTATION
    assert config["optimizer"]["mode"] == "adapter-only"
    assert config["optimizer"]["adapter_only"] is OPTIMIZER_ADAPTER_ONLY
    assert OPTIMIZER_ADAPTER_ONLY is True
