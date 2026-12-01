"""Frozen SAM3 LoRA v1 experiment contract."""

PROMPTS = (
    "background", "building", "road", "water", "barren land",
    "vegetation", "agricultural land", "vehicle",
)
OFFICIAL_IDS = tuple(range(1, 9))
RANK = 8
ALPHA = 16
DROPOUT = 0.0
TARGET_LAST_BLOCKS = 6
TRAIN_COUNT = 5597
VAL_COUNT = 1399
INPUT_SIZE = 1008
SEED = 42
