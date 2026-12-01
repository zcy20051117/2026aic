"""Frozen experiment contract shared by baseline-v1 modules."""

PROMPTS = (
    "background",
    "building",
    "road",
    "water",
    "barren land",
    "vegetation",
    "agricultural land",
    "vehicle",
)
OFFICIAL_IDS = tuple(range(1, 9))
SOURCE_SIZE = 1024
INPUT_SIZE = 1008
SEED = 42
MAX_EPOCHS = 40
PATIENCE = 8
MIN_DELTA = 1e-4

TRAINING_PROTOCOL = {
    "pretrained_source": "Justin331/sam3",
    "freeze": "none",
    "lora": False,
    "random_augmentation": False,
    "class_weighting": False,
    "special_sampling": False,
    "extra_custom_task_loss": False,
    "ignore_adaptation": "valid-pixel masking only",
    "test1": False,
}
