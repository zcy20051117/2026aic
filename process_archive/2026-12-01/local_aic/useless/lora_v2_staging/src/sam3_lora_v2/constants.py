"""Immutable SAM3 LoRA v2 experiment protocol constants."""

PROMPTS = (
    "background", "building", "road", "water", "barren land",
    "vegetation", "agricultural land", "vehicle",
)
OFFICIAL_IDS = tuple(range(1, 9))
SOURCE_SIZE = 1024
SAM3_INPUT_SIZE = 1008
RANK = 8
ALPHA = 16
DROPOUT = 0.0
GRADIENT_CLIP = 0.1
LORA_LR = 1.0e-4
WEIGHT_DECAY = 0.0
TRAIN_COUNT = 5597
VAL_COUNT = 1399
SEED = 42
MAX_EPOCHS = 40
PATIENCE = 8
MIN_DELTA = 1.0e-4
RANDOM_AUGMENTATION = False
BASE_FINE_TUNING = False
OPTIMIZER_ADAPTER_ONLY = True
REQUIRED_GROUPS = (
    "Vision Neck", "Text Encoder", "Fusion Encoder", "Transformer Decoder",
    "Pixel Decoder", "Semantic Head", "Presence Head",
)
