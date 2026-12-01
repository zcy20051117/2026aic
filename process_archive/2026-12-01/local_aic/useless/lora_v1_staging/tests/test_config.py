from sam3_lora_v1.constants import (
    ALPHA,
    DROPOUT,
    PROMPTS,
    RANK,
    TARGET_LAST_BLOCKS,
    TRAIN_COUNT,
    VAL_COUNT,
)


def test_lora_protocol_is_frozen():
    assert (RANK, ALPHA, DROPOUT, TARGET_LAST_BLOCKS) == (8, 16, 0.0, 6)
    assert (TRAIN_COUNT, VAL_COUNT) == (5597, 1399)
    assert PROMPTS == (
        "background", "building", "road", "water", "barren land",
        "vegetation", "agricultural land", "vehicle",
    )
