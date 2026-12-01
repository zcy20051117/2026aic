from __future__ import annotations

from collections.abc import Mapping, Sequence


EXPECTED_MODEL_ID = "ByteDance/Sa2VA-Qwen3-VL-4B-SAM3"
EXPECTED_TRAIN_COUNT = 5597
EXPECTED_VAL_COUNT = 1399
EXPECTED_SPLIT_SHA256 = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"


def _walk_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for child in value.values():
            yield from _walk_strings(child)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for child in value:
            yield from _walk_strings(child)


def assert_project_contract(config: dict) -> None:
    """Reject configuration drift from the reviewed Baseline V1 contract."""
    if any("/test_1" in text.lower().replace("\\", "/") for text in _walk_strings(config)):
        raise ValueError("Test1 paths are forbidden in Baseline V1")

    augmentation = config.get("augmentation", {})
    if not isinstance(augmentation, Mapping) or any(bool(value) for value in augmentation.values()):
        raise ValueError("augmentation must be completely disabled")

    if config.get("model_id") != EXPECTED_MODEL_ID:
        raise ValueError(f"model_id must be {EXPECTED_MODEL_ID}")
    if config.get("positive_only") is not True:
        raise ValueError("positive_only must be true for Baseline V1")
    if config.get("foreground_probability_threshold") != 0.5:
        raise ValueError("threshold must be the fixed probability value 0.5")
    if config.get("train_count") != EXPECTED_TRAIN_COUNT:
        raise ValueError(f"train_count must be {EXPECTED_TRAIN_COUNT}")
    if config.get("val_count") != EXPECTED_VAL_COUNT:
        raise ValueError(f"val_count must be {EXPECTED_VAL_COUNT}")
    if config.get("fold_assignment_sha256") != EXPECTED_SPLIT_SHA256:
        raise ValueError("split SHA does not match frozen split v1")

