from __future__ import annotations

import numpy as np


CLASS_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Vegetation",
    "Agricultural",
    "Vehicle",
)
NUM_CLASSES = len(CLASS_NAMES)
IGNORE_OFFICIAL_ID = 0
IGNORE_INTERNAL_ID = 255

_OFFICIAL_TO_INTERNAL = np.array([255, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
_INTERNAL_TO_OFFICIAL = np.arange(1, 9, dtype=np.uint8)


def map_official_to_internal(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    values = np.unique(array)
    invalid = values[(values < 0) | (values > 8)]
    if invalid.size:
        raise ValueError(f"Official mask contains invalid IDs: {invalid.tolist()}")
    return _OFFICIAL_TO_INTERNAL[array.astype(np.int64, copy=False)]


def map_internal_to_official(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    valid = (array >= 0) & (array < NUM_CLASSES)
    ignored = array == IGNORE_INTERNAL_ID
    if not np.all(valid | ignored):
        invalid = np.unique(array[~(valid | ignored)])
        raise ValueError(f"Internal mask contains invalid IDs: {invalid.tolist()}")
    result = np.zeros(array.shape, dtype=np.uint8)
    result[valid] = _INTERNAL_TO_OFFICIAL[array[valid].astype(np.int64, copy=False)]
    return result
