from __future__ import annotations

import numpy as np

OFFICIAL_NAMES = {
    0: "Ignore",
    1: "Background",
    2: "Building",
    3: "Road",
    4: "Water",
    5: "Barren",
    6: "Vegetation",
    7: "Agricultural",
    8: "Vehicle",
}
YOLO_NAMES = {i - 1: OFFICIAL_NAMES[i] for i in range(1, 9)}
OFFICIAL_TO_YOLO = np.array([255, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)


def official_to_yolo(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.size and (mask.min() < 0 or mask.max() > 8):
        raise ValueError(f"Illegal official mask IDs: {np.unique(mask).tolist()}")
    return OFFICIAL_TO_YOLO[mask]


def yolo_to_official(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.size and (mask.min() < 0 or mask.max() > 7):
        raise ValueError(f"Illegal YOLO prediction IDs: {np.unique(mask).tolist()}")
    return (mask.astype(np.uint8) + 1).astype(np.uint8)
