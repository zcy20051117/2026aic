from __future__ import annotations

import numpy as np
import torch

from .constants import IGNORE_INTERNAL_ID, NUM_CLASSES


def semantic_to_m2f_target(semantic_mask: np.ndarray) -> dict[str, object]:
    semantic = np.asarray(semantic_mask)
    if semantic.ndim != 2:
        raise ValueError(f"Expected [H,W] semantic mask, got {semantic.shape}")
    valid = semantic != IGNORE_INTERNAL_ID
    if np.any(valid & ((semantic < 0) | (semantic >= NUM_CLASSES))):
        invalid = np.unique(semantic[valid & ((semantic < 0) | (semantic >= NUM_CLASSES))])
        raise ValueError(f"Internal target contains invalid IDs: {invalid.tolist()}")

    labels_numpy = np.unique(semantic[valid]).astype(np.int64, copy=False)
    labels = torch.from_numpy(labels_numpy.copy())
    if labels_numpy.size:
        masks_numpy = np.stack([(semantic == class_id) & valid for class_id in labels_numpy])
    else:
        masks_numpy = np.empty((0, *semantic.shape), dtype=np.bool_)
    masks = torch.from_numpy(masks_numpy)
    valid_mask = torch.from_numpy(valid.astype(np.bool_, copy=True))
    return {
        "labels": labels,
        "masks": masks,
        "valid_mask": valid_mask,
        "skip_supervision": not bool(valid.any()),
    }
