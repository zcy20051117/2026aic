from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

from .labels import FOREGROUND_IDS


@dataclass(frozen=True)
class TrainingQuery:
    class_id: int
    positive: bool
    mode: str


def _stable_offset(filename: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{filename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def select_positive_class(
    filename: str,
    epoch: int,
    present_ids: Iterable[int],
    seed: int = 42,
) -> int:
    """Choose one present foreground class deterministically per image/epoch."""
    present = tuple(sorted(set(int(value) for value in present_ids)))
    if not present or any(value not in FOREGROUND_IDS for value in present):
        raise ValueError("present_ids must contain valid foreground IDs in 2..8")
    digest = hashlib.sha256(f"{seed}:{filename}:{epoch}".encode("utf-8")).digest()
    return present[int.from_bytes(digest[:8], "big") % len(present)]


def select_training_query(
    filename: str,
    epoch: int,
    present_ids: Iterable[int],
    has_background: bool,
    seed: int = 42,
) -> TrainingQuery:
    """Select a foreground-first training query for one image and epoch."""
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    present = tuple(sorted(set(int(value) for value in present_ids)))
    if any(value not in FOREGROUND_IDS for value in present):
        raise ValueError("present_ids must contain only foreground IDs in 2..8")
    if present:
        return TrainingQuery(
            class_id=select_positive_class(filename, epoch, present, seed),
            positive=True,
            mode="foreground_positive",
        )
    if not has_background:
        raise ValueError("semantic mask has no valid training pixels")

    offset = _stable_offset(filename, seed)
    if (offset + epoch) % 2 == 0:
        return TrainingQuery(class_id=1, positive=True, mode="background_positive")
    class_id = FOREGROUND_IDS[(offset + epoch // 2) % len(FOREGROUND_IDS)]
    return TrainingQuery(class_id=class_id, positive=False, mode="foreground_absent")
