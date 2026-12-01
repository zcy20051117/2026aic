from __future__ import annotations

import hashlib
from collections.abc import Iterable

from .labels import FOREGROUND_IDS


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

