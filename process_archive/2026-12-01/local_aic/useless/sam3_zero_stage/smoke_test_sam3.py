"""Deterministic sampling helpers for the SAM3 zero-shot smoke run."""

from __future__ import annotations

from pathlib import PurePosixPath

import numpy as np


def select_uniform_smoke_names(names: list[str], count: int = 16) -> list[str]:
    """Select sorted, evenly spaced Fold0 names without consulting image contents."""
    ordered = sorted(str(name).strip() for name in names if str(name).strip())
    if len(ordered) != len(set(ordered)):
        raise ValueError("Fold0 contains duplicate filenames")
    if count < 1 or count > len(ordered):
        raise ValueError(f"Cannot select {count} names from {len(ordered)} Fold0 entries")
    for name in ordered:
        parts = {part.lower() for part in PurePosixPath(name).parts}
        if "test_1" in parts or "test1" in parts:
            raise ValueError("Test1 names are forbidden in Fold0 smoke selection")
    indices = np.linspace(0, len(ordered) - 1, num=count, dtype=np.int64)
    selected = [ordered[int(index)] for index in indices]
    if len(selected) != len(set(selected)):
        raise RuntimeError("Uniform sampling unexpectedly produced duplicate names")
    return selected
