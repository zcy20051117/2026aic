"""Static and runtime evidence collection for the fixed SAM3 zero-shot protocol."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _array_summary(value: Any) -> dict[str, Any] | None:
    """Return stable evidence for tensor-like values without retaining contents."""
    candidate = value
    for method in ("detach", "cpu"):
        fn = getattr(candidate, method, None)
        if callable(fn):
            candidate = fn()
    as_numpy = getattr(candidate, "numpy", None)
    if callable(as_numpy):
        candidate = as_numpy()
    if not isinstance(candidate, np.ndarray):
        return None
    return {
        "shape": [int(item) for item in candidate.shape],
        "dtype": str(candidate.dtype),
        "min": float(candidate.min()) if candidate.size else None,
        "max": float(candidate.max()) if candidate.size else None,
    }


def summarize_value(value: Any, *, depth: int = 0, max_depth: int = 3) -> dict[str, Any] | str | int | float | bool | None:
    """Serialize API evidence safely, preserving tensor metadata and score labels."""
    array = _array_summary(value)
    if array is not None:
        return array
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if depth >= max_depth:
        return {"type": type(value).__name__, "truncated": True}
    if isinstance(value, Mapping):
        return {
            "type": type(value).__name__,
            "items": {str(key): summarize_value(item, depth=depth + 1) for key, item in value.items()},
        }
    attributes = {
        name: summarize_value(getattr(value, name), depth=depth + 1)
        for name in sorted(vars(value))
        if not name.startswith("_")
    }
    return {"type": type(value).__name__, "attributes": attributes}


def write_static_inspection(model_root: Path, output: Path) -> None:
    """Record local model files only; this intentionally performs no model loading."""
    root = Path(model_root).resolve()
    payload = {
        "mode": "static_only",
        "model_root": str(root),
        "files": [
            {"path": path.relative_to(root).as_posix(), "size": path.stat().st_size}
            for path in sorted(root.rglob("*"))
            if path.is_file()
        ],
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
