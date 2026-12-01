from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from common.paths import SPLIT_ROOT


EXPECTED_SPLIT_SHA = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"
SUPPORTED_VALIDATION_FOLDS = (0, 1)


def load_fold_assignments(
    path: Path | None = None,
    expected_sha: str | None = EXPECTED_SPLIT_SHA,
) -> dict[str, int]:
    """Load and validate the frozen filename-to-fold mapping."""
    path = path or SPLIT_ROOT / "fold_assignment.csv"
    if expected_sha is not None:
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(f"Frozen split SHA mismatch: {actual_sha}")

    assignments: dict[str, int] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["filename", "fold"]:
            raise ValueError(f"Unexpected fold assignment header: {reader.fieldnames}")
        for row in reader:
            name = row["filename"].strip()
            if not name or name in assignments:
                raise ValueError(f"Missing or duplicate filename in {path}: {name!r}")
            fold = int(row["fold"])
            if fold not in range(5):
                raise ValueError(f"Invalid fold {fold} for {name}")
            assignments[name] = fold
    if not assignments:
        raise ValueError(f"No fold assignments found in {path}")
    return assignments


def split_names(assignments: dict[str, int], validation_fold: int) -> tuple[list[str], list[str]]:
    """Return deterministic train/validation names for one held-out fold."""
    if validation_fold not in SUPPORTED_VALIDATION_FOLDS:
        raise ValueError(f"validation_fold must be one of {SUPPORTED_VALIDATION_FOLDS}")
    validation = sorted(name for name, fold in assignments.items() if fold == validation_fold)
    train = sorted(name for name, fold in assignments.items() if fold != validation_fold)
    if not train or not validation or set(train) & set(validation):
        raise RuntimeError(f"Invalid partition for Fold{validation_fold}")
    if set(train) | set(validation) != set(assignments):
        raise RuntimeError(f"Incomplete partition for Fold{validation_fold}")
    return train, validation
