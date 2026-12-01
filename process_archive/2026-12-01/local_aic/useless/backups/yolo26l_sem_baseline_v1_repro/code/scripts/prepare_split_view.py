from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from common.paths import DATA_VIEW, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, read_names

EXPECTED_SHA = "6ce1613e15800f5d8a9ef4bbe46eb0997fd587376a94699d2cce523343d92f0a"


def ensure_link(link: Path, target: Path) -> None:
    if not target.is_file():
        raise FileNotFoundError(target)
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"Wrong symlink target: {link} -> {link.resolve()}, expected {target}")
        return
    if link.exists():
        raise RuntimeError(f"Refusing to replace non-symlink: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def choose_crosscheck(val_names: list[str], n: int = 128) -> list[str]:
    rng = random.Random(42)
    chosen = rng.sample(sorted(val_names), n)
    present = set()
    for name in chosen:
        present.update(np.unique(np.asarray(Image.open(TRAIN_MASKS / name))).tolist())
    missing = set(range(1, 9)) - present
    if missing:
        candidates = []
        for name in sorted(val_names):
            ids = set(np.unique(np.asarray(Image.open(TRAIN_MASKS / name))).tolist())
            if ids & missing:
                candidates.append((name, ids))
                missing -= ids
                if not missing:
                    break
        for idx, (name, _) in enumerate(candidates, start=1):
            if name not in chosen:
                chosen[-idx] = name
    aggregate = set()
    for name in chosen:
        aggregate.update(np.unique(np.asarray(Image.open(TRAIN_MASKS / name))).tolist())
    if not set(range(1, 9)).issubset(aggregate):
        raise RuntimeError("Unable to build a cross-check subset covering all effective classes")
    return sorted(chosen)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sha = hashlib.sha256((SPLIT_ROOT / "fold_assignment.csv").read_bytes()).hexdigest()
    if sha != EXPECTED_SHA:
        raise RuntimeError(f"Frozen split SHA mismatch: {sha}")
    train_names = read_names(SPLIT_ROOT / "train.txt")
    val_names = read_names(SPLIT_ROOT / "val.txt")
    if (len(train_names), len(val_names), len(set(train_names) & set(val_names))) != (5597, 1399, 0):
        raise RuntimeError("Frozen split count/intersection check failed")
    if set(train_names) | set(val_names) != {p.name for p in TRAIN_IMAGES.glob("*.png")}:
        raise RuntimeError("Train/val union does not equal the 6996 official images")
    if not args.verify_only:
        for split, names in (("train", train_names), ("val", val_names)):
            for name in names:
                ensure_link(DATA_VIEW / "images" / split / name, TRAIN_IMAGES / name)
                ensure_link(DATA_VIEW / "masks" / split / name, TRAIN_MASKS / name)
        subset = choose_crosscheck(val_names)
        (DATA_VIEW / "crosscheck128.txt").write_text("\n".join(subset) + "\n", encoding="utf-8")
    counts = {}
    for kind in ("images", "masks"):
        for split, expected in (("train", 5597), ("val", 1399)):
            root = DATA_VIEW / kind / split
            files = list(root.glob("*.png")) if root.exists() else []
            valid = sum(p.is_file() and p.is_symlink() for p in files)
            counts[f"{kind}_{split}"] = valid
            if valid != expected:
                raise RuntimeError(f"{kind}/{split}: expected {expected} valid symlinks, got {valid}")
    print(json.dumps({"status": "PASS", "split_sha256": sha, **counts}, indent=2))


if __name__ == "__main__":
    main()
