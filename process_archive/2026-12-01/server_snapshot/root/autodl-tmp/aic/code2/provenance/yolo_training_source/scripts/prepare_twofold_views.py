from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from common.labels import YOLO_NAMES
from common.paths import CODE_ROOT, TRAIN_IMAGES, TRAIN_MASKS
from common.twofold import EXPECTED_SPLIT_SHA, SUPPORTED_VALIDATION_FOLDS, load_fold_assignments, split_names


VIEW_ROOT = CODE_ROOT / "data_views" / "twofold"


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


def verify_links(root: Path, names: list[str], source: Path) -> int:
    actual = {path.name for path in root.glob("*.png")}
    expected = set(names)
    if actual != expected:
        missing = sorted(expected - actual)[:5]
        extra = sorted(actual - expected)[:5]
        raise RuntimeError(f"View mismatch at {root}: missing={missing}, extra={extra}")
    for name in names:
        link = root / name
        if not link.is_symlink() or link.resolve() != (source / name).resolve():
            raise RuntimeError(f"Invalid view link: {link}")
    return len(actual)


def prepare_fold(validation_fold: int, verify_only: bool = False) -> dict:
    assignments = load_fold_assignments()
    official_images = {path.name for path in TRAIN_IMAGES.glob("*.png")}
    official_masks = {path.name for path in TRAIN_MASKS.glob("*.png")}
    if set(assignments) != official_images or set(assignments) != official_masks:
        raise RuntimeError("Frozen fold assignments do not exactly match the official image and mask filenames")
    train_names, val_names = split_names(assignments, validation_fold)
    root = VIEW_ROOT / f"fold{validation_fold}"

    if not verify_only:
        for kind, source in (("images", TRAIN_IMAGES), ("masks", TRAIN_MASKS)):
            for split, names in (("train", train_names), ("val", val_names)):
                for name in names:
                    ensure_link(root / kind / split / name, source / name)
        (root / "train.txt").write_text("\n".join(train_names) + "\n", encoding="utf-8")
        (root / "val.txt").write_text("\n".join(val_names) + "\n", encoding="utf-8")
        data_config = {
            "path": str(root),
            "train": "images/train",
            "val": "images/val",
            "masks_dir": "masks",
            "names": YOLO_NAMES,
            "label_mapping": {0: "ignore_label", **{index: index - 1 for index in range(1, 9)}},
        }
        (root / "data.yaml").write_text(yaml.safe_dump(data_config, sort_keys=False), encoding="utf-8")
        manifest = {
            "validation_fold": validation_fold,
            "train_images": len(train_names),
            "validation_images": len(val_names),
            "total_images": len(assignments),
            "fold_assignment_sha256": EXPECTED_SPLIT_SHA,
        }
        (root / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    counts = {}
    for kind, source in (("images", TRAIN_IMAGES), ("masks", TRAIN_MASKS)):
        counts[f"{kind}_train"] = verify_links(root / kind / "train", train_names, source)
        counts[f"{kind}_val"] = verify_links(root / kind / "val", val_names, source)
    if len(assignments) != 6996 or len(train_names) != 5597 or len(val_names) != 1399:
        raise RuntimeError(
            f"Unexpected Fold{validation_fold} sizes: total={len(assignments)}, train={len(train_names)}, val={len(val_names)}"
        )
    return {
        "status": "PASS",
        "validation_fold": validation_fold,
        "train": len(train_names),
        "val": len(val_names),
        "fold_assignment_sha256": EXPECTED_SPLIT_SHA,
        **counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen Fold0/Fold1 semantic-segmentation views")
    parser.add_argument("--fold", type=int, action="append", choices=SUPPORTED_VALIDATION_FOLDS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    folds = tuple(args.fold) if args.fold else SUPPORTED_VALIDATION_FOLDS
    payload = [prepare_fold(fold, verify_only=args.verify_only) for fold in folds]
    print(json.dumps({"status": "PASS", "folds": payload}, indent=2))


if __name__ == "__main__":
    main()
