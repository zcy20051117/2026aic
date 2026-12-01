from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def archive_masks(mask_dir: Path, archive_path: Path) -> int:
    masks = sorted(path for path in Path(mask_dir).iterdir() if path.is_file() and path.suffix.lower() == ".png")
    if not masks:
        raise ValueError(f"No PNG masks found in {mask_dir}")
    archive = Path(archive_path)
    if archive.exists():
        raise FileExistsError(f"Refusing to overwrite archive: {archive}")
    with ZipFile(archive, mode="x", compression=ZIP_DEFLATED) as handle:
        for path in masks:
            handle.write(path, arcname=path.name)
    return len(masks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive predicted PNG masks with flat filenames")
    parser.add_argument("mask_dir", type=Path)
    parser.add_argument("archive_path", type=Path)
    args = parser.parse_args()
    count = archive_masks(args.mask_dir, args.archive_path)
    print(f"Archived {count} masks: {args.archive_path}")


if __name__ == "__main__":
    main()
