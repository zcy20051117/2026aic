from pathlib import Path
from zipfile import ZipFile

import pytest

from archive_masks import archive_masks


def test_archive_contains_flat_png_masks_only(tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "0001.png").write_bytes(b"one")
    (masks / "0002.png").write_bytes(b"two")
    (masks / "notes.txt").write_text("skip", encoding="utf-8")
    archive = tmp_path / "masks.zip"
    archive_masks(masks, archive)
    with ZipFile(archive) as handle:
        assert handle.namelist() == ["0001.png", "0002.png"]
        assert handle.read("0001.png") == b"one"


def test_archive_refuses_empty_mask_dir(tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    with pytest.raises(ValueError, match="No PNG masks"):
        archive_masks(masks, tmp_path / "masks.zip")
