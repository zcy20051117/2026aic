from zipfile import ZipFile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.predict_test2_v7 import package_verified_predictions


def test_package_verified_predictions_creates_flat_mask_zip(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.fromarray(np.array([[1, 8], [5, 4]], dtype=np.uint8)).save(masks / "b.png")
    Image.fromarray(np.array([[2, 3], [6, 7]], dtype=np.uint8)).save(masks / "a.png")
    output = tmp_path / "submission.zip"

    summary = package_verified_predictions(masks, output, ["a.png", "b.png"], expected_size=(2, 2))

    assert summary["files"] == 2
    with ZipFile(output) as archive:
        assert archive.namelist() == ["a.png", "b.png"]
        assert archive.testzip() is None


def test_package_verified_predictions_rejects_invalid_masks_without_zip(tmp_path):
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.fromarray(np.array([[0, 8], [5, 4]], dtype=np.uint8)).save(masks / "a.png")
    output = tmp_path / "submission.zip"

    with pytest.raises(ValueError, match="invalid official IDs"):
        package_verified_predictions(masks, output, ["a.png"], expected_size=(2, 2))
    assert not output.exists()


def test_package_does_not_delete_zip_created_by_another_process(tmp_path, monkeypatch):
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.fromarray(np.array([[1, 8], [5, 4]], dtype=np.uint8)).save(masks / "a.png")
    output = tmp_path / "submission.zip"
    original_open = Path.open

    def racing_open(path, mode="r", *args, **kwargs):
        if path == output and mode == "xb":
            with original_open(output, "wb") as handle:
                handle.write(b"another process")
            raise FileExistsError("created concurrently")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_open)
    with pytest.raises(FileExistsError, match="concurrently"):
        package_verified_predictions(masks, output, ["a.png"], expected_size=(2, 2))
    assert output.read_bytes() == b"another process"
