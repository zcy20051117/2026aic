from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from aic_sa2va.dataset import AICSa2VAOfficialDataset, AICSemanticRefSegDataset, build_targets


ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = Path("/root/autodl-tmp/aic/train")
TRAIN_LIST = Path("/root/autodl-tmp/aic/splits/v1/train.txt")


def test_targets_make_background_negative_and_ignore_invalid() -> None:
    gt = np.array([[0, 1, 2, 3], [8, 2, 1, 0]], dtype=np.uint8)
    binary, valid = build_targets(gt, class_id=2)
    np.testing.assert_array_equal(binary, [[0, 0, 1, 0], [0, 1, 0, 0]])
    np.testing.assert_array_equal(valid, [[False, True, True, True], [True, True, True, False]])
    assert binary.dtype == np.uint8
    assert valid.dtype == np.bool_


def test_build_targets_rejects_invalid_class_and_mask_ids() -> None:
    with pytest.raises(ValueError, match="class_id"):
        build_targets(np.array([[1, 2]], dtype=np.uint8), class_id=1)
    with pytest.raises(ValueError, match="semantic"):
        build_targets(np.array([[1, 9]], dtype=np.uint8), class_id=2)


def test_dataset_reads_semantic_png_without_writing_sources(tmp_path: Path) -> None:
    data_root = tmp_path / "train"
    (data_root / "images").mkdir(parents=True)
    (data_root / "masks").mkdir()
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    semantic = np.array(
        [[0, 1, 2, 2, 3], [1, 1, 2, 3, 3], [6, 6, 1, 1, 1], [6, 2, 2, 1, 0]],
        dtype=np.uint8,
    )
    Image.fromarray(image).save(data_root / "images" / "0001.png")
    Image.fromarray(semantic).save(data_root / "masks" / "0001.png")
    split = tmp_path / "train.txt"
    split.write_text("0001.png\n", encoding="utf-8")

    dataset = AICSemanticRefSegDataset(data_root, split, ROOT / "prompts" / "prompts_v1.json")
    dataset.set_epoch(2)
    sample = dataset[0]
    assert sample.filename == "0001.png"
    assert sample.image.size == (5, 4)
    assert sample.semantic.shape == sample.binary_target.shape == sample.valid_mask.shape == (4, 5)
    assert sample.target_class_id in (2, 3, 6)
    assert sample.positive is True
    assert "aerial image" in sample.prompt
    assert int(sample.binary_target[sample.semantic == 0].sum()) == 0
    assert not sample.valid_mask[sample.semantic == 0].any()
    assert sorted(path.name for path in (data_root / "masks").iterdir()) == ["0001.png"]


@pytest.mark.skipif(not TRAIN_ROOT.exists(), reason="server-only read-only integration check")
def test_four_real_samples_have_aligned_images_masks_and_prompts() -> None:
    dataset = AICSemanticRefSegDataset(TRAIN_ROOT, TRAIN_LIST, ROOT / "prompts" / "prompts_v1.json")
    for index in range(4):
        sample = dataset[index]
        assert sample.image.size == (1024, 1024)
        assert sample.semantic.shape == (1024, 1024)
        assert sample.binary_target.shape == sample.valid_mask.shape == sample.semantic.shape
        assert 2 <= sample.target_class_id <= 8
        assert sample.class_name.lower() in sample.prompt.lower()
        assert int(sample.semantic.min()) >= 0
        assert int(sample.semantic.max()) <= 8


def test_prompt_file_has_exact_foreground_ids() -> None:
    payload = json.loads((ROOT / "prompts" / "prompts_v1.json").read_text(encoding="utf-8"))
    assert payload["version"] == "v1"
    assert set(payload["classes"]) == {str(i) for i in range(2, 9)}
    assert all("If no " in item["prompt"] for item in payload["classes"].values())


def test_official_record_carries_aligned_valid_mask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_root = tmp_path / "train"
    (data_root / "images").mkdir(parents=True)
    (data_root / "masks").mkdir()
    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(data_root / "images" / "x.png")
    Image.fromarray(np.array([[0, 2, 2], [1, 1, 0]], dtype=np.uint8)).save(
        data_root / "masks" / "x.png"
    )

    dataset = object.__new__(AICSa2VAOfficialDataset)
    dataset.data_root = data_root
    dataset.filenames = ("x.png",)
    dataset.epoch = 0
    dataset.seed = 42
    dataset.prompts = json.loads(
        (ROOT / "prompts" / "prompts_v1.json").read_text(encoding="utf-8")
    )["classes"]
    monkeypatch.setattr(dataset, "_read_image", lambda path: Image.open(path).convert("RGB"))
    monkeypatch.setattr(
        dataset,
        "_process_single_image",
        lambda image, single_image_mode: {"pixel_values": torch.zeros(1, 3), "num_image_tokens": 1},
    )
    monkeypatch.setattr(dataset, "_create_image_token_string", lambda count: "<image-token>")
    monkeypatch.setattr(
        dataset,
        "_process_conversations_for_encoding",
        lambda conversation, image_tokens: conversation,
    )
    monkeypatch.setattr(dataset, "get_inputid_labels", lambda conversation: {"input_ids": [1], "labels": [1]})

    record = dataset.prepare_data(0)
    assert record["masks"].shape == record["valid_masks"].shape == (1, 2, 3)
    assert record["valid_masks"].dtype == torch.bool
    assert record["masks"][0, 0, 0] == 0
    assert record["valid_masks"][0, 0, 0] == 0
    assert record["target_class_id"] == 2
