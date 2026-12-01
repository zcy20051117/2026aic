import numpy as np
import pytest
import torch
from PIL import Image
from zipfile import ZipFile
from aic_dino_m2f.data.dataset import AICSegmentationDataset

from aic_dino_m2f.pseudo_v6 import (
    PrecisionHistogram,
    agreement_mask,
    combine_source_losses,
    disjoint_labeled_names,
    epoch_source_indices,
    grouped_criterion_losses,
    labels_and_confidence,
    smoke_source_indices,
    validate_external_zip,
)


def test_confidence_uses_normalized_semantic_scores_and_official_ids():
    scores = torch.zeros((1, 8, 1, 2))
    scores[0, 0, 0, 0] = 2.0
    scores[0, 1, 0, 0] = 1.0
    labels, confidence = labels_and_confidence(scores)
    assert labels.tolist() == [[[1, 1]]]
    assert confidence.tolist() == [[[170, 0]]]


def test_agreement_rejects_disagreement_and_low_confidence():
    teacher = np.array([[5, 5, 8, 1]], dtype=np.uint8)
    external = np.array([[5, 4, 8, 1]], dtype=np.uint8)
    confidence = np.array([[230, 250, 210, 100]], dtype=np.uint8)
    thresholds = np.array([150, 255, 255, 255, 220, 255, 255, 200], dtype=np.uint16)
    assert agreement_mask(teacher, confidence, external, thresholds).tolist() == [[5, 0, 8, 0]]


def test_validation_precision_selects_class_threshold_and_can_exclude_class():
    hist = PrecisionHistogram()
    predicted = np.array([[5, 5, 5, 5, 8]], dtype=np.uint8)
    truth = np.array([[5, 5, 5, 1, 1]], dtype=np.uint8)
    confidence = np.array([[240, 230, 220, 150, 250]], dtype=np.uint8)
    hist.update(predicted, confidence, truth)
    thresholds = hist.thresholds(target_precision=0.95, min_pixels=2)
    assert thresholds[4] == 220
    assert thresholds[7] == 256


def test_aic_and_trainadd_names_cannot_share_original_or_validation_image():
    aic, hard = disjoint_labeled_names(
        ["a.png", "b.png", "c.png"], ["b.png", "c.png", "z.png"], ["v.png"],
    )
    assert aic == ["a.png"]
    assert hard == ["b.png", "c.png"]
    with pytest.raises(ValueError, match="validation"):
        disjoint_labeled_names(["a.png"], ["v.png"], ["v.png"])


def test_epoch_sampler_has_seven_two_one_counts_and_no_replacement():
    indices = epoch_source_indices(7, 10, 10, seed=42, epoch=1)
    assert len(indices) == 10
    assert len(set(indices)) == 10
    assert sum(i < 7 for i in indices) == 7
    assert sum(7 <= i < 17 for i in indices) == 2
    assert sum(i >= 17 for i in indices) == 1
    assert indices == epoch_source_indices(7, 10, 10, seed=42, epoch=1)


def test_weighted_loss_scales_pseudo_relative_to_real_labels():
    pseudo = torch.tensor(2.0, requires_grad=True)
    aic = torch.tensor(3.0, requires_grad=True)
    hard = torch.tensor(5.0, requires_grad=True)
    result = combine_source_losses({"pseudo": (pseudo, 7), "aic": (aic, 2), "hard": (hard, 1)}, pseudo_weight=0.7)
    expected = (2.0 * 7 * 0.7 + 3.0 * 2 + 5.0) / (7 * 0.7 + 2 + 1)
    assert result.item() == pytest.approx(expected)
    result.backward()
    assert pseudo.grad.item() == pytest.approx(4.9 / 7.9)


def test_external_zip_must_match_test2_and_contain_valid_grayscale_masks(tmp_path):
    archive_path = tmp_path / "submitted.zip"
    image_path = tmp_path / "prediction.png"
    Image.fromarray(np.array([[1, 8], [5, 4]], dtype=np.uint8)).save(image_path)
    with ZipFile(archive_path, "w") as archive:
        archive.write(image_path, "test2_1.png")
    validate_external_zip(archive_path, ["test2_1.png"], expected_size=(2, 2))
    with pytest.raises(ValueError, match="filenames"):
        validate_external_zip(archive_path, ["test2_2.png"], expected_size=(2, 2))


def test_grouped_criterion_applies_source_weight_and_slices_aux_outputs():
    logits = torch.tensor([[2.0], [4.0], [6.0]], requires_grad=True)
    outputs = {"pred_logits": logits, "aux_outputs": [{"pred_logits": logits * 2}]}

    def criterion(group, targets):
        assert len(targets) == group["pred_logits"].shape[0]
        assert group["aux_outputs"][0]["pred_logits"].shape[0] == len(targets)
        value = group["pred_logits"].mean()
        return {"loss_total": value, "loss_ce": value}

    losses, per_source = grouped_criterion_losses(
        outputs, [{}, {}, {}], ["pseudo", "aic", "hard"], criterion, pseudo_weight=0.7
    )
    assert losses["loss_total"].item() == pytest.approx((2 * .7 + 4 + 6) / 2.7)
    assert per_source == {"pseudo": 2.0, "aic": 4.0, "hard": 6.0}
    losses["loss_total"].backward()
    assert logits.grad[:, 0].tolist() == pytest.approx([.7 / 2.7, 1 / 2.7, 1 / 2.7])


def test_pseudo_zero_pixels_are_ignored_by_existing_mask2former_dataset(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(images / "t.png")
    Image.fromarray(np.array([[5, 0], [0, 8]], dtype=np.uint8)).save(masks / "t.png")
    manifest = tmp_path / "names.txt"
    manifest.write_text("t.png\n", encoding="utf-8")
    sample = AICSegmentationDataset(manifest, images, masks, expected_size=(2, 2))[0]
    assert sample["semantic"].tolist() == [[4, 255], [255, 7]]
    assert sample["target"]["valid_mask"].tolist() == [[True, False], [False, True]]


def test_smoke_batch_contains_each_training_source_once():
    assert smoke_source_indices(1280, 4440, 1024) == [0, 1280, 5720]
