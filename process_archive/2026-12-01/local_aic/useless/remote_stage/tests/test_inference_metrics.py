from __future__ import annotations

import numpy as np
import pytest
import torch

from aic_sa2va.competition_metric import CompetitionMetric, PromptDiagnostics
from aic_sa2va.inference import (
    deterministic_generation_kwargs,
    fuse_probabilities,
    to_probability,
)


def test_logits_are_sigmoided_exactly_once() -> None:
    logits = torch.tensor([-2.0, 0.0, 2.0])
    expected = torch.sigmoid(logits)
    assert torch.allclose(to_probability(logits, output_kind="logits"), expected)


def test_probabilities_are_not_sigmoided_again() -> None:
    probabilities = torch.tensor([0.1, 0.5, 0.9])
    actual = to_probability(probabilities, output_kind="probabilities")
    assert torch.equal(actual, probabilities)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        to_probability(torch.tensor([1.1]), output_kind="probabilities")


def test_generation_configuration_is_deterministic() -> None:
    kwargs = deterministic_generation_kwargs(max_new_tokens=16)
    assert kwargs == {
        "do_sample": False,
        "num_beams": 1,
        "num_return_sequences": 1,
        "max_new_tokens": 16,
    }
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs


def test_fusion_uses_probability_threshold_and_never_predicts_ignore() -> None:
    scores = torch.zeros((7, 2, 3), dtype=torch.float32)
    scores[0, 0, 1] = 0.49
    scores[1, 0, 2] = 0.50
    scores[6, 1, 0] = 0.80
    scores[2, 1, 1] = 0.70
    scores[4, 1, 1] = 0.70  # deterministic argmax tie -> lower class ID

    prediction = fuse_probabilities(scores, threshold=0.5)

    assert prediction.dtype == torch.uint8
    assert prediction.tolist() == [[1, 1, 3], [8, 4, 1]]
    assert int(prediction.min()) >= 1
    assert int(prediction.max()) <= 8


def test_competition_metric_excludes_gt_ignore_and_accounts_valid_pixels() -> None:
    ground_truth = np.array([[0, 1, 2], [2, 8, 8]], dtype=np.uint8)
    prediction = np.array([[8, 1, 2], [1, 8, 7]], dtype=np.uint8)
    metric = CompetitionMetric()
    metric.update(prediction, ground_truth)
    result = metric.compute()

    assert result["valid_pixels"] == 5
    assert result["confusion_matrix"][0][0] == 1  # Background correct
    assert result["confusion_matrix"][1][0] == 1  # Building -> Background
    assert result["confusion_matrix"][7][6] == 1  # Vehicle -> Agricultural
    assert result["per_class_iou"]["Background"] == pytest.approx(0.5)
    assert result["per_class_iou"]["Building"] == pytest.approx(0.5)
    assert result["per_class_iou"]["Vehicle"] == pytest.approx(0.5)
    assert result["miou"] == pytest.approx((0.5 + 0.5 + 0.5) / 8)


def test_metric_rejects_invalid_prediction_ids() -> None:
    metric = CompetitionMetric()
    with pytest.raises(ValueError, match="prediction IDs"):
        metric.update(np.array([[0]], dtype=np.uint8), np.array([[1]], dtype=np.uint8))


def test_prompt_diagnostics_reports_binary_iou_and_absent_hallucination() -> None:
    diagnostics = PromptDiagnostics()
    valid = np.ones((2, 2), dtype=bool)
    diagnostics.update(
        class_id=2,
        predicted_mask=np.array([[1, 0], [0, 0]], dtype=bool),
        target_mask=np.array([[1, 0], [0, 0]], dtype=bool),
        valid_mask=valid,
    )
    diagnostics.update(
        class_id=2,
        predicted_mask=np.array([[0, 1], [0, 0]], dtype=bool),
        target_mask=np.zeros((2, 2), dtype=bool),
        valid_mask=valid,
    )
    result = diagnostics.compute()["Building"]

    assert result["binary_iou"] == pytest.approx(0.5)
    assert result["absent_queries"] == 1
    assert result["hallucinated_absent_queries"] == 1
    assert result["absent_query_hallucination_rate"] == pytest.approx(1.0)
    assert result["absent_pixel_hallucination_rate"] == pytest.approx(0.25)
