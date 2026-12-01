from __future__ import annotations

import sys
from pathlib import Path

import torch

from aic_sa2va.losses import masked_bce_with_logits, masked_dice_loss


def test_ignore_target_changes_do_not_change_losses_or_gradients() -> None:
    logits_a = torch.tensor([[[0.2, -0.4], [1.1, -2.0]]], requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    valid = torch.tensor([[[True, True], [False, False]]])
    target_a = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    target_b = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]])
    loss_a = masked_bce_with_logits(logits_a, target_a, valid) + masked_dice_loss(logits_a, target_a, valid)
    loss_b = masked_bce_with_logits(logits_b, target_b, valid) + masked_dice_loss(logits_b, target_b, valid)
    loss_a.backward()
    loss_b.backward()
    torch.testing.assert_close(loss_a, loss_b)
    torch.testing.assert_close(logits_a.grad, logits_b.grad)
    assert torch.count_nonzero(logits_a.grad[~valid]) == 0


def test_all_valid_dice_matches_official_naive_formula() -> None:
    logits = torch.tensor([[[0.2, -0.4], [1.1, -2.0]]])
    target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    probability = logits.sigmoid().flatten(1)
    flattened_target = target.flatten(1)
    expected = 1 - (
        2 * (probability * flattened_target).sum(1) + 1.0
    ) / (probability.sum(1) + flattened_target.sum(1) + 1.0)
    torch.testing.assert_close(masked_dice_loss(logits, target, valid), expected.mean())


def test_empty_valid_mask_has_zero_loss_and_gradient() -> None:
    logits = torch.randn(1, 2, 2, requires_grad=True)
    target = torch.ones_like(logits)
    valid = torch.zeros_like(logits, dtype=torch.bool)
    loss = masked_bce_with_logits(logits, target, valid) + masked_dice_loss(logits, target, valid)
    loss.backward()
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert torch.count_nonzero(logits.grad) == 0


def test_masked_losses_reject_shape_mismatch() -> None:
    logits = torch.zeros(1, 2, 2)
    target = torch.zeros(1, 2, 2)
    valid = torch.ones(1, 2, 1, dtype=torch.bool)
    for loss_function in (masked_bce_with_logits, masked_dice_loss):
        try:
            loss_function(logits, target, valid)
        except ValueError as error:
            assert "shape" in str(error)
        else:
            raise AssertionError("shape mismatch was accepted")


def test_official_point_sampler_returns_aligned_valid_weights() -> None:
    source_root = Path(__file__).resolve().parents[1] / "Sa2VA"
    sys.path.insert(0, str(source_root))
    from projects.sa2va.models.sa2va import Sa2VAModel

    model = object.__new__(Sa2VAModel)
    model.num_points = 8
    model.oversample_ratio = 3.0
    model.importance_sample_ratio = 0.75
    prediction = torch.randn(1, 4, 4)
    target = torch.zeros(1, 4, 4)
    valid = torch.tensor(
        [[[True, True, False, False], [True, True, False, False], [True, True, False, False], [True, True, False, False]]]
    )
    sampled_prediction, sampled_target, sampled_valid = model.sample_points(prediction, target, valid)
    assert sampled_prediction.shape == sampled_target.shape == sampled_valid.shape == (1, 8)
    assert sampled_valid.dtype == torch.bool
