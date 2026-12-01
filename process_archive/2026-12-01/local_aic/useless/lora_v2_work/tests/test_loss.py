import pytest
import torch

from sam3_lora_v2.loss import (
    OfficialMaskedSemanticCriterion,
    presence_targets,
    select_decoder_presence_logits,
)


def test_presence_target_uses_only_valid_positive_pixels():
    target = torch.tensor(
        [
            [[True, False], [False, True]],
            [[False, False], [False, False]],
            [[True, True], [True, True]],
        ]
    )
    valid = torch.tensor(
        [
            [[True, True], [True, False]],
            [[True, True], [True, True]],
            [[False, False], [False, False]],
        ]
    )

    present, supervised = presence_targets(target, valid)

    assert present.tolist() == [True, False, False]
    assert supervised.tolist() == [True, True, False]


def test_decoder_presence_logits_require_exact_query_count():
    logits = torch.arange(8.0).reshape(8, 1)
    assert torch.equal(select_decoder_presence_logits({"presence_logit_dec": logits}, 8), logits.flatten())
    with pytest.raises(RuntimeError, match="expected 8"):
        select_decoder_presence_logits({"presence_logit_dec": torch.zeros(7)}, 8)
    with pytest.raises(RuntimeError, match="missing"):
        select_decoder_presence_logits({}, 8)


def test_presence_loss_backpropagates_and_ignores_unsupervised_query():
    scores = torch.zeros(3, 1, 2, 2, requires_grad=True)
    presence = torch.zeros(3, requires_grad=True)
    target = torch.tensor(
        [
            [[True, False], [False, False]],
            [[False, False], [False, False]],
            [[True, True], [True, True]],
        ]
    )
    valid = torch.tensor(
        [
            [[True, True], [True, True]],
            [[True, True], [True, True]],
            [[False, False], [False, False]],
        ]
    )
    criterion = OfficialMaskedSemanticCriterion(
        {"loss_semantic_seg": 20.0, "loss_semantic_dice": 30.0, "loss_semantic_presence": 1.0}
    )

    losses = criterion(
        {"semantic_seg": scores, "presence_logit_dec": presence},
        {"semantic_masks": target, "valid_pixel_masks": valid},
    )
    losses["core_loss"].backward()

    assert losses["loss_semantic_presence"].item() > 0
    assert presence.grad is not None
    assert torch.count_nonzero(presence.grad[:2]) == 2
    assert presence.grad[2].item() == 0
