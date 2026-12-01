import torch


def _criterion():
    from sam3_baseline_v1.loss import MaskedSemanticCriterion

    return MaskedSemanticCriterion(presence_head=True)


def test_ignore_prediction_changes_do_not_change_masked_loss():
    target = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.uint8)
    valid = torch.tensor([[[True, False], [True, False]]])
    presence = torch.zeros(1)
    output_a = torch.zeros(1, 1, 2, 2)
    output_b = output_a.clone()
    output_b[:, :, 0, 1] = 50
    output_b[:, :, 1, 1] = -50
    a = _criterion()(output_a, target, valid, presence)["core_loss"]
    b = _criterion()(output_b, target, valid, presence)["core_loss"]
    assert torch.allclose(a, b)


def test_valid_prediction_change_changes_masked_loss():
    target = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.uint8)
    valid = torch.ones_like(target, dtype=torch.bool)
    presence = torch.zeros(1)
    poor = _criterion()(torch.zeros(1, 1, 2, 2), target, valid, presence)["core_loss"]
    good_logits = torch.tensor([[[[8.0, -8.0], [-8.0, -8.0]]]])
    good = _criterion()(good_logits, target, valid, presence)["core_loss"]
    assert good < poor


def test_absent_query_has_false_presence_and_mask_loss_is_excluded():
    target = torch.zeros(1, 2, 2, dtype=torch.uint8)
    valid = torch.ones_like(target, dtype=torch.bool)
    result = _criterion()(torch.zeros(1, 1, 2, 2), target, valid, torch.zeros(1))
    assert result["presence_target"].tolist() == [False]
    assert result["loss_semantic_seg"].item() == 0.0
    assert result["loss_semantic_dice"].item() == 0.0


def test_all_ignore_skips_every_supervision_term_without_nan():
    target = torch.zeros(1, 2, 2, dtype=torch.uint8)
    valid = torch.zeros_like(target, dtype=torch.bool)
    result = _criterion()(torch.randn(1, 1, 2, 2), target, valid, torch.randn(1))
    assert result["skipped_all_ignore"] == 1
    assert result["core_loss"].item() == 0.0
    assert torch.isfinite(result["core_loss"])
