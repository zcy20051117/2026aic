import torch


def test_official_masked_criterion_accepts_backconverted_target_contract():
    from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion

    criterion = OfficialMaskedSemanticCriterion(
        weight_dict={
            "loss_semantic_seg": 1.0,
            "loss_semantic_dice": 1.0,
            "loss_semantic_presence": 1.0,
        },
        presence_head=True,
    )
    outputs = {
        "semantic_seg": torch.zeros(2, 1, 2, 2, requires_grad=True),
        "presence_logit": torch.zeros(2, 1, requires_grad=True),
    }
    targets = {
        "semantic_masks": torch.tensor([[[1, 0], [0, 0]], [[0, 0], [0, 0]]], dtype=torch.bool),
        "valid_pixel_masks": torch.tensor([[[1, 1], [1, 0]], [[0, 0], [0, 0]]], dtype=torch.bool),
    }

    loss = criterion(outputs, targets)

    assert {"core_loss", "loss_semantic_seg", "loss_semantic_dice", "loss_semantic_presence"} <= set(loss)
    assert torch.isfinite(loss["core_loss"])
    loss["core_loss"].backward()
    assert outputs["semantic_seg"].grad is not None
