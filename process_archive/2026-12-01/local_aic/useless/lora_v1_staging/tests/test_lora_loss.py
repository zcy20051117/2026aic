import torch
from sam3_lora_v1.loss import OfficialMaskedSemanticCriterion


def test_loss_upsamples_logits_when_baseline_downsample_is_disabled():
    criterion = OfficialMaskedSemanticCriterion({"loss_semantic_seg": 1.0}, downsample=False, presence_head=True, presence_loss=False)
    output = {"semantic_seg": torch.zeros(1, 1, 2, 2, requires_grad=True)}
    target = {"semantic_masks": torch.zeros(1, 4, 4, dtype=torch.bool), "valid_pixel_masks": torch.ones(1, 4, 4, dtype=torch.bool)}
    result = criterion(output, target)
    assert torch.isfinite(result["core_loss"])
    result["core_loss"].backward()
