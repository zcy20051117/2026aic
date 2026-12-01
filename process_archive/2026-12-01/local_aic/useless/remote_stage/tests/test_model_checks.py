from __future__ import annotations

import torch
from torch import nn

from aic_sa2va.model_checks import (
    assert_bf16_frozen_base,
    assert_expected_gradients,
    classify_parameters,
)


class RepresentativeSa2VA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mllm = nn.Module()
        self.mllm.model = nn.Module()
        self.mllm.model.language_model = nn.Module()
        self.mllm.model.language_model.base = nn.Linear(2, 2)
        self.mllm.model.language_model.lora_A = nn.Linear(2, 1, bias=False)
        self.mllm.model.visual = nn.Linear(2, 2)
        self.text_hidden_fcs = nn.Linear(2, 2)
        self.grounding_encoder = nn.Module()
        self.grounding_encoder.sam2_model = nn.Module()
        self.grounding_encoder.sam2_model.image_encoder = nn.Linear(2, 2)
        self.grounding_encoder.sam2_model.sam_mask_decoder = nn.Linear(2, 2)

        self.mllm.model.language_model.base.requires_grad_(False)
        self.mllm.model.visual.requires_grad_(False)
        self.grounding_encoder.sam2_model.image_encoder.requires_grad_(False)


def test_parameter_classifier_covers_required_groups() -> None:
    groups = classify_parameters(RepresentativeSa2VA())
    assert groups["lora"]
    assert groups["bridge"]
    assert groups["sam_mask_decoder"]
    assert groups["qwen_base"]
    assert groups["qwen_visual"]
    assert groups["sam_encoder"]


def test_gradient_gate_accepts_only_expected_trainable_groups() -> None:
    model = RepresentativeSa2VA()
    trainable_loss = sum(
        parameter.square().sum() for parameter in model.parameters() if parameter.requires_grad
    )
    report = assert_expected_gradients(model, trainable_loss)
    assert report["lora"]["nonzero_gradient_parameters"] > 0
    assert report["bridge"]["nonzero_gradient_parameters"] > 0
    assert report["sam_mask_decoder"]["nonzero_gradient_parameters"] > 0
    assert report["qwen_base"]["gradient_parameters"] == 0
    assert report["qwen_visual"]["gradient_parameters"] == 0
    assert report["sam_encoder"]["gradient_parameters"] == 0


def test_bf16_gate_rejects_fp32_frozen_qwen_and_accepts_bf16() -> None:
    model = RepresentativeSa2VA()
    try:
        assert_bf16_frozen_base(model)
    except AssertionError as error:
        assert "qwen_base" in str(error)
    else:
        raise AssertionError("FP32 frozen Qwen base was accepted")

    model.mllm.model.language_model.base.to(torch.bfloat16)
    model.mllm.model.visual.to(torch.bfloat16)
    report = assert_bf16_frozen_base(model)
    assert report["qwen_base"] > 0
    assert report["qwen_visual"] > 0
