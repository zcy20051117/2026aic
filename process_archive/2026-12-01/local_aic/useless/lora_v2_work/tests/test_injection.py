import pytest
import torch
from torch import nn

from sam3_lora_v2.adapters import ConvLoRA, LinearLoRA
from sam3_lora_v2.injection import (
    freeze_base_parameters,
    inject_seven_module_lora,
    relock_vision_backbone_eval,
)
from sam3_lora_v2.model_introspection import scan_non_backbone


class VisionNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(8, 8), nn.Conv2d(8, 8, 1))
        self.projection_stack = nn.Sequential(nn.Conv2d(8, 4, 1))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_backbone = VisionNeck()
        self.language_backbone = nn.Sequential(nn.Linear(8, 8))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(nn.Linear(8, 8))
        self.presence_token_head = nn.Sequential(nn.Linear(8, 1))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 8))
        self.decoder = Decoder()


class SegmentationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel_decoder = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1))
        self.mask_predictor = nn.Sequential(nn.Linear(8, 8))
        self.semantic_seg_head = nn.Conv2d(8, 1, 1)


class SyntheticSAM3(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.transformer = Transformer()
        self.segmentation_head = SegmentationHead()
        self.dot_prod_scoring = nn.Sequential(nn.Linear(8, 8))
        self.geometry_encoder = nn.Sequential(nn.Linear(8, 8))
        self.layer_norm = nn.LayerNorm(8)
        self.embedding = nn.Embedding(4, 8)


def injected_model():
    model = SyntheticSAM3()
    original_parameters = tuple(model.parameters())
    metadata = inject_seven_module_lora(model, scan_non_backbone(model))
    freeze_base_parameters(model)
    return model, original_parameters, metadata


def adapter_parameters(model):
    parameters = []
    for module in model.modules():
        if isinstance(module, LinearLoRA):
            parameters.extend((module.lora_a, module.lora_b))
        elif isinstance(module, ConvLoRA):
            parameters.extend((module.lora_a.weight, module.lora_b.weight))
    return parameters


def test_injection_wraps_authoritative_rows_and_reports_target_metadata():
    model, _original, metadata = injected_model()

    assert isinstance(model.backbone.vision_backbone.projection_stack[0], ConvLoRA)
    assert isinstance(model.backbone.language_backbone[0], LinearLoRA)
    assert {row["major_module"] for row in metadata} == {
        "Vision Neck", "Text Encoder", "Fusion Encoder", "Transformer Decoder",
        "Pixel Decoder", "Semantic Head", "Presence Head",
    }
    for row in metadata:
        assert set(row) == {
            "major_module", "full_module_name", "module_type", "effective_rank",
            "alpha", "base_parameter_count", "adapter_parameter_count",
        }
        assert row["effective_rank"] > 0
        assert row["alpha"] == 2 * row["effective_rank"]
        assert row["base_parameter_count"] > 0
        assert row["adapter_parameter_count"] > 0


def test_freeze_keeps_every_original_parameter_frozen_and_only_adapters_trainable():
    model, original_parameters, _metadata = injected_model()
    adapters = adapter_parameters(model)

    assert original_parameters
    assert all(not parameter.requires_grad for parameter in original_parameters)
    assert adapters and all(parameter.requires_grad for parameter in adapters)
    assert {id(parameter) for parameter in model.parameters() if parameter.requires_grad} == {
        id(parameter) for parameter in adapters
    }
    for module in model.modules():
        if isinstance(module, (LinearLoRA, ConvLoRA)):
            assert all(not parameter.requires_grad for parameter in module.base.parameters())


def test_missing_required_group_raises_before_mutating_the_model():
    model = SyntheticSAM3()
    rows = [row for row in scan_non_backbone(model) if row["major_module"] != "Presence Head"]

    with pytest.raises(RuntimeError, match="Presence Head"):
        inject_seven_module_lora(model, rows)

    assert not any(isinstance(module, (LinearLoRA, ConvLoRA)) for module in model.modules())


def test_selected_vision_backbone_row_is_rejected_before_mutation():
    model = SyntheticSAM3()
    rows = scan_non_backbone(model)
    rows.append({
        "major_module": "Vision Neck",
        "full_module_name": "backbone.vision_backbone.trunk.0",
        "module_type": "Linear",
        "lora_eligible": True,
        "selected_for_lora": True,
        "base_param_count": 72,
    })

    with pytest.raises(RuntimeError, match="vision backbone"):
        inject_seven_module_lora(model, rows)

    assert not any(isinstance(module, (LinearLoRA, ConvLoRA)) for module in model.modules())


def test_relock_vision_backbone_restores_eval_after_model_train():
    model, _original, _metadata = injected_model()
    model.train()
    assert model.backbone.vision_backbone.trunk.training

    relock_vision_backbone_eval(model)

    assert not model.backbone.vision_backbone.trunk.training
    assert model.backbone.vision_backbone.projection_stack.training
