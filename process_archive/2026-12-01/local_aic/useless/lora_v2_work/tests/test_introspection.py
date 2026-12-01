import csv
from pathlib import Path

import torch
from torch import nn

from sam3_lora_v2.model_introspection import (
    CSV_FIELDS,
    classify_module,
    count_vision_backbone_modules,
    scan_non_backbone,
    summarize_module_map,
    training_path_exclusion_reason,
    write_module_map_csv,
)


class VisionNeck(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(8, 8), nn.Conv2d(8, 8, 1))
        self.projection_stack = nn.Sequential(nn.Conv2d(8, 4, 1))


class VLBackbone(nn.Module):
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
        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1),
            nn.Conv2d(8, 8, 3, padding=1, groups=8),
        )
        self.mask_predictor = nn.Sequential(nn.Linear(8, 8))
        self.semantic_seg_head = nn.Conv2d(8, 1, 1)


class SyntheticSAM3(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = VLBackbone()
        self.transformer = Transformer()
        self.segmentation_head = SegmentationHead()
        self.dot_prod_scoring = nn.Sequential(nn.Linear(8, 8))
        self.geometry_encoder = nn.Sequential(nn.Linear(8, 8))


def _by_name(rows):
    return {row["full_module_name"]: row for row in rows}


def test_classify_module_uses_owner_ancestry_not_leaf_suffixes():
    layer = nn.Linear(8, 8)
    assert classify_module("backbone.vision_backbone.projection_stack.arbitrary", layer) == "Vision Neck"
    assert classify_module("backbone.language_backbone.encoder.anything", layer) == "Text Encoder"
    assert classify_module("transformer.encoder.layers.anything", layer) == "Fusion Encoder"
    assert classify_module("transformer.decoder.layers.anything", layer) == "Transformer Decoder"
    assert classify_module("segmentation_head.pixel_decoder.stages.anything", layer) == "Pixel Decoder"
    assert classify_module("segmentation_head.mask_predictor.anything", layer) == "Semantic Head"
    assert classify_module("transformer.decoder.presence_token_head.anything", layer) == "Presence Head"
    assert classify_module("geometry_encoder.anything", layer) == "Other"


def test_scan_covers_seven_groups_other_and_excludes_vision_trunk():
    model = SyntheticSAM3()
    rows = scan_non_backbone(model)
    by_name = _by_name(rows)

    assert {row["major_module"] for row in rows} == {
        "Vision Neck",
        "Text Encoder",
        "Fusion Encoder",
        "Transformer Decoder",
        "Pixel Decoder",
        "Semantic Head",
        "Presence Head",
        "Other",
    }
    assert "backbone.vision_backbone.trunk.0" not in by_name
    assert "backbone.vision_backbone.trunk.1" not in by_name
    assert count_vision_backbone_modules(model) == 2


def test_scan_records_shapes_eligibility_selection_and_parameter_counts():
    rows = _by_name(scan_non_backbone(SyntheticSAM3()))

    linear = rows["backbone.language_backbone.0"]
    assert linear["module_type"] == "Linear"
    assert linear["input_features_or_channels"] == 8
    assert linear["output_features_or_channels"] == 8
    assert linear["base_param_count"] == 72
    assert linear["lora_eligible"] is True
    assert linear["selected_for_lora"] is True
    assert linear["reason_if_not_selected"] == ""

    standard_conv = rows["segmentation_head.pixel_decoder.0"]
    assert standard_conv["module_type"] == "Conv2d"
    assert standard_conv["kernel_size"] == (3, 3)
    assert standard_conv["stride"] == (1, 1)
    assert standard_conv["padding"] == (1, 1)
    assert standard_conv["dilation"] == (1, 1)
    assert standard_conv["groups"] == 1
    assert standard_conv["lora_eligible"] is True
    assert standard_conv["selected_for_lora"] is True

    grouped_conv = rows["segmentation_head.pixel_decoder.1"]
    assert grouped_conv["groups"] == 8
    assert grouped_conv["lora_eligible"] is False
    assert grouped_conv["selected_for_lora"] is False
    assert "groups=8" in grouped_conv["reason_if_not_selected"]

    other = rows["geometry_encoder.0"]
    assert other["lora_eligible"] is True
    assert other["selected_for_lora"] is False
    assert other["reason_if_not_selected"] == "outside required LoRA groups"


def test_csv_serialization_has_exact_schema_and_live_paths(tmp_path: Path):
    destination = tmp_path / "map.csv"
    rows = scan_non_backbone(SyntheticSAM3())
    write_module_map_csv(rows, destination)

    with destination.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        serialized = list(reader)
    assert tuple(reader.fieldnames or ()) == CSV_FIELDS
    assert len(serialized) == len(rows)
    assert serialized[0]["full_module_name"]


def test_group_summary_reports_required_group_gate_and_backbone_zero_targets():
    summary = summarize_module_map(
        scan_non_backbone(SyntheticSAM3()),
        vision_backbone_excluded_count=2,
    )

    assert summary["missing_required_groups"] == []
    assert summary["vision_backbone"] == {
        "excluded_candidates": 2,
        "lora_targets": 0,
    }
    for group in (
        "Vision Neck",
        "Text Encoder",
        "Fusion Encoder",
        "Transformer Decoder",
        "Pixel Decoder",
        "Semantic Head",
        "Presence Head",
    ):
        assert summary["groups"][group]["eligible_candidates"] >= 1
        assert summary["groups"][group]["selected_for_lora"] >= 1


def test_training_path_exclusions_match_real_disconnected_sam3_branches():
    excluded = {
        "backbone.vision_backbone.convs.3.conv_1x1": "unused vision-neck feature level",
        "transformer.decoder.bbox_embed.layers.0": "box-only decoder output",
        "segmentation_head.pixel_decoder.conv_layers.2": "unused pixel-decoder stage",
        "segmentation_head.mask_predictor.mask_embed.layers.0": "instance-mask branch",
        "segmentation_head.instance_seg_head": "instance-mask branch",
        "dot_prod_scoring.prompt_proj": "detector scoring branch",
    }
    for path, reason in excluded.items():
        assert training_path_exclusion_reason(path) == reason

    for connected in (
        "backbone.vision_backbone.convs.2.conv_3x3",
        "transformer.decoder.layers.0.self_attn",
        "transformer.decoder.presence_token_head.layers.2",
        "segmentation_head.pixel_decoder.conv_layers.1",
        "segmentation_head.semantic_seg_head",
    ):
        assert training_path_exclusion_reason(connected) == ""
