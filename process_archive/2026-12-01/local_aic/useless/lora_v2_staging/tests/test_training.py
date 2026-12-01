import pytest
import torch

from sam3_lora_v2.constants import REQUIRED_GROUPS
from sam3_lora_v2.injection import freeze_base_parameters, inject_seven_module_lora
from sam3_lora_v2.model_introspection import scan_non_backbone
from sam3_lora_v2.training import build_adapter_optimizer, parameter_census
from scripts.injection_preflight_v2 import evaluate_completion_gates
from test_injection import SyntheticSAM3, adapter_parameters


def prepared_model():
    model = SyntheticSAM3()
    original_ids = {id(parameter) for parameter in model.parameters()}
    inject_seven_module_lora(model, scan_non_backbone(model))
    freeze_base_parameters(model)
    return model, original_ids


def test_optimizer_parameter_ids_are_exactly_adapter_ids_and_exclude_base():
    model, original_ids = prepared_model()
    optimizer = build_adapter_optimizer(model)
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    adapter_ids = {id(parameter) for parameter in adapter_parameters(model)}

    assert optimizer_ids == adapter_ids
    assert optimizer_ids.isdisjoint(original_ids)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.0e-4)
    assert optimizer.param_groups[0]["weight_decay"] == 0.0


def test_optimizer_rejects_empty_or_mismatched_trainable_sets():
    with pytest.raises(RuntimeError, match="empty"):
        build_adapter_optimizer(SyntheticSAM3())

    model, _original_ids = prepared_model()
    model.layer_norm.weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="mismatch"):
        build_adapter_optimizer(model)


def test_parameter_census_reconciles_totals_trainables_and_all_groups():
    model, _original_ids = prepared_model()
    census = parameter_census(model)

    assert census["total_model_params"] == sum(parameter.numel() for parameter in model.parameters())
    assert census["total_model_params"] == (
        census["vision_backbone_params"]
        + census["non_backbone_base_params"]
        + census["linear_lora_params"]
        + census["conv_lora_params"]
    )
    assert census["frozen_params"] + census["total_trainable_params"] == census["total_model_params"]
    assert census["total_trainable_params"] == census["linear_lora_params"] + census["conv_lora_params"]
    assert census["trainable_ratio"] == pytest.approx(
        census["total_trainable_params"] / census["total_model_params"]
    )
    assert set(census["group_breakdown"]) == {*REQUIRED_GROUPS, "Other"}
    assert census["group_breakdown"]["Other"]["adapter_params"] == 0
    assert sum(
        group["adapter_params"] for group in census["group_breakdown"].values()
    ) == census["total_trainable_params"]
    assert all(census["group_breakdown"][group]["adapter_targets"] > 0 for group in REQUIRED_GROUPS)


def test_preflight_completion_requires_every_protocol_gate():
    model, _original_ids = prepared_model()
    census = parameter_census(model)
    passing = evaluate_completion_gates(
        census,
        vision_target_count=0,
        optimizer_identity_passed=True,
    )
    assert passing["complete"] is True
    assert passing["base_trainable_params"] == 0
    assert passing["missing_required_groups"] == []

    for override in (
        {"vision_target_count": 1},
        {"optimizer_identity_passed": False},
    ):
        arguments = {"vision_target_count": 0, "optimizer_identity_passed": True, **override}
        assert evaluate_completion_gates(census, **arguments)["complete"] is False

    broken_census = dict(census)
    broken_census["group_breakdown"] = {
        group: dict(values) for group, values in census["group_breakdown"].items()
    }
    broken_census["group_breakdown"]["Presence Head"]["adapter_targets"] = 0
    assert evaluate_completion_gates(
        broken_census, vision_target_count=0, optimizer_identity_passed=True
    )["complete"] is False

    broken_census = dict(census, total_trainable_params=census["total_trainable_params"] + 1)
    assert evaluate_completion_gates(
        broken_census, vision_target_count=0, optimizer_identity_passed=True
    )["complete"] is False
