import copy

import torch
from torch import nn

from sam3_lora_v2.adapters import inject_attention_qkv_lora, iter_attention_adapter_parameters
from sam3_lora_v2.injection import freeze_base_parameters
from sam3_lora_v2.model_introspection import scan_non_backbone
from sam3_lora_v2.training import parameter_census


class AttentionContainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.encoder = nn.Module()
        self.transformer.encoder.self_attn = nn.MultiheadAttention(8, 2, dropout=0.0)


def test_packed_qkv_lora_starts_equivalent_and_receives_all_gradients():
    torch.manual_seed(7)
    attention = nn.MultiheadAttention(8, 2, dropout=0.0)
    reference = copy.deepcopy(attention)
    inject_attention_qkv_lora(attention, "Fusion Encoder", "transformer.encoder.self_attn")
    query = torch.randn(4, 2, 8)

    expected = reference(query, query, query, need_weights=False)[0]
    actual = attention(query, query, query, need_weights=False)[0]

    assert torch.equal(actual, expected)
    actual.square().mean().backward()
    parameters = tuple(iter_attention_adapter_parameters(attention))
    assert len(parameters) == 6
    assert all(parameter.grad is not None for parameter in parameters)


def test_separate_qkv_lora_starts_equivalent_and_receives_all_gradients():
    torch.manual_seed(11)
    attention = nn.MultiheadAttention(8, 2, kdim=6, vdim=4, dropout=0.0)
    reference = copy.deepcopy(attention)
    inject_attention_qkv_lora(attention, "Fusion Encoder", "transformer.encoder.cross_attn")
    query = torch.randn(4, 2, 8)
    key = torch.randn(5, 2, 6)
    value = torch.randn(5, 2, 4)

    expected = reference(query, key, value, need_weights=False)[0]
    actual = attention(query, key, value, need_weights=False)[0]

    assert torch.equal(actual, expected)
    actual.square().mean().backward()
    parameters = tuple(iter_attention_adapter_parameters(attention))
    assert len(parameters) == 6
    assert all(parameter.grad is not None for parameter in parameters)


def test_scan_emits_qkv_attention_row_and_linear_output_projection_row():
    model = AttentionContainer()
    rows = scan_non_backbone(model)
    by_name = {row["full_module_name"]: row for row in rows}

    qkv = by_name["transformer.encoder.self_attn"]
    assert qkv["module_type"] == "MultiheadAttention"
    assert qkv["adapter_kind"] == "attention_qkv"
    assert qkv["major_module"] == "Fusion Encoder"
    assert qkv["selected_for_lora"] is True

    output = by_name["transformer.encoder.self_attn.out_proj"]
    assert output["module_type"] == "Linear"
    assert output["adapter_kind"] == "linear"
    assert output["selected_for_lora"] is True


def test_attention_qkv_is_counted_as_linear_lora_and_only_adapters_train():
    model = AttentionContainer()
    attention = model.transformer.encoder.self_attn
    inject_attention_qkv_lora(attention, "Fusion Encoder", "transformer.encoder.self_attn")
    freeze_base_parameters(model)

    adapter_parameters = tuple(iter_attention_adapter_parameters(attention))
    census = parameter_census(model)

    assert {id(parameter) for parameter in model.parameters() if parameter.requires_grad} == {
        id(parameter) for parameter in adapter_parameters
    }
    assert census["linear_lora_params"] == sum(parameter.numel() for parameter in adapter_parameters)
    assert census["group_breakdown"]["Fusion Encoder"]["adapter_targets"] == 1
    assert census["group_breakdown"]["Fusion Encoder"]["adapter_params"] == census["linear_lora_params"]
