import pytest
import torch

from sam3_lora_v2.adapters import ConvLoRA, LinearLoRA, effective_rank


def test_effective_rank_clamps_to_layer_dimensions_and_rejects_invalid_sizes():
    assert effective_rank(32, 64) == 8
    assert effective_rank(9, 1) == 1
    with pytest.raises(ValueError):
        effective_rank(0, 4)
    with pytest.raises(ValueError):
        effective_rank(4, -1)


def test_linear_lora_starts_as_the_frozen_base_and_adapters_receive_gradients():
    base = torch.nn.Linear(5, 3)
    adapter = LinearLoRA(base)
    x = torch.randn(4, 5, requires_grad=True)

    assert adapter.alpha_eff == 6
    assert adapter.scaling == 2
    assert adapter.lora_a.shape == (3, 5)
    assert adapter.lora_b.shape == (3, 3)
    assert not base.weight.requires_grad
    assert base.bias is not None and not base.bias.requires_grad
    assert torch.equal(adapter(x), base(x))

    adapter(x).sum().backward()
    assert adapter.lora_b.grad is not None
    assert adapter.lora_a.grad is not None
    assert base.weight.grad is None
    assert base.bias.grad is None


def test_linear_lora_supports_rank_one_float64_on_the_base_device():
    base = torch.nn.Linear(4, 1, dtype=torch.float64)
    adapter = LinearLoRA(base)
    x = torch.randn(2, 4, dtype=torch.float64, device=base.weight.device)

    assert adapter.lora_a.shape == (1, 4)
    assert adapter.lora_b.shape == (1, 1)
    assert adapter.lora_a.dtype == adapter.lora_b.dtype == torch.float64
    assert adapter.lora_a.device == adapter.lora_b.device == base.weight.device
    y = adapter(x)
    assert y.shape == (2, 1)
    assert y.dtype == x.dtype
    assert y.device == x.device


def test_conv_lora_starts_as_base_and_preserves_standard_conv_geometry():
    base = torch.nn.Conv2d(
        3, 2, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2), dilation=(1, 1)
    )
    adapter = ConvLoRA(base)
    x = torch.randn(2, 3, 9, 10)

    assert not base.weight.requires_grad
    assert base.bias is not None and not base.bias.requires_grad
    assert adapter.lora_a.kernel_size == (1, 1)
    assert adapter.lora_a.stride == (1, 1)
    assert adapter.lora_a.padding == (0, 0)
    assert adapter.lora_a.dilation == (1, 1)
    assert adapter.lora_b.kernel_size == base.kernel_size
    assert adapter.lora_b.stride == base.stride
    assert adapter.lora_b.padding == base.padding
    assert adapter.lora_b.dilation == base.dilation
    assert torch.equal(adapter(x), base(x))
    assert adapter(x).shape == base(x).shape

    adapter(x).sum().backward()
    assert adapter.lora_b.weight.grad is not None
    assert adapter.lora_a.weight.grad is not None
    assert base.weight.grad is None


def test_conv_lora_inherits_float64_and_base_device():
    base = torch.nn.Conv2d(3, 2, kernel_size=3, padding=1, dtype=torch.float64)
    adapter = ConvLoRA(base)
    x = torch.randn(2, 3, 5, 5, dtype=torch.float64, device=base.weight.device)

    assert adapter.lora_a.weight.dtype == torch.float64
    assert adapter.lora_b.weight.dtype == torch.float64
    assert adapter.lora_a.weight.device == base.weight.device
    assert adapter.lora_b.weight.device == base.weight.device
    y = adapter(x)
    assert y.dtype == torch.float64
    assert y.device == base.weight.device
    assert torch.equal(y, base(x))


@pytest.mark.parametrize("groups", [2, 4])
def test_conv_lora_rejects_every_grouped_or_depthwise_conv(groups):
    base = torch.nn.Conv2d(4, 4, kernel_size=3, groups=groups)
    with pytest.raises(ValueError, match="groups == 1"):
        ConvLoRA(base)


def test_linear_lora_preserves_multihead_attention_weight_interface():
    attention = torch.nn.MultiheadAttention(embed_dim=4, num_heads=2, batch_first=True)
    attention.out_proj = LinearLoRA(attention.out_proj)
    x = torch.randn(2, 3, 4)
    output, _ = attention(x, x, x, need_weights=False)
    assert output.shape == x.shape
    output.sum().backward()
    assert attention.out_proj.lora_a.grad is not None
    assert attention.out_proj.lora_b.grad is not None
