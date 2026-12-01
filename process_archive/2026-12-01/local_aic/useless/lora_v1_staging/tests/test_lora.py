import torch

from sam3_lora_v1.lora import LoRALinear


def test_zero_initialized_lora_matches_base_and_trains_only_adapters():
    torch.manual_seed(7)
    base = torch.nn.Linear(5, 3, bias=True)
    adapter = LoRALinear(base, rank=2, alpha=4, dropout=0.0)
    x = torch.randn(4, 5)

    assert torch.allclose(adapter(x), base(x), atol=1e-7, rtol=0)
    assert not adapter.base.weight.requires_grad
    assert not adapter.base.bias.requires_grad
    assert adapter.lora_a.requires_grad and adapter.lora_b.requires_grad

    adapter(x).sum().backward()
    assert adapter.lora_a.grad is not None
    assert adapter.lora_b.grad is not None


def test_lora_parameters_follow_the_wrapped_linear_device_and_dtype():
    base = torch.nn.Linear(3, 4, dtype=torch.float64)
    adapter = LoRALinear(base, rank=2, alpha=4)
    assert adapter.lora_a.device == base.weight.device
    assert adapter.lora_b.device == base.weight.device
    assert adapter.lora_a.dtype == base.weight.dtype
    assert adapter.lora_b.dtype == base.weight.dtype
