"""LoRA adapters for linear, convolution, and attention Q/K/V weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


def effective_rank(in_dim: int, out_dim: int, nominal_rank: int = 8) -> int:
    """Return the LoRA rank that fits both dimensions of a layer."""
    if in_dim <= 0 or out_dim <= 0:
        raise ValueError("in_dim and out_dim must be positive")
    if nominal_rank <= 0:
        raise ValueError("nominal_rank must be positive")
    return min(nominal_rank, in_dim, out_dim)


class LinearLoRA(nn.Module):
    """A frozen ``Linear`` layer plus a zero-initialized LoRA residual."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        rank = effective_rank(base.in_features, base.out_features)
        self.alpha_eff = 2 * rank
        self.scaling = self.alpha_eff / rank
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * F.linear(F.linear(x, self.lora_a), self.lora_b)

    @property
    def weight(self) -> torch.Tensor:
        """Effective weight for consumers such as MultiheadAttention.

        PyTorch's ``MultiheadAttention`` bypasses ``out_proj.forward`` and
        calls functional attention with ``out_proj.weight`` directly.  This
        property preserves its public Linear interface while keeping the
        low-rank update differentiable.
        """
        return self.base.weight + self.scaling * (self.lora_b @ self.lora_a)

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features


class ConvLoRA(nn.Module):
    """A frozen standard ``Conv2d`` layer plus a LoRA residual convolution."""

    def __init__(self, base: nn.Conv2d) -> None:
        super().__init__()
        if base.groups != 1:
            raise ValueError("ConvLoRA only supports groups == 1")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        rank = effective_rank(base.in_channels, base.out_channels)
        self.alpha_eff = 2 * rank
        self.scaling = self.alpha_eff / rank
        factory = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_a = nn.Conv2d(
            base.in_channels, rank, kernel_size=1, stride=1, padding=0, dilation=1, bias=False, **factory
        )
        self.lora_b = nn.Conv2d(
            rank,
            base.out_channels,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
            **factory,
        )
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_b(self.lora_a(x))


class WeightLoRA(nn.Module):
    """Parametrization adding a zero-initialized low-rank matrix delta."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError("WeightLoRA requires a two-dimensional weight")
        out_dim, in_dim = weight.shape
        rank = effective_rank(in_dim, out_dim)
        self.alpha_eff = 2 * rank
        self.scaling = self.alpha_eff / rank
        self.lora_a = nn.Parameter(torch.empty(rank, in_dim, device=weight.device, dtype=weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_dim, rank, device=weight.device, dtype=weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        return base_weight + self.scaling * (self.lora_b @ self.lora_a)

    def adapter_parameters(self):
        return self.lora_a, self.lora_b


class PackedQKVLoRA(nn.Module):
    """One parametrization with independent low-rank Q, K, and V deltas."""

    def __init__(self, weight: torch.Tensor, embed_dim: int) -> None:
        super().__init__()
        if weight.ndim != 2 or weight.shape[0] != 3 * embed_dim:
            raise ValueError("Packed QKV weight must have shape (3 * embed_dim, input_dim)")
        self.embed_dim = int(embed_dim)
        for prefix in ("q", "k", "v"):
            adapter = WeightLoRA(weight[:embed_dim])
            self.register_parameter(f"{prefix}_lora_a", adapter.lora_a)
            self.register_parameter(f"{prefix}_lora_b", adapter.lora_b)
        rank = self.q_lora_a.shape[0]
        self.alpha_eff = 2 * rank
        self.scaling = self.alpha_eff / rank

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        deltas = [
            getattr(self, f"{prefix}_lora_b") @ getattr(self, f"{prefix}_lora_a")
            for prefix in ("q", "k", "v")
        ]
        return base_weight + self.scaling * torch.cat(deltas, dim=0)

    def adapter_parameters(self):
        return tuple(
            getattr(self, f"{prefix}_lora_{side}")
            for prefix in ("q", "k", "v")
            for side in ("a", "b")
        )


def is_attention_module(module: nn.Module) -> bool:
    """Return whether a module exposes the MultiheadAttention weight contract."""

    return (
        hasattr(module, "embed_dim")
        and isinstance(getattr(module, "out_proj", None), nn.Linear)
        and (
            isinstance(getattr(module, "in_proj_weight", None), nn.Parameter)
            or all(
                isinstance(getattr(module, name, None), nn.Parameter)
                for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight")
            )
        )
    )


def inject_attention_qkv_lora(module: nn.Module, major_module: str, full_module_name: str) -> None:
    """Parametrize an attention module's Q/K/V weights without replacing its forward."""

    if not is_attention_module(module):
        raise TypeError(f"Unsupported attention module: {type(module).__name__}")
    if getattr(module, "_sam3_lora_v2_qkv_injected", False):
        raise RuntimeError(f"Attention QKV LoRA already injected: {full_module_name}")
    packed = getattr(module, "in_proj_weight", None)
    if isinstance(packed, nn.Parameter):
        parametrize.register_parametrization(module, "in_proj_weight", PackedQKVLoRA(packed, module.embed_dim))
    else:
        for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight"):
            weight = getattr(module, name)
            parametrize.register_parametrization(module, name, WeightLoRA(weight))
    module._sam3_lora_v2_qkv_injected = True
    module.lora_major_module = major_module
    module.lora_full_module_name = full_module_name


def iter_attention_adapter_parameters(module: nn.Module):
    """Yield only Q/K/V low-rank parameters, exactly once."""

    seen: set[int] = set()
    for child in module.modules():
        if isinstance(child, (WeightLoRA, PackedQKVLoRA)):
            for parameter in child.adapter_parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter
