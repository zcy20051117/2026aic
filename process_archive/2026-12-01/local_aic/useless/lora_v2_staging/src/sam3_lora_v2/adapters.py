"""Small, generic LoRA adapters for linear and standard convolution layers."""

import math

import torch
from torch import nn
from torch.nn import functional as F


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
