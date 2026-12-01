#!/usr/bin/env python3

"""AIC DINO-only semantic segmentation: readable, self-contained source.

依赖：Python 3.10+、PyTorch 2.7+、NumPy、Pillow。
使用完整 best.pth，无需 YOLO 权重、原始 DINO 权重或原项目目录。
输入为 1024 x 1024 RGB 图片，输出为原项目的 1..8 类别编号 PNG。
目录：命令行与模型加载在文件末尾；前部依次为 DINO、Adapter、Decoder。

DINOv3-derived source: Copyright (c) Meta Platforms, Inc. and affiliates.
Use and distribution are governed by the DINOv3 License Agreement.
Original upstream copyright notices are retained here.
"""

from __future__ import annotations


# Standard-library and third-party imports

from contextlib import nullcontext
from enum import Enum
from functools import partial
from pathlib import Path
from torch import Tensor
from torch import nn
from torch.amp import custom_bwd
from torch.amp import custom_fwd
from torch.autograd import Function
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.nn.init import constant_
from torch.nn.init import normal_
from torch.nn.init import xavier_uniform_
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Literal
from typing import Mapping
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union
from urllib.parse import urlparse
import copy
import logging
import math
import numpy as np
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init
import torch.utils.checkpoint as cp
import types
import warnings

import argparse
import gc
import json
import time
from pathlib import Path
from PIL import Image


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


class Weights(Enum):
    LVD1689M = "LVD1689M"
    SAT493M = "SAT493M"


# ============================================================================
# Source: dinov3.layers.rms_norm
# ============================================================================


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-05):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-06),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-05),
    "rmsnorm": RMSNorm,
}


# ============================================================================
# Source: dinov3.layers.patch_embed
# ============================================================================


def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    assert isinstance(x, int)
    return (x, x)


# ============================================================================
# Source: dinov3.layers.patch_embed
# ============================================================================


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D)

    Args:
        img_size: Image size.
        patch_size: Patch token size.
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Callable | None = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()
        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        patch_grid_size = (image_HW[0] // patch_HW[0], image_HW[1] // patch_HW[1])
        self.img_size = image_HW
        self.patch_size = patch_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten_embedding = flatten_embedding
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_HW, stride=patch_HW)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        x = self.proj(x)
        H, W = (x.size(2), x.size(3))
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)
        return x

    def flops(self) -> float:
        Ho, Wo = self.patches_resolution
        flops = Ho * Wo * self.embed_dim * self.in_chans * (self.patch_size[0] * self.patch_size[1])
        if self.norm is not None:
            flops += Ho * Wo * self.embed_dim
        return flops

    def reset_parameters(self):
        k = 1 / (self.in_chans * self.patch_size[0] ** 2)
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        if self.proj.bias is not None:
            nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))


# ============================================================================
# Source: dinov3.layers.rope_position_encoding
# ============================================================================


class RopePositionEmbedding(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if base is None and (not both_periods) or (base is not None and both_periods):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")
        D_head = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = D_head
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype
        self.register_buffer(
            "periods", torch.empty(D_head // 4, device=device, dtype=dtype), persistent=True
        )
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        device = self.periods.device
        dtype = self.dtype
        dd = {"device": device, "dtype": dtype}
        if self.normalize_coords == "max":
            max_HW = max(H, W)
            coords_h = torch.arange(0.5, H, **dd) / max_HW
            coords_w = torch.arange(0.5, W, **dd) / max_HW
        elif self.normalize_coords == "min":
            min_HW = min(H, W)
            coords_h = torch.arange(0.5, H, **dd) / min_HW
            coords_w = torch.arange(0.5, W, **dd) / min_HW
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **dd) / H
            coords_w = torch.arange(0.5, W, **dd) / W
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
        coords = coords.flatten(0, 1)
        coords = 2.0 * coords - 1.0
        if self.training and self.shift_coords is not None:
            shift_hw = torch.empty(2, **dd).uniform_(-self.shift_coords, self.shift_coords)
            coords += shift_hw[None, :]
        if self.training and self.jitter_coords is not None:
            jitter_max = np.log(self.jitter_coords)
            jitter_min = -jitter_max
            jitter_hw = torch.empty(2, **dd).uniform_(jitter_min, jitter_max).exp()
            coords *= jitter_hw[None, :]
        if self.training and self.rescale_coords is not None:
            rescale_max = np.log(self.rescale_coords)
            rescale_min = -rescale_max
            rescale_hw = torch.empty(1, **dd).uniform_(rescale_min, rescale_max).exp()
            coords *= rescale_hw
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2)
        angles = angles.tile(2)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        return (sin, cos)

    def _init_weights(self):
        device = self.periods.device
        dtype = self.dtype
        if self.base is not None:
            periods = self.base ** (
                2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2)
            )
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)
            periods = base**exponents
            periods = periods / base
            periods = periods * self.max_period
        self.periods.data = periods


# ============================================================================
# Source: dinov3.utils.utils
# ============================================================================


def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[Tuple[int]], List[int]]:
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return (flattened, shapes, num_tokens)


# ============================================================================
# Source: dinov3.utils.utils
# ============================================================================


def uncat_with_shapes(
    flattened: Tensor, shapes: List[Tuple[int]], num_tokens: List[int]
) -> List[Tensor]:
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    outputs_reshaped = [o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)]
    return outputs_reshaped


# ============================================================================
# Source: dinov3.layers.ffn_layers
# ============================================================================


class ListForwardMixin(object):

    def forward(self, x: Tensor):
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


# ============================================================================
# Source: dinov3.layers.ffn_layers
# ============================================================================


class Mlp(nn.Module, ListForwardMixin):

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias, device=device)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, device=device)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ============================================================================
# Source: dinov3.layers.ffn_layers
# ============================================================================


class SwiGLUFFN(nn.Module, ListForwardMixin):

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Optional[Callable[..., nn.Module]] = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
        device=None,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        d = int(hidden_features * 2 / 3)
        swiglu_hidden_features = d + -d % align_to
        self.w1 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w2 = nn.Linear(in_features, swiglu_hidden_features, bias=bias, device=device)
        self.w3 = nn.Linear(swiglu_hidden_features, out_features, bias=bias, device=device)

    def forward(self, x: Tensor) -> Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}


# ============================================================================
# Source: dinov3.utils.utils
# ============================================================================


def named_apply(
    fn: Callable,
    module: nn.Module,
    name: str = "",
    depth_first: bool = True,
    include_root: bool = False,
) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(
            fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True
        )
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


# ============================================================================
# Source: dinov3.layers.layer_scale
# ============================================================================


class LayerScale(nn.Module):

    def __init__(
        self,
        dim: int,
        init_values: Union[float, Tensor] = 1e-05,
        inplace: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.empty(dim, device=device))
        self.init_values = init_values

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================


def init_weights_vit(module: nn.Module, name: str = ""):
    if isinstance(module, nn.Linear):
        torch.nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        if hasattr(module, "bias_mask") and module.bias_mask is not None:
            o = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[o // 3 : 2 * o // 3].fill_(0)
    if isinstance(module, nn.LayerNorm):
        module.reset_parameters()
    if isinstance(module, LayerScale):
        module.reset_parameters()
    if isinstance(module, PatchEmbed):
        module.reset_parameters()
    if isinstance(module, RMSNorm):
        module.reset_parameters()


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================

logger = logging.getLogger("dinov3")


# ============================================================================
# Source: dinov3.layers.attention
# ============================================================================


class LinearKMaskedBias(nn.Linear):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = (
            self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        )
        return F.linear(input, self.weight, masked_bias)


# ============================================================================
# Source: dinov3.layers.attention
# ============================================================================


def rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


# ============================================================================
# Source: dinov3.layers.attention
# ============================================================================


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return x * cos + rope_rotate_half(x) * sin


# ============================================================================
# Source: dinov3.layers.attention
# ============================================================================


class SelfAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** (-0.5)
        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(
        self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)
        q = torch.cat((q_prefix, q), dim=-2)
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)
        k = torch.cat((k_prefix, k), dim=-2)
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return (q, k)

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
        assert len(x_list) == len(rope_list)
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        qkv_flat = self.qkv(x_flat)
        qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
        att_out = []
        for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
            att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
        x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
        x_flat = self.proj(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])


# ============================================================================
# Source: dinov3.layers.block
# ============================================================================

torch._dynamo.config.accumulated_cache_size_limit = 1024


# ============================================================================
# Source: dinov3.layers.block
# ============================================================================


class SelfAttentionBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        drop_path: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )
        self.ls1 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = (
            LayerScale(dim, init_values=init_values, device=device)
            if init_values
            else nn.Identity()
        )
        self.sample_drop_ratio = drop_path

    @staticmethod
    def _maybe_index_rope(
        rope: tuple[Tensor, Tensor] | None, indices: Tensor
    ) -> tuple[Tensor, Tensor] | None:
        if rope is None:
            return None
        sin, cos = rope
        assert sin.ndim == cos.ndim
        if sin.ndim == 4:
            return (sin[indices], cos[indices])
        else:
            return (sin, cos)

    def _forward(self, x: Tensor, rope=None) -> Tensor:
        """
        This is the reference implementation for a single tensor, matching what is done below for a list.
        We call the list op on [x] instead of this function.
        """
        b, _, _ = x.shape
        sample_subset_size = max(int(b * (1 - self.sample_drop_ratio)), 1)
        residual_scale_factor = b / sample_subset_size
        if self.training and self.sample_drop_ratio > 0.0:
            indices_1 = torch.randperm(b, device=x.device)[:sample_subset_size]
            x_subset_1 = x[indices_1]
            rope_subset = self._maybe_index_rope(rope, indices_1)
            residual_1 = self.attn(self.norm1(x_subset_1), rope=rope_subset)
            x_attn = torch.index_add(
                x, dim=0, source=self.ls1(residual_1), index=indices_1, alpha=residual_scale_factor
            )
            indices_2 = torch.randperm(b, device=x.device)[:sample_subset_size]
            x_subset_2 = x_attn[indices_2]
            residual_2 = self.mlp(self.norm2(x_subset_2))
            x_ffn = torch.index_add(
                x_attn,
                dim=0,
                source=self.ls2(residual_2),
                index=indices_2,
                alpha=residual_scale_factor,
            )
        else:
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
        return x_ffn

    def _forward_list(self, x_list: List[Tensor], rope_list=None) -> List[Tensor]:
        """
        This list operator concatenates the tokens from the list of inputs together to save
        on the elementwise operations. Torch-compile memory-planning allows hiding the overhead
        related to concat ops.
        """
        b_list = [x.shape[0] for x in x_list]
        sample_subset_sizes = [max(int(b * (1 - self.sample_drop_ratio)), 1) for b in b_list]
        residual_scale_factors = [
            b / sample_subset_size for b, sample_subset_size in zip(b_list, sample_subset_sizes)
        ]
        if self.training and self.sample_drop_ratio > 0.0:
            indices_1_list = [
                torch.randperm(b, device=x.device)[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_1_list = [x[indices_1] for x, indices_1 in zip(x_list, indices_1_list)]
            if rope_list is not None:
                rope_subset_list = [
                    self._maybe_index_rope(rope, indices_1)
                    for rope, indices_1 in zip(rope_list, indices_1_list)
                ]
            else:
                rope_subset_list = rope_list
            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_1_list)
            norm1 = uncat_with_shapes(self.norm1(flattened), shapes, num_tokens)
            residual_1_list = self.attn.forward_list(norm1, rope_list=rope_subset_list)
            x_attn_list = [
                torch.index_add(
                    x,
                    dim=0,
                    source=self.ls1(residual_1),
                    index=indices_1,
                    alpha=residual_scale_factor,
                )
                for x, residual_1, indices_1, residual_scale_factor in zip(
                    x_list, residual_1_list, indices_1_list, residual_scale_factors
                )
            ]
            indices_2_list = [
                torch.randperm(b, device=x.device)[:sample_subset_size]
                for x, b, sample_subset_size in zip(x_list, b_list, sample_subset_sizes)
            ]
            x_subset_2_list = [x[indices_2] for x, indices_2 in zip(x_attn_list, indices_2_list)]
            flattened, shapes, num_tokens = cat_keep_shapes(x_subset_2_list)
            norm2_flat = self.norm2(flattened)
            norm2_list = uncat_with_shapes(norm2_flat, shapes, num_tokens)
            residual_2_list = self.mlp.forward_list(norm2_list)
            x_ffn = [
                torch.index_add(
                    x_attn,
                    dim=0,
                    source=self.ls2(residual_2),
                    index=indices_2,
                    alpha=residual_scale_factor,
                )
                for x_attn, residual_2, indices_2, residual_scale_factor in zip(
                    x_attn_list, residual_2_list, indices_2_list, residual_scale_factors
                )
            ]
        else:
            x_out = []
            for x, rope in zip(x_list, rope_list):
                x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
                x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
                x_out.append(x_ffn)
            x_ffn = x_out
        return x_ffn

    def forward(self, x_or_x_list, rope_or_rope_list=None) -> List[Tensor]:
        if isinstance(x_or_x_list, Tensor):
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list])[0]
        elif isinstance(x_or_x_list, list):
            if rope_or_rope_list is None:
                rope_or_rope_list = [None for x in x_or_x_list]
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list)
        else:
            raise AssertionError


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================

dtype_dict = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# ============================================================================
# Source: dinov3.models.vision_transformer
# ============================================================================


class DinoVisionTransformer(nn.Module):

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        pos_embed_rope_base: float = 100.0,
        pos_embed_rope_min_period: float | None = None,
        pos_embed_rope_max_period: float | None = None,
        pos_embed_rope_normalize_coords: Literal["min", "max", "separate"] = "separate",
        pos_embed_rope_shift_coords: float | None = None,
        pos_embed_rope_jitter_coords: float | None = None,
        pos_embed_rope_rescale_coords: float | None = None,
        pos_embed_rope_dtype: str = "bf16",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_path_rate: float = 0.0,
        layerscale_init: float | None = None,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 0,
        mask_k_bias: bool = False,
        untie_cls_and_patch_norms: bool = False,
        untie_global_and_local_cls_norm: bool = False,
        device: Any | None = None,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs
        norm_layer_cls = norm_layer_dict[norm_layer]
        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            flatten_embedding=False,
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim, device=device))
        self.n_storage_tokens = n_storage_tokens
        if self.n_storage_tokens > 0:
            self.storage_tokens = nn.Parameter(
                torch.empty(1, n_storage_tokens, embed_dim, device=device)
            )
        logger.info(f"using base={pos_embed_rope_base} for rope new")
        logger.info(f"using min_period={pos_embed_rope_min_period} for rope new")
        logger.info(f"using max_period={pos_embed_rope_max_period} for rope new")
        logger.info(f"using normalize_coords={pos_embed_rope_normalize_coords} for rope new")
        logger.info(f"using shift_coords={pos_embed_rope_shift_coords} for rope new")
        logger.info(f"using rescale_coords={pos_embed_rope_rescale_coords} for rope new")
        logger.info(f"using jitter_coords={pos_embed_rope_jitter_coords} for rope new")
        logger.info(f"using dtype={pos_embed_rope_dtype} for rope new")
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=pos_embed_rope_base,
            min_period=pos_embed_rope_min_period,
            max_period=pos_embed_rope_max_period,
            normalize_coords=pos_embed_rope_normalize_coords,
            shift_coords=pos_embed_rope_shift_coords,
            jitter_coords=pos_embed_rope_jitter_coords,
            rescale_coords=pos_embed_rope_rescale_coords,
            dtype=dtype_dict[pos_embed_rope_dtype],
            device=device,
        )
        logger.info(f"using {ffn_layer} layer as FFN")
        ffn_layer_cls = ffn_layer_dict[ffn_layer]
        ffn_ratio_sequence = [ffn_ratio] * depth
        blocks_list = [
            SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=ffn_ratio_sequence[i],
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=drop_path_rate,
                norm_layer=norm_layer_cls,
                act_layer=nn.GELU,
                ffn_layer=ffn_layer_cls,
                init_values=layerscale_init,
                mask_k_bias=mask_k_bias,
                device=device,
            )
            for i in range(depth)
        ]
        self.chunked_blocks = False
        self.blocks = nn.ModuleList(blocks_list)
        self.norm = norm_layer_cls(embed_dim)
        self.untie_cls_and_patch_norms = untie_cls_and_patch_norms
        if untie_cls_and_patch_norms:
            self.cls_norm = norm_layer_cls(embed_dim)
        else:
            self.cls_norm = None
        self.untie_global_and_local_cls_norm = untie_global_and_local_cls_norm
        if untie_global_and_local_cls_norm:
            self.local_cls_norm = norm_layer_cls(embed_dim)
        else:
            self.local_cls_norm = None
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim, device=device))

    def init_weights(self):
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        if self.n_storage_tokens > 0:
            nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        named_apply(init_weights_vit, self)

    def prepare_tokens_with_masks(self, x: Tensor, masks=None) -> Tuple[Tensor, Tuple[int]]:
        x = self.patch_embed(x)
        B, H, W, _ = x.shape
        x = x.flatten(1, 2)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        if self.n_storage_tokens > 0:
            storage_tokens = self.storage_tokens
        else:
            storage_tokens = torch.empty(
                1, 0, cls_token.shape[-1], dtype=cls_token.dtype, device=cls_token.device
            )
        x = torch.cat([cls_token.expand(B, -1, -1), storage_tokens.expand(B, -1, -1), x], dim=1)
        return (x, (H, W))

    def forward_features_list(
        self, x_list: List[Tensor], masks_list: List[Tensor]
    ) -> List[Dict[str, Tensor]]:
        x = []
        rope = []
        for t_x, t_masks in zip(x_list, masks_list):
            t2_x, hw_tuple = self.prepare_tokens_with_masks(t_x, t_masks)
            x.append(t2_x)
            rope.append(hw_tuple)
        for _, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = [self.rope_embed(H=H, W=W) for H, W in rope]
            else:
                rope_sincos = [None for r in rope]
            x = blk(x, rope_sincos)
        all_x = x
        output = []
        for idx, (x, masks) in enumerate(zip(all_x, masks_list)):
            if self.untie_cls_and_patch_norms or self.untie_global_and_local_cls_norm:
                if self.untie_global_and_local_cls_norm and self.training and (idx == 1):
                    x_norm_cls_reg = self.local_cls_norm(x[:, : self.n_storage_tokens + 1])
                elif self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(x[:, : self.n_storage_tokens + 1])
                else:
                    x_norm_cls_reg = self.norm(x[:, : self.n_storage_tokens + 1])
                x_norm_patch = self.norm(x[:, self.n_storage_tokens + 1 :])
            else:
                x_norm = self.norm(x)
                x_norm_cls_reg = x_norm[:, : self.n_storage_tokens + 1]
                x_norm_patch = x_norm[:, self.n_storage_tokens + 1 :]
            output.append(
                {
                    "x_norm_clstoken": x_norm_cls_reg[:, 0],
                    "x_storage_tokens": x_norm_cls_reg[:, 1:],
                    "x_norm_patchtokens": x_norm_patch,
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return output

    def forward_features(
        self, x: Tensor | List[Tensor], masks: Optional[Tensor] = None
    ) -> List[Dict[str, Tensor]]:
        if isinstance(x, torch.Tensor):
            return self.forward_features_list([x], [masks])[0]
        else:
            return self.forward_features_list(x, masks)

    def _get_intermediate_layers_not_chunked(self, x: Tensor, n: int = 1) -> List[Tensor]:
        x, (H, W) = self.prepare_tokens_with_masks(x)
        output, total_block_len = ([], len(self.blocks))
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i, blk in enumerate(self.blocks):
            if self.rope_embed is not None:
                rope_sincos = self.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)
            if i in blocks_to_take:
                output.append(x)
        assert len(output) == len(
            blocks_to_take
        ), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        *,
        n: Union[int, Sequence] = 1,
        reshape: bool = False,
        return_class_token: bool = False,
        return_extra_tokens: bool = False,
        norm: bool = True,
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        outputs = self._get_intermediate_layers_not_chunked(x, n)
        if norm:
            outputs_normed = []
            for out in outputs:
                if self.untie_cls_and_patch_norms:
                    x_norm_cls_reg = self.cls_norm(out[:, : self.n_storage_tokens + 1])
                    x_norm_patch = self.norm(out[:, self.n_storage_tokens + 1 :])
                    outputs_normed.append(torch.cat((x_norm_cls_reg, x_norm_patch), dim=1))
                else:
                    outputs_normed.append(self.norm(out))
            outputs = outputs_normed
        class_tokens = [out[:, 0] for out in outputs]
        extra_tokens = [out[:, 1 : self.n_storage_tokens + 1] for out in outputs]
        outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            B, _, h, w = x.shape
            outputs = [
                out.reshape(B, h // self.patch_size, w // self.patch_size, -1)
                .permute(0, 3, 1, 2)
                .contiguous()
                for out in outputs
            ]
        if not return_class_token and (not return_extra_tokens):
            return tuple(outputs)
        elif return_class_token and (not return_extra_tokens):
            return tuple(zip(outputs, class_tokens))
        elif not return_class_token and return_extra_tokens:
            return tuple(zip(outputs, extra_tokens))
        elif return_class_token and return_extra_tokens:
            return tuple(zip(outputs, class_tokens, extra_tokens))

    def forward(
        self, *args, is_training: bool = False, **kwargs
    ) -> List[Dict[str, Tensor]] | Tensor:
        ret = self.forward_features(*args, **kwargs)
        if is_training:
            return ret
        else:
            return self.head(ret["x_norm_clstoken"])


# ============================================================================
# Source: dinov3.hub.utils
# ============================================================================


def _safe_load_state_dict_from_url(url: str, **kwargs):
    if torch.__version__ >= (2, 1):
        local_kwargs = {**kwargs, "weights_only": True}
    else:
        local_kwargs = kwargs
    return torch.hub.load_state_dict_from_url(url, **local_kwargs)


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def _make_dinov3_vit_model_arch(*, patch_size: int = 16, compact_arch_name: str = "vitb"):
    if "plus" in compact_arch_name:
        model_arch = compact_arch_name.replace("plus", f"{patch_size}plus")
    else:
        model_arch = f"{compact_arch_name}{patch_size}"
    return model_arch


# ============================================================================
# Source: dinov3.hub.utils
# ============================================================================

_DINOV3_BASE_URL = "https://dl.fbaipublicfiles.com/dinov3"


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def _make_dinov3_vit_model_url(
    *,
    patch_size: int = 16,
    compact_arch_name: str = "vitb",
    version: Optional[str] = None,
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
):
    model_name = "dinov3"
    model_arch = _make_dinov3_vit_model_arch(
        patch_size=patch_size, compact_arch_name=compact_arch_name
    )
    version_suffix = f"_{version}" if version else ""
    weights_name = weights.value.lower()
    hash_suffix = f"-{hash}" if hash else ""
    model_dir = f"{model_name}_{model_arch}"
    model_filename = (
        f"{model_name}_{model_arch}_pretrain_{weights_name}{version_suffix}{hash_suffix}.pth"
    )
    return os.path.join(_DINOV3_BASE_URL, model_dir, model_filename)


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def is_url(path: str) -> bool:
    parsed = urlparse(path)
    return parsed.scheme in ("https", "file")


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def convert_path_or_url_to_url(path: str) -> str:
    if is_url(path):
        return path
    return Path(path).expanduser().resolve().as_uri()


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def _make_dinov3_vit(
    *,
    img_size: int = 224,
    patch_size: int = 16,
    in_chans: int = 3,
    compact_arch_name: str = "vitb",
    pos_embed_rope_base: float = 100.0,
    pos_embed_rope_min_period: float | None = None,
    pos_embed_rope_max_period: float | None = None,
    pos_embed_rope_normalize_coords: str = "separate",
    pos_embed_rope_shift_coords: float | None = None,
    pos_embed_rope_jitter_coords: float | None = None,
    pos_embed_rope_rescale_coords: float | None = None,
    pos_embed_rope_dtype: str = "fp32",
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    ffn_ratio: float = 4.0,
    qkv_bias: bool = True,
    drop_path_rate: float = 0.0,
    layerscale_init: float | None = None,
    norm_layer: str = "layernorm",
    ffn_layer: str = "mlp",
    ffn_bias: bool = True,
    proj_bias: bool = True,
    n_storage_tokens: int = 0,
    mask_k_bias: bool = False,
    pretrained: bool = True,
    version: Optional[str] = None,
    weights: Union[Weights, str] = Weights.LVD1689M,
    hash: Optional[str] = None,
    check_hash: bool = False,
    **kwargs,
):
    vit_kwargs = dict(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        pos_embed_rope_base=pos_embed_rope_base,
        pos_embed_rope_min_period=pos_embed_rope_min_period,
        pos_embed_rope_max_period=pos_embed_rope_max_period,
        pos_embed_rope_normalize_coords=pos_embed_rope_normalize_coords,
        pos_embed_rope_shift_coords=pos_embed_rope_shift_coords,
        pos_embed_rope_jitter_coords=pos_embed_rope_jitter_coords,
        pos_embed_rope_rescale_coords=pos_embed_rope_rescale_coords,
        pos_embed_rope_dtype=pos_embed_rope_dtype,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        ffn_ratio=ffn_ratio,
        qkv_bias=qkv_bias,
        drop_path_rate=drop_path_rate,
        layerscale_init=layerscale_init,
        norm_layer=norm_layer,
        ffn_layer=ffn_layer,
        ffn_bias=ffn_bias,
        proj_bias=proj_bias,
        n_storage_tokens=n_storage_tokens,
        mask_k_bias=mask_k_bias,
    )
    vit_kwargs.update(**kwargs)
    model = DinoVisionTransformer(**vit_kwargs)
    if pretrained:
        if type(weights) is Weights and weights not in {Weights.LVD1689M, Weights.SAT493M}:
            raise ValueError(f"Unsupported weights for the backbone: {weights}")
        elif type(weights) is Weights:
            url = _make_dinov3_vit_model_url(
                patch_size=patch_size,
                compact_arch_name=compact_arch_name,
                version=version,
                weights=weights,
                hash=hash,
            )
        else:
            url = convert_path_or_url_to_url(weights)
        state_dict = _safe_load_state_dict_from_url(url, map_location="cpu", check_hash=check_hash)
        model.load_state_dict(state_dict, strict=True)
    else:
        model.init_weights()
    return model


# ============================================================================
# Source: dinov3.hub.backbones
# ============================================================================


def dinov3_vitl16(
    *,
    pretrained: bool = True,
    weights: Union[Weights, str] = Weights.LVD1689M,
    check_hash: bool = False,
    **kwargs,
):
    untie_global_and_local_cls_norm = False
    if weights == Weights.LVD1689M:
        if "hash" not in kwargs:
            kwargs["hash"] = "8aa4cbdd"
    elif weights == Weights.SAT493M:
        if "hash" not in kwargs:
            kwargs["hash"] = "eadcf0ff"
        untie_global_and_local_cls_norm = True
    elif type(weights) is str:
        import re

        pattern = "-(.{8}).pth"
        matches = re.findall(pattern, weights)
        if len(matches) != 1:
            raise ValueError(f"Unexpected weights specification for the ViT-L backbone: {weights}")
        hash = matches[0]
        if hash == "eadcf0ff":
            untie_global_and_local_cls_norm = True
    kwargs["version"] = None
    return _make_dinov3_vit(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=1024,
        depth=24,
        num_heads=16,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        untie_global_and_local_cls_norm=untie_global_and_local_cls_norm,
        pretrained=pretrained,
        weights=weights,
        compact_arch_name="vitl",
        check_hash=check_hash,
        **kwargs,
    )


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================


def _is_power_of_2(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError("invalid input for _is_power_of_2: {} (type: {})".format(n, type(n)))
    return n & n - 1 == 0 and n != 0


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================


def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):
    N_, S_, M_, D_ = value.shape
    _, Lq_, M_, L_, P_, _ = sampling_locations.shape
    value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for lid_, (H_, W_) in enumerate(value_spatial_shapes):
        value_l_ = value_list[lid_].flatten(2).transpose(1, 2).reshape(N_ * M_, D_, H_, W_)
        sampling_grid_l_ = sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = F.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_ * M_, 1, Lq_, L_ * P_)
    output = (
        (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights)
        .sum(-1)
        .view(N_, M_ * D_, Lq_)
    )
    return output.transpose(1, 2).contiguous()


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================

try:
    import MultiScaleDeformableAttention as MSDA
except ImportError:
    MSDA = None


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================


class MSDeformAttnFunction(Function):

    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(
        ctx,
        value,
        value_spatial_shapes,
        value_level_start_index,
        sampling_locations,
        attention_weights,
        im2col_step,
    ):
        ctx.im2col_step = im2col_step
        output = ms_deform_attn_core_pytorch(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        ctx.save_for_backward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
        )
        return output

    @staticmethod
    @once_differentiable
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        if MSDA is None:
            raise RuntimeError(
                "MultiScaleDeformableAttention is not available, please compile with CUDA if you want to train a segmentation head with deformable attention"
            )
        (
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
        ) = ctx.saved_tensors
        grad_value, grad_sampling_loc, grad_attn_weight = MSDA.ms_deform_attn_backward(
            value,
            value_spatial_shapes,
            value_level_start_index,
            sampling_locations,
            attention_weights,
            grad_output,
            ctx.im2col_step,
        )
        return (grad_value, None, None, grad_sampling_loc, grad_attn_weight, None)


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn
# ============================================================================


class MSDeformAttn(nn.Module):

    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4, ratio=1.0):
        """Multi-Scale Deformable Attention Module.

        :param d_model      hidden dimension
        :param n_levels     number of feature levels
        :param n_heads      number of attention heads
        :param n_points     number of sampling points per attention head per feature level
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads, but got {} and {}".format(d_model, n_heads)
            )
        _d_per_head = d_model // n_heads
        if not _is_power_of_2(_d_per_head):
            warnings.warn(
                "You'd better set d_model in MSDeformAttn to make the dimension of each attention head a power of 2 which is more efficient in our CUDA implementation."
            )
        self.im2col_step = 64
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.ratio = ratio
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, int(d_model * ratio))
        self.output_proj = nn.Linear(int(d_model * ratio), d_model)
        self._reset_parameters()

    def _reset_parameters(self):
        constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.n_heads, 1, 1, 2)
            .repeat(1, self.n_levels, self.n_points, 1)
        )
        for i in range(self.n_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))
        constant_(self.attention_weights.weight.data, 0.0)
        constant_(self.attention_weights.bias.data, 0.0)
        xavier_uniform_(self.value_proj.weight.data)
        constant_(self.value_proj.bias.data, 0.0)
        xavier_uniform_(self.output_proj.weight.data)
        constant_(self.output_proj.bias.data, 0.0)

    def forward(
        self,
        query,
        reference_points,
        input_flatten,
        input_spatial_shapes,
        input_level_start_index,
        input_padding_mask=None,
    ):
        """
        :param query                       (N, Length_{query}, C)
        :param reference_points            (N, Length_{query}, n_levels, 2), range in [0, 1], top-left (0,0), bottom-right (1, 1), including padding area
                                        or (N, Length_{query}, n_levels, 4), add additional (w, h) to form reference boxes
        :param input_flatten               (N, \\sum_{l=0}^{L-1} H_l \\cdot W_l, C)
        :param input_spatial_shapes        (n_levels, 2), [(H_0, W_0), (H_1, W_1), ..., (H_{L-1}, W_{L-1})]
        :param input_level_start_index     (n_levels, ), [0, H_0*W_0, H_0*W_0+H_1*W_1, H_0*W_0+H_1*W_1+H_2*W_2, ..., H_0*W_0+H_1*W_1+...+H_{L-1}*W_{L-1}]
        :param input_padding_mask          (N, \\sum_{l=0}^{L-1} H_l \\cdot W_l), True for padding elements, False for non-padding elements

        :return output                     (N, Length_{query}, C)
        """
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        assert (input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum() == Len_in
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))
        value = value.view(N, Len_in, self.n_heads, int(self.ratio * self.d_model) // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            N, Len_q, self.n_heads, self.n_levels * self.n_points
        )
        attention_weights = F.softmax(attention_weights, -1).view(
            N, Len_q, self.n_heads, self.n_levels, self.n_points
        )
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1
            )
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
            )
        else:
            raise ValueError(
                "Last dim of reference_points must be 2 or 4, but get {} instead.".format(
                    reference_points.shape[-1]
                )
            )
        output = MSDeformAttnFunction.apply(
            value,
            input_spatial_shapes,
            input_level_start_index,
            sampling_locations,
            attention_weights,
            self.im2col_step,
        )
        output = self.output_proj(output)
        return output


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class DWConv(nn.Module):

    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        n = N // 21
        x1 = x[:, 0 : 16 * n, :].transpose(1, 2).view(B, C, H * 2, W * 2).contiguous()
        x2 = x[:, 16 * n : 20 * n, :].transpose(1, 2).view(B, C, H, W).contiguous()
        x3 = x[:, 20 * n :, :].transpose(1, 2).view(B, C, H // 2, W // 2).contiguous()
        x1 = self.dwconv(x1).flatten(2).transpose(1, 2)
        x2 = self.dwconv(x2).flatten(2).transpose(1, 2)
        x3 = self.dwconv(x3).flatten(2).transpose(1, 2)
        x = torch.cat([x1, x2, x3], dim=1)
        return x


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class ConvFFN(nn.Module):

    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class Extractor(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        n_levels=1,
        deform_ratio=1.0,
        with_cffn=True,
        cffn_ratio=0.25,
        drop=0.0,
        drop_path=0.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-06),
        with_cp=False,
    ):
        super().__init__()
        self.query_norm = norm_layer(dim)
        self.feat_norm = norm_layer(dim)
        self.attn = MSDeformAttn(
            d_model=dim, n_levels=n_levels, n_heads=num_heads, n_points=n_points, ratio=deform_ratio
        )
        self.with_cffn = with_cffn
        self.with_cp = with_cp
        if with_cffn:
            self.ffn = ConvFFN(in_features=dim, hidden_features=int(dim * cffn_ratio), drop=drop)
            self.ffn_norm = norm_layer(dim)
            self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, query, reference_points, feat, spatial_shapes, level_start_index, H, W):

        def _inner_forward(query, feat):
            attn = self.attn(
                self.query_norm(query),
                reference_points,
                self.feat_norm(feat),
                spatial_shapes,
                level_start_index,
                None,
            )
            query = query + attn
            if self.with_cffn:
                query = query + self.drop_path(self.ffn(self.ffn_norm(query), H, W))
            return query

        if self.with_cp and query.requires_grad:
            query = cp.checkpoint(_inner_forward, query, feat)
        else:
            query = _inner_forward(query, feat)
        return query


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class InteractionBlockWithCls(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=6,
        n_points=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-06),
        drop=0.0,
        drop_path=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        init_values=0.0,
        deform_ratio=1.0,
        extra_extractor=False,
        with_cp=False,
    ):
        super().__init__()
        self.extractor = Extractor(
            dim=dim,
            n_levels=1,
            num_heads=num_heads,
            n_points=n_points,
            norm_layer=norm_layer,
            deform_ratio=deform_ratio,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            drop=drop,
            drop_path=drop_path,
            with_cp=with_cp,
        )
        if extra_extractor:
            self.extra_extractors = nn.Sequential(
                *[
                    Extractor(
                        dim=dim,
                        num_heads=num_heads,
                        n_points=n_points,
                        norm_layer=norm_layer,
                        with_cffn=with_cffn,
                        cffn_ratio=cffn_ratio,
                        deform_ratio=deform_ratio,
                        drop=drop,
                        drop_path=drop_path,
                        with_cp=with_cp,
                    )
                    for _ in range(2)
                ]
            )
        else:
            self.extra_extractors = None

    def forward(self, x, c, cls, deform_inputs1, deform_inputs2, H_c, W_c, H_toks, W_toks):
        c = self.extractor(
            query=c,
            reference_points=deform_inputs2[0],
            feat=x,
            spatial_shapes=deform_inputs2[1],
            level_start_index=deform_inputs2[2],
            H=H_c,
            W=W_c,
        )
        if self.extra_extractors is not None:
            for extractor in self.extra_extractors:
                c = extractor(
                    query=c,
                    reference_points=deform_inputs2[0],
                    feat=x,
                    spatial_shapes=deform_inputs2[1],
                    level_start_index=deform_inputs2[2],
                    H=H_c,
                    W=W_c,
                )
        return (x, c, cls)


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class SpatialPriorModule(nn.Module):

    def __init__(self, inplanes=64, embed_dim=384, with_cp=False):
        super().__init__()
        self.with_cp = with_cp
        self.stem = nn.Sequential(
            *[
                nn.Conv2d(3, inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.Conv2d(inplanes, inplanes, kernel_size=3, stride=1, padding=1, bias=False),
                nn.SyncBatchNorm(inplanes),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            ]
        )
        self.conv2 = nn.Sequential(
            *[
                nn.Conv2d(inplanes, 2 * inplanes, kernel_size=3, stride=2, padding=1, bias=False),
                nn.SyncBatchNorm(2 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv3 = nn.Sequential(
            *[
                nn.Conv2d(
                    2 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False
                ),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.conv4 = nn.Sequential(
            *[
                nn.Conv2d(
                    4 * inplanes, 4 * inplanes, kernel_size=3, stride=2, padding=1, bias=False
                ),
                nn.SyncBatchNorm(4 * inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        self.fc1 = nn.Conv2d(inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc2 = nn.Conv2d(2 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc3 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)
        self.fc4 = nn.Conv2d(4 * inplanes, embed_dim, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):

        def _inner_forward(x):
            c1 = self.stem(x)
            c2 = self.conv2(c1)
            c3 = self.conv3(c2)
            c4 = self.conv4(c3)
            c1 = self.fc1(c1)
            c2 = self.fc2(c2)
            c3 = self.fc3(c3)
            c4 = self.fc4(c4)
            bs, dim, _, _ = c1.shape
            c2 = c2.view(bs, dim, -1).transpose(1, 2)
            c3 = c3.view(bs, dim, -1).transpose(1, 2)
            c4 = c4.view(bs, dim, -1).transpose(1, 2)
            return (c1, c2, c3, c4)

        if self.with_cp and x.requires_grad:
            outs = cp.checkpoint(_inner_forward, x)
        else:
            outs = _inner_forward(x)
        return outs


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


def get_reference_points(spatial_shapes, device):
    reference_points_list = []
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
            torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
        )
        ref_y = ref_y.reshape(-1)[None] / H_
        ref_x = ref_x.reshape(-1)[None] / W_
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None]
    return reference_points


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


def deform_inputs(x, patch_size):
    bs, c, h, w = x.shape
    spatial_shapes = torch.as_tensor(
        [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)],
        dtype=torch.long,
        device=x.device,
    )
    level_start_index = torch.cat(
        (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
    )
    reference_points = get_reference_points([(h // patch_size, w // patch_size)], x.device)
    deform_inputs1 = [reference_points, spatial_shapes, level_start_index]
    spatial_shapes = torch.as_tensor(
        [(h // patch_size, w // patch_size)], dtype=torch.long, device=x.device
    )
    level_start_index = torch.cat(
        (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
    )
    reference_points = get_reference_points(
        [(h // 8, w // 8), (h // 16, w // 16), (h // 32, w // 32)], x.device
    )
    deform_inputs2 = [reference_points, spatial_shapes, level_start_index]
    return (deform_inputs1, deform_inputs2)


# ============================================================================
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter
# ============================================================================


class DINOv3_Adapter(nn.Module):

    def __init__(
        self,
        backbone,
        interaction_indexes=[9, 19, 29, 39],
        pretrain_size=512,
        conv_inplane=64,
        n_points=4,
        deform_num_heads=16,
        drop_path_rate=0.3,
        init_values=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        deform_ratio=0.5,
        add_vit_feature=True,
        use_extra_extractor=True,
        with_cp=True,
    ):
        super(DINOv3_Adapter, self).__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.pretrain_size = (pretrain_size, pretrain_size)
        self.interaction_indexes = interaction_indexes
        self.add_vit_feature = add_vit_feature
        embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_size
        print("embed dim", embed_dim)
        print("interaction_indexes", self.interaction_indexes)
        print("patch_size", self.patch_size)
        block_fn = InteractionBlockWithCls
        self.level_embed = nn.Parameter(torch.zeros(3, embed_dim))
        self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=embed_dim, with_cp=False)
        self.interactions = nn.Sequential(
            *[
                block_fn(
                    dim=embed_dim,
                    num_heads=deform_num_heads,
                    n_points=n_points,
                    init_values=init_values,
                    drop_path=drop_path_rate,
                    norm_layer=partial(nn.LayerNorm, eps=1e-06),
                    with_cffn=with_cffn,
                    cffn_ratio=cffn_ratio,
                    deform_ratio=deform_ratio,
                    extra_extractor=(True if i == len(self.interaction_indexes) - 1 else False)
                    and use_extra_extractor,
                    with_cp=with_cp,
                )
                for i in range(len(self.interaction_indexes))
            ]
        )
        self.up = nn.ConvTranspose2d(embed_dim, embed_dim, 2, 2)
        self.norm1 = nn.SyncBatchNorm(embed_dim)
        self.norm2 = nn.SyncBatchNorm(embed_dim)
        self.norm3 = nn.SyncBatchNorm(embed_dim)
        self.norm4 = nn.SyncBatchNorm(embed_dim)
        self.up.apply(self._init_weights)
        self.spm.apply(self._init_weights)
        self.interactions.apply(self._init_weights)
        self.apply(self._init_deform_weights)
        torch.nn.init.normal_(self.level_embed)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm) or isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def _get_pos_embed(self, pos_embed, H, W):
        pos_embed = pos_embed.reshape(
            1,
            self.pretrain_size[0] // self.patch_size,
            self.pretrain_size[1] // self.patch_size,
            -1,
        ).permute(0, 3, 1, 2)
        pos_embed = (
            F.interpolate(pos_embed, size=(H, W), mode="bicubic", align_corners=False)
            .reshape(1, -1, H * W)
            .permute(0, 2, 1)
        )
        return pos_embed

    def _init_deform_weights(self, m):
        if isinstance(m, MSDeformAttn):
            m._reset_parameters()

    def _add_level_embed(self, c2, c3, c4):
        c2 = c2 + self.level_embed[0]
        c3 = c3 + self.level_embed[1]
        c4 = c4 + self.level_embed[2]
        return (c2, c3, c4)

    def forward(self, x):
        deform_inputs1, deform_inputs2 = deform_inputs(x, self.patch_size)
        c1, c2, c3, c4 = self.spm(x)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        c = torch.cat([c2, c3, c4], dim=1)
        H_c, W_c = (x.shape[2] // 16, x.shape[3] // 16)
        H_toks, W_toks = (x.shape[2] // self.patch_size, x.shape[3] // self.patch_size)
        bs, C, h, w = x.shape
        with torch.autocast("cuda", torch.bfloat16):
            with torch.no_grad():
                all_layers = self.backbone.get_intermediate_layers(
                    x, n=self.interaction_indexes, return_class_token=True
                )
        x_for_shape, _ = all_layers[0]
        bs, _, dim = x_for_shape.shape
        del x_for_shape
        cls, x = (x[:, :1], x[:, 5:])
        outs = list()
        for i, layer in enumerate(self.interactions):
            x, cls = all_layers[i]
            _, c, _ = layer(x, c, cls, deform_inputs1, deform_inputs2, H_c, W_c, H_toks, W_toks)
            outs.append(x.transpose(1, 2).view(bs, dim, H_toks, W_toks).contiguous())
        c2 = c[:, 0 : c2.size(1), :]
        c3 = c[:, c2.size(1) : c2.size(1) + c3.size(1), :]
        c4 = c[:, c2.size(1) + c3.size(1) :, :]
        c2 = c2.transpose(1, 2).view(bs, dim, H_c * 2, W_c * 2).contiguous()
        c3 = c3.transpose(1, 2).view(bs, dim, H_c, W_c).contiguous()
        c4 = c4.transpose(1, 2).view(bs, dim, H_c // 2, W_c // 2).contiguous()
        c1 = self.up(c2) + c1
        if self.add_vit_feature:
            x1, x2, x3, x4 = outs
            x1 = F.interpolate(x1, size=(4 * H_c, 4 * W_c), mode="bilinear", align_corners=False)
            x2 = F.interpolate(x2, size=(2 * H_c, 2 * W_c), mode="bilinear", align_corners=False)
            x3 = F.interpolate(x3, size=(1 * H_c, 1 * W_c), mode="bilinear", align_corners=False)
            x4 = F.interpolate(x4, size=(H_c // 2, W_c // 2), mode="bilinear", align_corners=False)
            c1, c2, c3, c4 = (c1 + x1, c2 + x2, c3 + x3, c4 + x4)
        f1 = self.norm1(c1)
        f2 = self.norm2(c2)
        f3 = self.norm3(c3)
        f4 = self.norm4(c4)
        return {"1": f1, "2": f2, "3": f3, "4": f4}


# ============================================================================
# Source: aic_dual_m2f.models.deformable_attention
# ============================================================================


def differentiable_ms_deform_attn_core(
    value: Tensor,
    value_spatial_shapes: Tensor,
    sampling_locations: Tensor,
    attention_weights: Tensor,
) -> Tensor:
    """Official PyTorch MSDeformAttn math without a custom backward barrier."""
    batch, _, num_heads, channels_per_head = value.shape
    _, query_length, _, num_levels, num_points, _ = sampling_locations.shape
    split_sizes = [int(height * width) for height, width in value_spatial_shapes.tolist()]
    value_list = value.split(split_sizes, dim=1)
    sampling_grids = sampling_locations.mul(2.0).sub(1.0)
    sampled_per_level = []
    for level, (height_tensor, width_tensor) in enumerate(value_spatial_shapes):
        height = int(height_tensor.item())
        width = int(width_tensor.item())
        level_value = (
            value_list[level]
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch * num_heads, channels_per_head, height, width)
        )
        level_grid = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampled_per_level.append(
            F.grid_sample(
                level_value, level_grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )
        )
    weights = attention_weights.transpose(1, 2).reshape(
        batch * num_heads, 1, query_length, num_levels * num_points
    )
    output = (
        (torch.stack(sampled_per_level, dim=-2).flatten(-2) * weights)
        .sum(-1)
        .view(batch, num_heads * channels_per_head, query_length)
    )
    return output.transpose(1, 2).contiguous()


# ============================================================================
# Source: aic_dual_m2f.models.deformable_attention
# ============================================================================


def differentiable_ms_deform_forward(
    self: nn.Module,
    query: Tensor,
    reference_points: Tensor,
    input_flatten: Tensor,
    input_spatial_shapes: Tensor,
    input_level_start_index: Tensor,
    input_padding_mask: Tensor | None = None,
) -> Tensor:
    del input_level_start_index
    batch, input_length, _ = input_flatten.shape
    if int((input_spatial_shapes[:, 0] * input_spatial_shapes[:, 1]).sum()) != input_length:
        raise ValueError("Flattened input length does not match spatial shapes")
    value = self.value_proj(input_flatten)
    if input_padding_mask is not None:
        value = value.masked_fill(input_padding_mask[..., None], 0.0)
    value = value.view(
        batch, input_length, self.n_heads, int(self.ratio * self.d_model) // self.n_heads
    )
    sampling_offsets = self.sampling_offsets(query).view(
        batch, query.shape[1], self.n_heads, self.n_levels, self.n_points, 2
    )
    attention_weights = self.attention_weights(query).view(
        batch, query.shape[1], self.n_heads, self.n_levels * self.n_points
    )
    attention_weights = attention_weights.softmax(-1).view(
        batch, query.shape[1], self.n_heads, self.n_levels, self.n_points
    )
    if reference_points.shape[-1] == 2:
        normalizer = torch.stack(
            (input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]), dim=-1
        )
        sampling_locations = (
            reference_points[:, :, None, :, None, :]
            + sampling_offsets / normalizer[None, None, None, :, None, :]
        )
    elif reference_points.shape[-1] == 4:
        sampling_locations = (
            reference_points[:, :, None, :, None, :2]
            + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
        )
    else:
        raise ValueError("reference_points must end in two coordinates or four box values")
    output = differentiable_ms_deform_attn_core(
        value, input_spatial_shapes, sampling_locations, attention_weights
    )
    return self.output_proj(output)


# ============================================================================
# Source: aic_dual_m2f.models.deformable_attention
# ============================================================================


def patch_ms_deform_attn_modules(root: nn.Module) -> int:
    patched = 0
    for module in root.modules():
        if isinstance(module, MSDeformAttn):
            module.forward = types.MethodType(differentiable_ms_deform_forward, module)
            patched += 1
    if patched == 0:
        raise RuntimeError("No MSDeformAttn modules were found to patch")
    return patched


# ============================================================================
# Source: aic_dual_m2f.models.adapter
# ============================================================================


def _reference_points(spatial_shapes: list[tuple[int, int]], device: torch.device) -> Tensor:
    levels = []
    for height, width in spatial_shapes:
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, height - 0.5, height, dtype=torch.float32, device=device),
            torch.linspace(0.5, width - 0.5, width, dtype=torch.float32, device=device),
            indexing="ij",
        )
        levels.append(
            torch.stack((ref_x.reshape(-1)[None] / width, ref_y.reshape(-1)[None] / height), dim=-1)
        )
    return torch.cat(levels, dim=1)[:, :, None]


# ============================================================================
# Source: aic_dual_m2f.models.adapter
# ============================================================================


def _deform_inputs(images: Tensor, patch_size: int):
    height, width = images.shape[-2:]
    spatial_shapes = torch.as_tensor(
        [(height // 8, width // 8), (height // 16, width // 16), (height // 32, width // 32)],
        dtype=torch.long,
        device=images.device,
    )
    starts = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
    first = [
        _reference_points([(height // patch_size, width // patch_size)], images.device),
        spatial_shapes,
        starts,
    ]
    patch_shapes = torch.as_tensor(
        [(height // patch_size, width // patch_size)], dtype=torch.long, device=images.device
    )
    patch_starts = torch.cat((patch_shapes.new_zeros((1,)), patch_shapes.prod(1).cumsum(0)[:-1]))
    second = [
        _reference_points(
            [(height // 8, width // 8), (height // 16, width // 16), (height // 32, width // 32)],
            images.device,
        ),
        patch_shapes,
        patch_starts,
    ]
    return (first, second)


# ============================================================================
# Source: aic_dual_m2f.models.block_fusion
# ============================================================================


class AdjacentBlockFusion(nn.Module):
    """Reduce neighbouring frozen ViT outputs to four trainable depth mixtures."""

    def __init__(self, groups: list[list[int]], centers: list[int], depth: int = 24) -> None:
        super().__init__()
        if len(groups) != 4 or len(centers) != 4:
            raise ValueError("Four block groups and four anchor indices are required")
        if any(
            (
                len(group) != 3 or sorted(set(group)) != group or center not in group
                for group, center in zip(groups, centers, strict=True)
            )
        ):
            raise ValueError(
                "Each group must contain three ordered distinct blocks including its anchor"
            )
        indices = sorted({i for group in groups for i in group})
        if any((i < 0 or i >= depth for i in indices)):
            raise ValueError("Block index is outside the ViT depth")
        self.groups = tuple((tuple(group) for group in groups))
        self.indices = tuple(indices)
        self.positions = tuple((tuple((indices.index(i) for i in group)) for group in groups))
        probabilities = [
            [0.9 if i == center else 0.05 for i in group]
            for group, center in zip(groups, centers, strict=True)
        ]
        self.logits = nn.Parameter(
            torch.tensor([[math.log(p) for p in row] for row in probabilities])
        )

    def forward(
        self, features: tuple[tuple[Tensor, Tensor], ...]
    ) -> tuple[tuple[Tensor, Tensor], ...]:
        if len(features) != len(self.indices):
            raise ValueError("Expected one output for every requested DINO block")
        results = []
        weights = self.logits.softmax(dim=-1)
        for stage, positions in enumerate(self.positions):
            patch = torch.stack([features[i][0] for i in positions], dim=0)
            cls = torch.stack([features[i][1] for i in positions], dim=0)
            weight = weights[stage]
            fused_patch = (patch * weight.to(patch.dtype).view(3, 1, 1, 1)).sum(dim=0)
            fused_cls = (cls * weight.to(cls.dtype).view(3, 1, 1)).sum(dim=0)
            results.append((fused_patch, fused_cls))
        return tuple(results)


# ============================================================================
# Source: aic_dual_m2f.models.adapter
# ============================================================================


def _sync_batchnorm_to_batchnorm(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SyncBatchNorm):
            replacement = nn.BatchNorm2d(
                child.num_features,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )
            if child.affine:
                replacement.weight.data.copy_(child.weight.data)
                replacement.bias.data.copy_(child.bias.data)
            if child.track_running_stats:
                replacement.running_mean.data.copy_(child.running_mean.data)
                replacement.running_var.data.copy_(child.running_var.data)
                replacement.num_batches_tracked.data.copy_(child.num_batches_tracked.data)
            setattr(module, name, replacement)
        else:
            _sync_batchnorm_to_batchnorm(child)
    return module


# ============================================================================
# Source: aic_dual_m2f.models.adapter
# ============================================================================


class TrainableDINOv3Adapter(DINOv3_Adapter):
    """Hash-pinned official adapter with safe mode and differentiable attention."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        convert_sync_batchnorm: bool = True,
        block_fusion_groups: list[list[int]] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(backbone, **kwargs)
        self.block_fusion = (
            AdjacentBlockFusion(
                block_fusion_groups, list(self.interaction_indexes), depth=len(backbone.blocks)
            )
            if block_fusion_groups is not None
            else None
        )
        self.deformable_modules_patched = patch_ms_deform_attn_modules(self)
        if convert_sync_batchnorm:
            _sync_batchnorm_to_batchnorm(self)
        self.backbone.requires_grad_(True)
        pass

    def train(self, mode: bool = True):
        super().train(mode)
        pass
        return self

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        deform_inputs1, deform_inputs2 = _deform_inputs(images, self.patch_size)
        c1, c2, c3, c4 = self.spm(images)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        combined = torch.cat((c2, c3, c4), dim=1)
        patch_height = images.shape[2] // self.patch_size
        patch_width = images.shape[3] // self.patch_size
        batch = images.shape[0]
        autocast_context = nullcontext()
        with autocast_context:
            with nullcontext():
                all_layers = self.backbone.get_intermediate_layers(
                    images,
                    n=(
                        self.block_fusion.indices
                        if self.block_fusion is not None
                        else self.interaction_indexes
                    ),
                    return_class_token=True,
                )
        if self.block_fusion is not None:
            all_layers = self.block_fusion(all_layers)
        if len(all_layers) != len(self.interactions):
            raise RuntimeError(
                "Backbone intermediate layer count does not match adapter interactions"
            )
        embed_dim = all_layers[0][0].shape[-1]
        outputs = []
        for index, interaction in enumerate(self.interactions):
            tokens, class_token = all_layers[index]
            _, combined, _ = interaction(
                tokens,
                combined,
                class_token,
                deform_inputs1,
                deform_inputs2,
                patch_height,
                patch_width,
                patch_height,
                patch_width,
            )
            outputs.append(
                tokens.transpose(1, 2)
                .reshape(batch, embed_dim, patch_height, patch_width)
                .contiguous()
            )
        c2_length, c3_length = (c2.shape[1], c3.shape[1])
        c2 = combined[:, :c2_length]
        c3 = combined[:, c2_length : c2_length + c3_length]
        c4 = combined[:, c2_length + c3_length :]
        c2 = c2.transpose(1, 2).reshape(batch, embed_dim, patch_height * 2, patch_width * 2)
        c3 = c3.transpose(1, 2).reshape(batch, embed_dim, patch_height, patch_width)
        c4 = c4.transpose(1, 2).reshape(batch, embed_dim, patch_height // 2, patch_width // 2)
        c1 = self.up(c2) + c1
        if self.add_vit_feature:
            sizes = (
                (patch_height * 4, patch_width * 4),
                (patch_height * 2, patch_width * 2),
                (patch_height, patch_width),
                (patch_height // 2, patch_width // 2),
            )
            resized = [
                F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                for feature, size in zip(outputs, sizes, strict=True)
            ]
            c1, c2, c3, c4 = (c1 + resized[0], c2 + resized[1], c3 + resized[2], c4 + resized[3])
        return {"1": self.norm1(c1), "2": self.norm2(c2), "3": self.norm3(c3), "4": self.norm4(c4)}


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.transformer
# ============================================================================


def transformer__get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.pixel_decoder
# ============================================================================


class MSDeformAttnTransformerEncoderLayer(nn.Module):

    def __init__(
        self,
        d_model=256,
        d_ffn=1024,
        dropout=0.1,
        activation="relu",
        n_levels=4,
        n_heads=8,
        n_points=4,
    ):
        super().__init__()
        self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = transformer__get_activation_fn(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(
        self, src, pos, reference_points, spatial_shapes, level_start_index, padding_mask=None
    ):
        src2 = self.self_attn(
            self.with_pos_embed(src, pos),
            reference_points,
            src,
            spatial_shapes,
            level_start_index,
            padding_mask,
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src = self.forward_ffn(src)
        return src


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.transformer
# ============================================================================


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.pixel_decoder
# ============================================================================


class MSDeformAttnTransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device),
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(
        self, src, spatial_shapes, level_start_index, valid_ratios, pos=None, padding_mask=None
    ):
        output = src
        reference_points = self.get_reference_points(
            spatial_shapes, valid_ratios, device=src.device
        )
        for _, layer in enumerate(self.layers):
            output = layer(
                output, pos, reference_points, spatial_shapes, level_start_index, padding_mask
            )
        return output


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.pixel_decoder
# ============================================================================


class MSDeformAttnTransformerEncoderOnly(nn.Module):

    def __init__(
        self,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        dim_feedforward=1024,
        dropout=0.1,
        activation="relu",
        num_feature_levels=4,
        enc_n_points=4,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        encoder_layer = MSDeformAttnTransformerEncoderLayer(
            d_model, dim_feedforward, dropout, activation, num_feature_levels, nhead, enc_n_points
        )
        self.encoder = MSDeformAttnTransformerEncoder(encoder_layer, num_encoder_layers)
        self.level_encoding = nn.Parameter(torch.Tensor(num_feature_levels, d_model))
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m._reset_parameters()
        normal_(self.level_encoding)

    def get_valid_ratio(self, mask):
        _, H, W = mask.shape
        valid_H = torch.sum(~mask[:, :, 0], 1)
        valid_W = torch.sum(~mask[:, 0, :], 1)
        valid_ratio_h = valid_H.float() / H
        valid_ratio_w = valid_W.float() / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    def forward(self, srcs, pos_embeds):
        masks = [
            torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool)
            for x in srcs
        ]
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            lvl_pos_embed = pos_embed + self.level_encoding[lvl].view(1, 1, -1)
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(
            spatial_shapes, dtype=torch.long, device=src_flatten.device
        )
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        valid_ratios = torch.stack([self.get_valid_ratio(m) for m in masks], 1)
        memory = self.encoder(
            src_flatten,
            spatial_shapes,
            level_start_index,
            valid_ratios,
            lvl_pos_embed_flatten,
            mask_flatten,
        )
        return (memory, spatial_shapes, level_start_index)


# ============================================================================
# Source: dinov3.eval.segmentation.models.utils.position_encoding
# ============================================================================


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.zeros((x.size(0), x.size(2), x.size(3)), device=x.device, dtype=torch.bool)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-06
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack(
            (pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos_y = torch.stack(
            (pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4
        ).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

    def __repr__(self, _repr_indent=4):
        head = "Positional encoding " + self.__class__.__name__
        body = [
            "num_pos_feats: {}".format(self.num_pos_feats),
            "temperature: {}".format(self.temperature),
            "normalize: {}".format(self.normalize),
            "scale: {}".format(self.scale),
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)


# ============================================================================
# Source: aic_dual_m2f.models.pixel_decoder
# ============================================================================


class CorrectedMSDeformAttnPixelDecoder(nn.Module):
    """Three-level deformable encoder plus one stride-4 FPN fusion branch."""

    def __init__(
        self,
        *,
        input_channels: int,
        conv_dim: int,
        mask_dim: int,
        encoder_layers: int,
        attention_heads: int,
        ffn_dim: int,
        dropout: float,
        common_stride: int,
    ) -> None:
        super().__init__()
        if common_stride != 4:
            raise ValueError("Baseline v1 requires common_stride=4")
        self.in_features = ["1", "2", "3", "4"]
        self.feature_strides = [4, 8, 16, 32]
        self.transformer_in_features = ["2", "3", "4"]
        self.transformer_feature_strides = [8, 16, 32]
        self.transformer_num_feature_levels = 3
        self.maskformer_num_feature_levels = 3
        self.common_stride = common_stride
        self.input_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(input_channels, conv_dim, kernel_size=1), nn.GroupNorm(32, conv_dim)
                )
                for _ in range(self.transformer_num_feature_levels)
            ]
        )
        self.encoder = MSDeformAttnTransformerEncoderOnly(
            d_model=conv_dim,
            dropout=dropout,
            nhead=attention_heads,
            dim_feedforward=ffn_dim,
            num_encoder_layers=encoder_layers,
            num_feature_levels=self.transformer_num_feature_levels,
        )
        self.pe_layer = PositionEmbeddingSine(conv_dim // 2, normalize=True)
        self.lateral_stride4 = nn.Sequential(
            nn.Conv2d(input_channels, conv_dim, kernel_size=1), nn.GroupNorm(32, conv_dim)
        )
        self.output_stride4 = nn.Sequential(
            nn.Conv2d(conv_dim, conv_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, conv_dim),
            nn.ReLU(inplace=True),
        )
        self.mask_feature = nn.Conv2d(conv_dim, mask_dim, kernel_size=1)
        self._reset_parameters()
        self.deformable_modules_patched = patch_ms_deform_attn_modules(self.encoder)

    def _reset_parameters(self) -> None:
        for module in (*self.input_convs, self.lateral_stride4, self.output_stride4):
            for child in module.modules():
                if isinstance(child, nn.Conv2d):
                    nn.init.xavier_uniform_(child.weight)
                    if child.bias is not None:
                        nn.init.zeros_(child.bias)
        nn.init.xavier_uniform_(self.mask_feature.weight)
        if self.mask_feature.bias is not None:
            nn.init.zeros_(self.mask_feature.bias)

    def forward_features(
        self, features: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor, list[Tensor]]:
        missing = [name for name in self.in_features if name not in features]
        if missing:
            raise KeyError(f"Missing adapter feature levels: {missing}")
        sources = []
        positions = []
        for index, name in enumerate(reversed(self.transformer_in_features)):
            feature = features[name].float()
            sources.append(self.input_convs[index](feature))
            positions.append(self.pe_layer(feature))
        encoded, spatial_shapes, level_start_index = self.encoder(sources, positions)
        split_sizes = []
        for level in range(self.transformer_num_feature_levels):
            if level + 1 < self.transformer_num_feature_levels:
                split_sizes.append(
                    int((level_start_index[level + 1] - level_start_index[level]).item())
                )
            else:
                split_sizes.append(int(encoded.shape[1] - level_start_index[level].item()))
        chunks = torch.split(encoded, split_sizes, dim=1)
        batch = encoded.shape[0]
        multi_scale = [
            chunk.transpose(1, 2)
            .reshape(batch, -1, int(spatial_shapes[index, 0]), int(spatial_shapes[index, 1]))
            .contiguous()
            for index, chunk in enumerate(chunks)
        ]
        stride4 = self.lateral_stride4(features["1"].float())
        stride4 = stride4 + F.interpolate(
            multi_scale[-1], size=stride4.shape[-2:], mode="bilinear", align_corners=False
        )
        stride4 = self.output_stride4(stride4)
        return (self.mask_feature(stride4), multi_scale[0], multi_scale)


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class MLP(nn.Module):
    """Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            (nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


def mask2former_transformer_decoder__get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class SelfAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = mask2former_transformer_decoder__get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(
            q, k, value=tgt2, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        tgt_mask: Optional[Tensor] = None,
        tgt_key_padding_mask: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(tgt, tgt_mask, tgt_key_padding_mask, query_pos)
        return self.forward_post(tgt, tgt_mask, tgt_key_padding_mask, query_pos)


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class CrossAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = mask2former_transformer_decoder__get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        tgt2 = self.norm(tgt)
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt2, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
        )[0]
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(
        self,
        tgt,
        memory,
        memory_mask: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
        query_pos: Optional[Tensor] = None,
    ):
        if self.normalize_before:
            return self.forward_pre(
                tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos
            )
        return self.forward_post(tgt, memory, memory_mask, memory_key_padding_mask, pos, query_pos)


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class FFNLayer(nn.Module):

    def __init__(
        self, d_model, dim_feedforward=2048, dropout=0.0, activation="relu", normalize_before=False
    ):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.activation = mask2former_transformer_decoder__get_activation_fn(activation)
        self.normalize_before = normalize_before
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt):
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm(tgt)
        return tgt

    def forward_pre(self, tgt):
        tgt2 = self.norm(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout(tgt2)
        return tgt

    def forward(self, tgt):
        if self.normalize_before:
            return self.forward_pre(tgt)
        return self.forward_post(tgt)


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


def c2_xavier_fill(module: nn.Module) -> None:
    """
    Initialize `module.weight` using the "XavierFill" implemented in Caffe2.
    Also initializes `module.bias` to 0.

    Args:
        module (torch.nn.Module): module to initialize.
    """
    nn.init.kaiming_uniform_(module.weight, a=1)
    if module.bias is not None:
        nn.init.constant_(module.bias, 0)


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class Conv2d(torch.nn.Conv2d):
    """
    A wrapper around :class:`torch.nn.Conv2d` to support empty inputs and more features.
    """

    def __init__(self, *args, **kwargs):
        """
        Extra keyword arguments supported in addition to those in `torch.nn.Conv2d`:

        Args:
            norm (nn.Module, optional): a normalization layer
            activation (callable(Tensor) -> Tensor): a callable activation function

        It assumes that norm layer is used before activation.
        """
        norm = kwargs.pop("norm", None)
        activation = kwargs.pop("activation", None)
        super().__init__(*args, **kwargs)
        self.norm = norm
        self.activation = activation

    def forward(self, x):
        x = F.conv2d(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )
        if self.norm is not None:
            x = self.norm(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


# ============================================================================
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder
# ============================================================================


class MultiScaleMaskedTransformerDecoder(nn.Module):

    def __init__(
        self,
        in_channels,
        mask_classification=True,
        *,
        num_classes: int,
        hidden_dim: int,
        num_queries: int,
        nheads: int,
        dim_feedforward: int,
        dec_layers: int,
        pre_norm: bool,
        mask_dim: int,
        enforce_input_project: bool,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            in_channels: channels of the input features
            mask_classification: whether to add mask classifier or not
            num_classes: number of classes
            hidden_dim: Transformer feature dimension
            num_queries: number of queries
            nheads: number of heads
            dim_feedforward: feature dimension in feedforward network
            enc_layers: number of Transformer encoder layers
            dec_layers: number of Transformer decoder layers
            pre_norm: whether to use pre-LayerNorm or not
            mask_dim: mask feature dimension
            enforce_input_project: add input project 1x1 conv even if input
                channels and hidden dim is identical
        """
        super().__init__()
        assert mask_classification, "Only support mask classification model"
        self.mask_classification = mask_classification
        N_steps = hidden_dim // 2
        self.pe_layer = PositionEmbeddingSine(N_steps, normalize=True)
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(
                    d_model=hidden_dim, nhead=nheads, dropout=0.0, normalize_before=pre_norm
                )
            )
            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(
                    d_model=hidden_dim, nhead=nheads, dropout=0.0, normalize_before=pre_norm
                )
            )
            self.transformer_ffn_layers.append(
                FFNLayer(
                    d_model=hidden_dim,
                    dim_feedforward=dim_feedforward,
                    dropout=0.0,
                    normalize_before=pre_norm,
                )
            )
        self.post_norm = nn.LayerNorm(hidden_dim)
        self.num_queries = num_queries
        self.query_feat = nn.Embedding(num_queries, hidden_dim)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.num_feature_levels = 3
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)
        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim or enforce_input_project:
                self.input_proj.append(Conv2d(in_channels, hidden_dim, kernel_size=1))
                c2_xavier_fill(self.input_proj[-1])
            else:
                self.input_proj.append(nn.Sequential())
        if self.mask_classification:
            self.class_embed = nn.Linear(hidden_dim, num_classes + 1)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)

    def forward(self, x, mask_features, mask=None):
        assert len(x) == self.num_feature_levels
        src = []
        pos = []
        size_list = []
        del mask
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos.append(self.pe_layer(x[i], None).flatten(2))
            src.append(
                self.input_proj[i](x[i]).flatten(2) + self.level_embed.weight[i][None, :, None]
            )
            pos[-1] = pos[-1].permute(2, 0, 1)
            src[-1] = src[-1].permute(2, 0, 1)
        _, bs, _ = src[0].shape
        query_embed = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        output = self.query_feat.weight.unsqueeze(1).repeat(1, bs, 1)
        predictions_class = []
        predictions_mask = []
        outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
            output, mask_features, attn_mask_target_size=size_list[0]
        )
        predictions_class.append(outputs_class)
        predictions_mask.append(outputs_mask)
        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            output = self.transformer_cross_attention_layers[i](
                output,
                src[level_index],
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos[level_index],
                query_pos=query_embed,
            )
            output = self.transformer_self_attention_layers[i](
                output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=query_embed
            )
            output = self.transformer_ffn_layers[i](output)
            outputs_class, outputs_mask, attn_mask = self.forward_prediction_heads(
                output,
                mask_features,
                attn_mask_target_size=size_list[(i + 1) % self.num_feature_levels],
            )
            predictions_class.append(outputs_class)
            predictions_mask.append(outputs_mask)
        assert len(predictions_class) == self.num_layers + 1
        out = {
            "pred_logits": predictions_class[-1],
            "pred_masks": predictions_mask[-1],
            "aux_outputs": self._set_aux_loss(
                predictions_class if self.mask_classification else None, predictions_mask
            ),
        }
        return out

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        decoder_output = self.post_norm(output)
        decoder_output = decoder_output.transpose(0, 1)
        outputs_class = self.class_embed(decoder_output)
        mask_embed = self.mask_embed(decoder_output)
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        attn_mask = F.interpolate(
            outputs_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False
        )
        attn_mask = (
            attn_mask.sigmoid()
            .flatten(2)
            .unsqueeze(1)
            .repeat(1, self.num_heads, 1, 1)
            .flatten(0, 1)
            < 0.5
        ).bool()
        attn_mask = attn_mask.detach()
        return (outputs_class, outputs_mask, attn_mask)

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        if self.mask_classification:
            return [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class[:-1], outputs_seg_masks[:-1])
            ]
        else:
            return [{"pred_masks": b} for b in outputs_seg_masks[:-1]]


# ============================================================================
# Source: aic_dual_m2f.models.mask2former
# ============================================================================


class TrainableMask2FormerHead(nn.Module):

    def __init__(
        self,
        *,
        input_channels: int,
        num_classes: int,
        hidden_dim: int,
        mask_dim: int,
        conv_dim: int,
        pixel_decoder_encoder_layers: int,
        pixel_decoder_attention_heads: int,
        pixel_decoder_ffn_dim: int,
        transformer_decoder_layers: int,
        transformer_decoder_attention_heads: int,
        transformer_decoder_ffn_dim: int,
        num_queries: int,
        dropout: float,
        common_stride: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.pixel_decoder = CorrectedMSDeformAttnPixelDecoder(
            input_channels=input_channels,
            conv_dim=conv_dim,
            mask_dim=mask_dim,
            encoder_layers=pixel_decoder_encoder_layers,
            attention_heads=pixel_decoder_attention_heads,
            ffn_dim=pixel_decoder_ffn_dim,
            dropout=dropout,
            common_stride=common_stride,
        )
        self.predictor = MultiScaleMaskedTransformerDecoder(
            in_channels=conv_dim,
            mask_classification=True,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            nheads=transformer_decoder_attention_heads,
            dim_feedforward=transformer_decoder_ffn_dim,
            dec_layers=transformer_decoder_layers,
            pre_norm=False,
            mask_dim=mask_dim,
            enforce_input_project=conv_dim != hidden_dim,
        )

    def forward(self, features: Mapping[str, Tensor]) -> dict[str, object]:
        mask_features, _, multi_scale = self.pixel_decoder.forward_features(features)
        return self.predictor(multi_scale, mask_features, None)


# ============================================================================
# Source: aic_dual_m2f.models.frequency
# ============================================================================


class SpectralResidual(nn.Module):
    """Smooth, phase-preserving radial filtering on the stride-4 feature branch.

    All complex FFT operations run in float32. Positive real gains preserve
    spectral phase; reflection padding reduces (but cannot remove) wraparound.
    """

    def __init__(
        self,
        channels=256,
        bottleneck_channels=64,
        bands=8,
        gain_limit=0.5,
        init_gate=0.01,
        padding=8,
    ):
        super().__init__()
        if channels < 1 or bottleneck_channels < 1 or bands < 2:
            raise ValueError("Positive channels and at least two frequency bands required")
        if not 0 < gain_limit < 1 or not 0 < init_gate < 1 or padding < 0:
            raise ValueError("Invalid frequency gain, residual gate or padding")
        self.bands = int(bands)
        self.gain_limit = float(gain_limit)
        self.padding = int(padding)
        self.down = nn.Conv2d(channels, bottleneck_channels, 1, bias=False)
        self.up = nn.Conv2d(bottleneck_channels, channels, 1, bias=False)
        self.band_logits = nn.Parameter(torch.zeros(bottleneck_channels, bands))
        self.gate_logit = nn.Parameter(torch.tensor(math.atanh(init_gate), dtype=torch.float32))

    def frequency_gain(self, height: int, width: int, device: torch.device) -> Tensor:
        fy = torch.fft.fftfreq(height, device=device, dtype=torch.float32)
        fx = torch.fft.rfftfreq(width, device=device, dtype=torch.float32)
        radius = torch.sqrt(fy[:, None].square() + fx[None, :].square()) / math.sqrt(0.5)
        centers = torch.linspace(0.0, 1.0, self.bands, device=device, dtype=torch.float32)
        basis = torch.softmax(
            -0.5 * ((radius[None] - centers[:, None, None]) * (self.bands - 1)).square(), dim=0
        )
        response = torch.einsum("ck,khw->chw", self.band_logits.float(), basis)
        return 1.0 + self.gain_limit * response.tanh()

    def filter_features(self, features: Tensor) -> Tensor:
        with torch.autocast(device_type=features.device.type, enabled=False):
            spatial = features.float()
            height, width = spatial.shape[-2:]
            padding = self.padding
            if padding:
                if min(height, width) <= padding:
                    raise ValueError("Reflection padding exceeds feature size")
                spatial = F.pad(spatial, (padding, padding, padding, padding), mode="reflect")
            h, w = spatial.shape[-2:]
            spectrum = torch.fft.rfft2(spatial, norm="ortho")
            gain = self.frequency_gain(h, w, spatial.device)
            filtered = torch.fft.irfft2(spectrum * gain[None], s=(h, w), norm="ortho")
            if padding:
                filtered = filtered[:, :, padding : padding + height, padding : padding + width]
        return filtered

    def forward(self, features: Tensor) -> Tensor:
        reduced = F.gelu(self.down(features))
        filtered = self.filter_features(reduced)
        correction = self.up(filtered.to(reduced.dtype))
        return (features.float() + self.gate_logit.tanh() * correction.float()).to(features.dtype)

    @torch.no_grad()
    def diagnostics(self):
        return {
            "gate": float(self.gate_logit.tanh()),
            "band_logits": self.band_logits.detach().float().cpu().tolist(),
        }


# ============================================================================
# Source: aic_dual_m2f.models.fusion
# ============================================================================


def projection(in_channels, out_channels, kernel=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(32, out_channels),
        nn.GELU(),
    )


# ============================================================================
# Source: aic_dual_m2f.models.model
# ============================================================================


class SingleEncoderMask2Former(nn.Module):
    """Frozen DINO, trainable spatial adapter, projections and full decoder."""

    def __init__(self, dino_adapter, decoder, channels=256, fft=None):
        super().__init__()
        self.dino_adapter = dino_adapter
        self.projection = nn.ModuleDict(
            {str(i): projection(dino_adapter.backbone.embed_dim, channels) for i in range(1, 5)}
        )
        self.decoder = decoder
        self.spectral = None
        if fft and fft.get("enabled", False):
            self.spectral = SpectralResidual(
                channels=channels, **{k: v for k, v in fft.items() if k != "enabled"}
            )
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.feature_shapes = {}

    def train(self, mode=True):
        super().train(mode)
        self.dino_adapter.backbone.train(mode)
        return self

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or any((s % 32 for s in rgb.shape[-2:])):
            raise ValueError("Expected RGB [B,3,H,W] with H,W divisible by 32")
        features = self.dino_adapter((rgb - self.rgb_mean) / self.rgb_std)
        projected = {key: self.projection[key](value) for key, value in features.items()}
        if self.spectral is not None:
            projected["1"] = self.spectral(projected["1"])
        self.feature_shapes = {
            name: {key: list(value.shape) for key, value in group.items()}
            for name, group in [("dino", features), ("projected", projected)]
        }
        return self.decoder(projected)

    def assert_frozen(self):
        backbone = self.dino_adapter.backbone
        if any((p.requires_grad or p.grad is not None for p in backbone.parameters())):
            raise RuntimeError("DINO backbone is not frozen")
        if any((m.training for m in backbone.modules())):
            raise RuntimeError("DINO backbone is in training mode")


# ============================================================================
# Source: aic_dual_m2f.data.constants
# ============================================================================

CLASS_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Vegetation",
    "Agricultural",
    "Vehicle",
)


# ============================================================================
# Source: aic_dual_m2f.data.constants
# ============================================================================

NUM_CLASSES = len(CLASS_NAMES)


# ============================================================================
# Source: aic_dual_m2f.models.postprocess
# ============================================================================


def semantic_scores(
    pred_logits: Tensor,
    pred_masks: Tensor,
    *,
    output_size: tuple[int, int],
    query_chunk: int | None = None,
) -> Tensor:
    if pred_logits.ndim != 3 or pred_logits.shape[-1] != NUM_CLASSES + 1:
        raise ValueError(f"Expected pred_logits [B,Q,9], got {tuple(pred_logits.shape)}")
    if pred_masks.ndim != 4 or pred_masks.shape[:2] != pred_logits.shape[:2]:
        raise ValueError(
            f"Expected pred_masks [B,Q,H,W] aligned with logits, got {tuple(pred_masks.shape)}"
        )
    query_count = pred_logits.shape[1]
    chunk_size = query_count if query_chunk is None else int(query_chunk)
    if chunk_size <= 0:
        raise ValueError("query_chunk must be positive")
    class_prob = pred_logits.float().softmax(dim=-1)[..., :NUM_CLASSES]
    scores = torch.zeros(
        (pred_logits.shape[0], NUM_CLASSES, *output_size),
        dtype=torch.float32,
        device=pred_masks.device,
    )
    for start in range(0, query_count, chunk_size):
        stop = min(start + chunk_size, query_count)
        resized_logits = F.interpolate(
            pred_masks[:, start:stop].float(),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
        mask_prob = resized_logits.sigmoid()
        scores += torch.einsum("bqc,bqhw->bchw", class_prob[:, start:stop], mask_prob)
    return scores


# ============================================================================
# 推理入口：参数、模型恢复、图像读取和 PNG 输出
# ============================================================================


def build_inference_model(config):
    """Reconstruct the DINO-only architecture; full weights are loaded separately."""
    model_config = config["model"]
    if model_config.get("encoder") != "dino":
        raise ValueError("Expected model.encoder=dino in this experiment checkpoint")
    # Match the original ViT-L/16 architecture. No download or pretrained file read.
    source_weights = str(model_config.get("dino_weights", ""))
    variant = Weights.SAT493M if "eadcf0ff" in source_weights else Weights.LVD1689M
    backbone = dinov3_vitl16(pretrained=False, weights=variant)
    adapter = TrainableDINOv3Adapter(
        backbone,
        interaction_indexes=model_config["interaction_indexes"],
        pretrain_size=model_config["adapter_pretrain_size"],
        conv_inplane=model_config["adapter_conv_inplane"],
        deform_num_heads=model_config["adapter_deform_heads"],
        drop_path_rate=model_config["adapter_drop_path"],
        block_fusion_groups=model_config.get("block_fusion_groups"),
        with_cp=False,
        convert_sync_batchnorm=True,
    )
    decoder_keys = [
        "num_classes",
        "hidden_dim",
        "mask_dim",
        "conv_dim",
        "pixel_decoder_encoder_layers",
        "pixel_decoder_attention_heads",
        "pixel_decoder_ffn_dim",
        "transformer_decoder_layers",
        "transformer_decoder_attention_heads",
        "transformer_decoder_ffn_dim",
        "num_queries",
        "dropout",
        "common_stride",
    ]
    decoder = TrainableMask2FormerHead(
        input_channels=model_config["fusion_channels"],
        **{key: model_config[key] for key in decoder_keys},
    )
    model = SingleEncoderMask2Former(
        adapter, decoder, channels=model_config["fusion_channels"], fft=model_config.get("fft")
    )
    # Match common.build: all stochastic regularization was disabled in this run.
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.p = 0.0
        if isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.0
        for attribute in ("drop_prob", "sample_drop_ratio"):
            if hasattr(module, attribute):
                setattr(module, attribute, 0.0)
        if isinstance(module, RopePositionEmbedding):
            module.shift_coords = None
            module.jitter_coords = None
            module.rescale_coords = None
    return model.eval().requires_grad_(False)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="DINO-only segmentation: readable single-file inference"
    )
    parser.add_argument("--images", required=True, type=Path, help="Input image folder")
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="Trusted full experiment best.pth"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New output folder for PNG masks"
    )
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only infer this many images (e.g. 2 for a smoke check)",
    )
    parser.add_argument("--query-chunk", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_arguments()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("batch-size and limit must be positive")
    files = sorted(
        p
        for p in args.images.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"} and p.is_file()
    )
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise ValueError("No input images found")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Input filenames would produce duplicate PNG output names")
    if args.output.resolve() == args.images.resolve():
        raise ValueError("Output folder must differ from input folder")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Choose an empty output folder to preserve existing results")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; enable GPU or pass --device cpu")
    precision = args.precision
    if precision == "auto":
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("Use fp32 for CPU inference")
    torch.set_num_threads(4)
    started = time.perf_counter()
    # This checkpoint contains config and NumPy RNG state as well as tensors.
    # Only load a trusted experiment checkpoint with weights_only=False.
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != "aic_memorization_full_v1":
        raise ValueError("Expected aic_memorization_full_v1 checkpoint with complete model state")
    config = payload["config"]
    epoch = payload.get("epoch")
    query_chunk = args.query_chunk or config["evaluation"]["query_chunk"]
    if query_chunk < 1:
        raise ValueError("query-chunk must be positive")
    # Free optimizer buffers before allocating another full model.
    state = payload["model"]
    del payload
    gc.collect()
    model = build_inference_model(config)
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    model.to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.inference_mode():
        for start in range(0, len(files), args.batch_size):
            batch_files = files[start : start + args.batch_size]
            images = []
            for path in batch_files:
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                if rgb.shape != (1024, 1024, 3):
                    raise ValueError(
                        f"{path.name}: expected original 1024x1024 RGB image, got {rgb.shape}"
                    )
                images.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255))
            inputs = torch.stack(images).to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != "fp32"):
                result = model(inputs)
            scores = semantic_scores(
                result["pred_logits"],
                result["pred_masks"],
                output_size=(1024, 1024),
                query_chunk=query_chunk,
            )
            masks = scores.argmax(1).cpu().numpy().astype(np.uint8) + 1
            for path, mask in zip(batch_files, masks):
                Image.fromarray(mask).save(args.output / (path.stem + ".png"))
            del result, scores, inputs
            print(f"Predicted {start + len(batch_files)}/{len(files)}", flush=True)
    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "count": len(files),
        "seconds": time.perf_counter() - started,
        "precision": precision,
        "device": str(device),
        "class_ids": list(range(1, 9)),
    }
    # Keep the masks directory free of non-PNG files.
    report_path = args.output.parent / (args.output.name + "_report.json")
    if not report_path.exists():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
