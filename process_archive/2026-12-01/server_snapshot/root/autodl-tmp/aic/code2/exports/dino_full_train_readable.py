#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIC 2026 — DINOv3 + Adapter + Mask2Former 全量训练（展开源码版）
======================================================================

阅读顺序
  配置 → 数据与增强 → DINO → 可变形注意力 → SPM/Adapter →
  Mask2Former → 损失 → 优化器 → 断点 → 训练循环 → 命令行。

本文件直接定义普通 Python 类和函数，无源码字符串、exec 或动态模块加载。
必要的 DINOv3 实现已展开，只需要通用 Python 库、数据和预训练权重。

对应版本
  原始全量训练 dino_single_full35，加入 LoveDA/FFT 之前。
  原 train + 原 val = 6832 张；trainadd 实际加入 1024 张；共 7856 条。
  冻结 DINOv3 ViT-L/16，训练 SPM/Adapter、相邻 block 权重、投影和
  完整 Mask2Former。batch=2，累积4次，trainadd损失权重0.5。
  AdamW lr=1e-4，35轮学习率计划、3轮预热，无验证/早停，每轮覆盖last.pth。

环境
  Linux + NVIDIA GPU，Python 3.12，PyTorch 2.8.0+cu128，torchvision 0.23.0。
  另需 numpy、scipy、Pillow、PyYAML。依赖版本沿用现有服务器环境。
  原始图像/标注、trainadd图像和 DINO 预训练 .pth 需单独提供。
  DINOv3 原始版权与完整许可保留在源码及文末附录中。

使用
  python dino_full_train_readable.py --data-check
  python dino_full_train_readable.py --output /data/new_run
  python dino_full_train_readable.py --output /data/new_run --stop-after-epoch 25
  python dino_full_train_readable.py --resume /data/new_run/last.pth

复现第25轮时使用 --stop-after-epoch 25，保留35轮学习率计划。
--epochs 25 会改变学习率曲线，不等同于原训练的第25轮。
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import time
import warnings
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch
import torch.nn.init
import torch.utils.checkpoint as cp
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.init import constant_, normal_, xavier_uniform_
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF

# 默认配置：直接修改此字典，或使用命令行覆盖路径。
DEFAULT_CONFIG = {
    "schema_version": 1,
    "seed": 42,
    "data": {
        "images_dir": "/root/train/images",
        "masks_dir": "/root/train/masks",
        "hard_images_dir": "/root/trainadd",
        "train_list": "/root/splits/v1/train.txt",
        "val_list": "/root/splits/v1/val.txt",
        "hard_list": "/root/splits/v1/trainadd.txt",
        "image_size": 1024,
        "original_count": 5464,
        "hard_count": 1024,
        "val_count": 1368,
        "hard_source_weight": 0.5,
        "split_mode": "full",
    },
    "model": {
        "dino_weights": "/root/autodl-tmp/aic/code2/model/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
        "yolo_weights": None,
        "interaction_indexes": [5, 11, 17, 23],
        "adapter_pretrain_size": 1024,
        "adapter_conv_inplane": 64,
        "adapter_deform_heads": 16,
        "adapter_drop_path": 0.0,
        "fusion_channels": 256,
        "hidden_dim": 256,
        "mask_dim": 256,
        "conv_dim": 256,
        "pixel_decoder_encoder_layers": 6,
        "pixel_decoder_attention_heads": 8,
        "pixel_decoder_ffn_dim": 1024,
        "transformer_decoder_layers": 9,
        "transformer_decoder_attention_heads": 8,
        "transformer_decoder_ffn_dim": 2048,
        "num_queries": 100,
        "num_classes": 8,
        "common_stride": 4,
        "dropout": 0.0,
        "encoder": "dino",
        "block_fusion_groups": [[4, 5, 6], [10, 11, 12], [16, 17, 18], [21, 22, 23]],
    },
    "loss": {
        "semantic_class_weights": [0.535, 0.662, 0.948, 1.129, 2.09, 0.528, 1.062, 3.0],
        "class_weight": 2.0,
        "mask_weight": 5.0,
        "dice_weight": 5.0,
        "no_object_weight": 0.1,
        "num_points": 12544,
        "oversample_ratio": 3.0,
        "importance_sample_ratio": 0.75,
    },
    "training": {
        "output_dir": "outputs/dino_full_readable",
        "max_epochs": 35,
        "patience": None,
        "learning_rate": 0.0001,
        "weight_decay": 0.05,
        "warmup_epochs": 3,
        "warmup_start_factor": 0.001,
        "poly_power": 0.9,
        "min_learning_rate": 1e-06,
        "physical_batch_size": 2,
        "target_effective_batch": 8,
        "num_workers": 4,
        "bf16": True,
        "gradient_clip_norm": 1.0,
        "log_every_steps": 20,
        "initial_checkpoint": None,
    },
    "augmentation": {
        "enabled": True,
        "horizontal_flip_probability": 0.5,
        "vertical_flip_probability": 0.5,
        "rotation_probability": 0.5,
        "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.04},
        "scale_range": [0.9, 1.25],
        "rare_crop_probability": 0.35,
        "rare_crop_classes_official": [5, 8],
        "rare_crop_side": 640,
    },
    "validation": {"batch_size": 1, "query_chunk": 20, "loss_seed": 20261026, "enabled": False},
    "diagnostics": {"train_limit": None, "val_limit": None},
}


# ==============================================================================
# 01. 标签、数据读取和图像增强
# ==============================================================================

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

NUM_CLASSES = len(CLASS_NAMES)

IGNORE_OFFICIAL_ID = 0

IGNORE_INTERNAL_ID = 255

_OFFICIAL_TO_INTERNAL = np.array([255, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)

_INTERNAL_TO_OFFICIAL = np.arange(1, 9, dtype=np.uint8)


def map_official_to_internal(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    values = np.unique(array)
    invalid = values[(values < 0) | (values > 8)]
    if invalid.size:
        raise ValueError(f"Official mask contains invalid IDs: {invalid.tolist()}")
    return _OFFICIAL_TO_INTERNAL[array.astype(np.int64, copy=False)]


def map_internal_to_official(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional label mask, got {array.shape}")
    valid = (array >= 0) & (array < NUM_CLASSES)
    ignored = array == IGNORE_INTERNAL_ID
    if not np.all(valid | ignored):
        invalid = np.unique(array[~(valid | ignored)])
        raise ValueError(f"Internal mask contains invalid IDs: {invalid.tolist()}")
    result = np.zeros(array.shape, dtype=np.uint8)
    result[valid] = _INTERNAL_TO_OFFICIAL[array[valid].astype(np.int64, copy=False)]
    return result


def build_records(data):
    train, val, hard_list = [read_names(data[k]) for k in ["train_list", "val_list", "hard_list"]]
    if set(train) & set(val) or set(hard_list) & set(val):
        raise ValueError("Train/validation overlap")
    hard = [n for n in hard_list if n in set(train)]
    actual = (len(train), len(hard), len(val))
    expected = tuple((data[k] for k in ["original_count", "hard_count", "val_count"]))
    if actual != expected:
        raise ValueError(f"Data counts changed: {actual}, expected {expected}")
    mode = data.get("split_mode", "holdout")
    if mode == "full":
        train = sorted(set(train) | set(val))
        val = []
    elif mode != "holdout":
        raise ValueError("Unknown split mode")
    images, masks, extra = [Path(data[k]) for k in ["images_dir", "masks_dir", "hard_images_dir"]]
    tr = [(str(images / n), str(masks / n), "original") for n in train] + [
        (str(extra / n), str(masks / n), "trainadd") for n in hard
    ]
    va = [(str(images / n), str(masks / n), "original") for n in val]
    for image, mask, _ in tr + va:
        if not Path(image).is_file() or not Path(mask).is_file():
            raise FileNotFoundError(f"Missing pair: {image}, {mask}")
    return (tr, va)


def diagnostic_subset(records, limit, seed):
    """Select diagnostic records inside an existing split; never repartition data."""
    if limit is None:
        return records
    limit = int(limit)
    if not 1 <= limit <= len(records):
        raise ValueError("Diagnostic subset must be nonempty and bounded")
    rng = random.Random(seed)
    groups = {s: [r for r in records if r[2] == s] for s in sorted({r[2] for r in records})}
    selected = []
    remaining = limit
    for i, (source, group) in enumerate(groups.items()):
        count = remaining if i == len(groups) - 1 else round(limit * len(group) / len(records))
        selected.extend(rng.sample(group, count))
        remaining -= count
    return selected


class LightAugmentation:

    def __init__(self, config, size):
        self.c = config
        self.size = size
        self.color = ColorJitter(**config["color_jitter"])

    def __call__(self, image, labels):
        c, s = (self.c, self.size)
        if random.random() < c["horizontal_flip_probability"]:
            image, labels = (TF.hflip(image), labels.flip(-1))
        if random.random() < c["vertical_flip_probability"]:
            image, labels = (TF.vflip(image), labels.flip(-2))
        if random.random() < c["rotation_probability"]:
            k = random.randrange(4)
            image, labels = (torch.rot90(image, k, (-2, -1)), torch.rot90(labels, k, (-2, -1)))
        image = self.color(image)
        if random.random() < c["rare_crop_probability"]:
            present = [
                class_id
                for class_id in c["rare_crop_classes_official"]
                if (labels == class_id).any()
            ]
            if present:
                side = min(int(c["rare_crop_side"]), s)
                pixels = (labels == random.choice(present)).nonzero()
                y, x = pixels[random.randrange(len(pixels))].tolist()
                top = min(max(y - random.randint(side // 4, 3 * side // 4), 0), s - side)
                left = min(max(x - random.randint(side // 4, 3 * side // 4), 0), s - side)
                image = TF.resize(
                    image[:, top : top + side, left : left + side],
                    [s, s],
                    InterpolationMode.BILINEAR,
                    antialias=True,
                )
                labels = F.interpolate(
                    labels[None, None, top : top + side, left : left + side].float(),
                    size=(s, s),
                    mode="nearest",
                )[0, 0].long()
        side = max(1, round(s * random.uniform(*c["scale_range"])))
        image = TF.resize(image, [side, side], InterpolationMode.BILINEAR, antialias=True)
        labels = F.interpolate(labels[None, None].float(), size=(side, side), mode="nearest")[
            0, 0
        ].long()
        if side >= s:
            top, left = (random.randint(0, side - s), random.randint(0, side - s))
            image, labels = (
                image[:, top : top + s, left : left + s],
                labels[top : top + s, left : left + s],
            )
        else:
            top, left = (random.randint(0, s - side), random.randint(0, s - side))
            bottom, right = (s - side - top, s - side - left)
            image = TF.pad(image, [left, top, right, bottom], fill=0.5)
            labels = F.pad(labels, [left, right, top, bottom], value=0)
        return (image, labels)


class AICDataset(Dataset):

    def __init__(self, records, *, image_size=1024, augmentation=None):
        self.records = records
        self.size = image_size
        self.augment = (
            LightAugmentation(augmentation, image_size)
            if augmentation and augmentation["enabled"]
            else None
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_path, mask_path, source = self.records[index]
        with Image.open(image_path) as f:
            rgb = np.asarray(f.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(mask_path) as f:
            mask = np.asarray(f).copy()
        if rgb.shape != (self.size, self.size, 3) or mask.shape != (self.size, self.size):
            raise ValueError(f"Unexpected image/mask dimensions: {image_path}")
        if np.any((mask < 0) | (mask > 8)):
            raise ValueError(f"Invalid official mask IDs: {mask_path}")
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        labels = torch.from_numpy(mask.astype(np.int64))
        if self.augment:
            image, labels = self.augment(image, labels)
        semantic = torch.from_numpy(map_official_to_internal(labels.numpy()).copy()).long()
        return {
            "image": image.contiguous(),
            "semantic": semantic,
            "source": source,
            "filename": Path(image_path).name,
        }


def targets_from_semantic(semantic):
    targets = []
    for mask in semantic:
        valid = mask != 255
        labels = torch.unique(mask[valid])
        if ((labels < 0) | (labels >= 8)).any():
            raise ValueError("Invalid internal class IDs")
        targets.append(
            {
                "labels": labels,
                "masks": (mask[None] == labels[:, None, None]) & valid[None],
                "valid_mask": valid,
                "skip_supervision": not bool(valid.any()),
            }
        )
    return targets


# ==============================================================================
# 02. DINOv3 基础层：Patch Embedding、RoPE、Attention、FFN
# ==============================================================================

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.utils.utils (DINOv3 License Agreement; full license at end).


def cat_keep_shapes(x_list: List[Tensor]) -> Tuple[Tensor, List[Tuple[int]], List[int]]:
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    flattened = torch.cat([x.flatten(0, -2) for x in x_list])
    return (flattened, shapes, num_tokens)


def uncat_with_shapes(
    flattened: Tensor, shapes: List[Tuple[int]], num_tokens: List[int]
) -> List[Tensor]:
    outputs_splitted = torch.split_with_sizes(flattened, num_tokens, dim=0)
    shapes_adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    outputs_reshaped = [o.reshape(shape) for o, shape in zip(outputs_splitted, shapes_adjusted)]
    return outputs_reshaped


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.layer_scale (DINOv3 License Agreement; full license at end).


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.patch_embed (DINOv3 License Agreement; full license at end).


def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x
    assert isinstance(x, int)
    return (x, x)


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.rms_norm (DINOv3 License Agreement; full license at end).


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.rope_position_encoding (DINOv3 License Agreement; full license at end).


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.ffn_layers (DINOv3 License Agreement; full license at end).


class ListForwardMixin(object):

    def forward(self, x: Tensor):
        raise NotImplementedError

    def forward_list(self, x_list: List[Tensor]) -> List[Tensor]:
        x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
        x_flat = self.forward(x_flat)
        return uncat_with_shapes(x_flat, shapes, num_tokens)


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.attention (DINOv3 License Agreement; full license at end).


def rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return x * cos + rope_rotate_half(x) * sin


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.layers.block (DINOv3 License Agreement; full license at end).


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


# ==============================================================================
# 03. DINOv3 ViT-L/16：24个 Transformer Block 与中间层特征
# ==============================================================================

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.models.vision_transformer (DINOv3 License Agreement; full license at end).

logger = logging.getLogger("dinov3")

ffn_layer_dict = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}

norm_layer_dict = {
    "layernorm": partial(nn.LayerNorm, eps=1e-06),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-05),
    "rmsnorm": RMSNorm,
}

dtype_dict = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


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


def load_frozen_dinov3_vitl16(weights: Path) -> nn.Module:
    """按原始 ViT-L/16 构造参数加载本地预训练权重，然后冻结 backbone。"""
    path = Path(weights).resolve(strict=True)
    backbone = DinoVisionTransformer(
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
        layerscale_init=1e-5,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
        untie_global_and_local_cls_norm=False,
    )
    pretrained = torch.load(path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(pretrained, strict=True)
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone


# ==============================================================================
# 04. 多尺度可变形注意力：纯 PyTorch，可反向传播
# ==============================================================================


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.utils.ms_deform_attn (DINOv3 License Agreement; full license at end).


def _is_power_of_2(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError("invalid input for _is_power_of_2: {} (type: {})".format(n, type(n)))
    return n & n - 1 == 0 and n != 0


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
        return differentiable_ms_deform_forward(
            self,
            query,
            reference_points,
            input_flatten,
            input_spatial_shapes,
            input_level_start_index,
            input_padding_mask,
        )


def patch_ms_deform_attn_modules(root: nn.Module) -> int:
    """保留原构造接口；本文件的 MSDeformAttn.forward 已直接使用可微实现。"""
    count = sum(isinstance(module, MSDeformAttn) for module in root.modules())
    if count == 0:
        raise RuntimeError("No MSDeformAttn modules found")
    return count


# ==============================================================================
# 05. 空间先验 SPM、相邻 Block 融合与可训练 Adapter
# ==============================================================================

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.backbone.dinov3_adapter (DINOv3 License Agreement; full license at end).


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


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
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        deform_inputs1, deform_inputs2 = _deform_inputs(images, self.patch_size)
        c1, c2, c3, c4 = self.spm(images)
        c2, c3, c4 = self._add_level_embed(c2, c3, c4)
        combined = torch.cat((c2, c3, c4), dim=1)
        patch_height = images.shape[2] // self.patch_size
        patch_width = images.shape[3] // self.patch_size
        batch = images.shape[0]
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if images.is_cuda
            else nullcontext()
        )
        with autocast_context:
            with torch.no_grad():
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


def projection(in_channels, out_channels, kernel=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(32, out_channels),
        nn.GELU(),
    )


# ==============================================================================
# 06. Mask2Former Pixel Decoder：四尺度特征与可变形 Encoder
# ==============================================================================

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.utils.position_encoding (DINOv3 License Agreement; full license at end).

"\nVarious positional encodings for the transformer.\n"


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


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.utils.transformer (DINOv3 License Agreement; full license at end).


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def encoder_activation(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.heads.pixel_decoder (DINOv3 License Agreement; full license at end).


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
        self.activation = encoder_activation(activation)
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


# ==============================================================================
# 07. Mask2Former Transformer Decoder、分类头和掩码头
# ==============================================================================

# Copyright (c) Meta Platforms, Inc. and affiliates.
# Source: dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder (DINOv3 License Agreement; full license at end).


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


class SelfAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = decoder_activation(activation)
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


class CrossAttentionLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0, activation="relu", normalize_before=False):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = decoder_activation(activation)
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


class FFNLayer(nn.Module):

    def __init__(
        self, d_model, dim_feedforward=2048, dropout=0.0, activation="relu", normalize_before=False
    ):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.activation = decoder_activation(activation)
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


def decoder_activation(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu, not {activation}.")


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


class SingleEncoderMask2Former(nn.Module):
    """Frozen DINO, trainable spatial adapter, projections and full decoder."""

    def __init__(self, dino_adapter, decoder, channels=256):
        super().__init__()
        self.dino_adapter = dino_adapter
        self.projection = nn.ModuleDict(
            {str(i): projection(dino_adapter.backbone.embed_dim, channels) for i in range(1, 5)}
        )
        self.decoder = decoder
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.feature_shapes = {}

    def train(self, mode=True):
        super().train(mode)
        self.dino_adapter.backbone.eval()
        return self

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or any((s % 32 for s in rgb.shape[-2:])):
            raise ValueError("Expected RGB [B,3,H,W] with H,W divisible by 32")
        features = self.dino_adapter((rgb - self.rgb_mean) / self.rgb_std)
        projected = {key: self.projection[key](value) for key, value in features.items()}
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


# ==============================================================================
# 08. 模型构造：冻结 DINO，训练 Adapter、投影与全部解码器
# ==============================================================================


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def build_criterion(config, records):
    c = config["loss"]
    sampling = {k: c[k] for k in ["num_points", "oversample_ratio", "importance_sample_ratio"]}
    matcher = HungarianMatcher(
        class_cost=c["class_weight"],
        mask_cost=c["mask_weight"],
        dice_cost=c["dice_weight"],
        **sampling,
    )
    hard = config["data"]["hard_source_weight"]
    expected = sum((hard if r[2] == "trainadd" else 1.0 for r in records)) / len(records)
    return SourceWeightedSetCriterion(
        num_classes=8,
        matcher=matcher,
        hard_source_weight=hard,
        expected_source_weight=expected,
        **c,
    )


def build_model(config):
    """RGB → DINO/SPM/Adapter → 四尺度投影 → 完整 Mask2Former。"""
    c = config["model"]
    dino = load_frozen_dinov3_vitl16(Path(c["dino_weights"]))
    adapter = TrainableDINOv3Adapter(
        dino,
        interaction_indexes=c["interaction_indexes"],
        pretrain_size=c["adapter_pretrain_size"],
        conv_inplane=c["adapter_conv_inplane"],
        deform_num_heads=c["adapter_deform_heads"],
        drop_path_rate=c["adapter_drop_path"],
        block_fusion_groups=c.get("block_fusion_groups"),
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
        input_channels=c["fusion_channels"],
        **{key: c[key] for key in decoder_keys},
    )
    return SingleEncoderMask2Former(adapter, decoder, channels=c["fusion_channels"])


# ==============================================================================
# 09. 点采样、Hungarian Matching、类别权重与分割损失
# ==============================================================================


@dataclass(frozen=True)
class ValidPointSample:
    coords: Tensor
    flat_indices: Tensor


def _indices_to_coords(indices: Tensor, height: int, width: int) -> Tensor:
    y = torch.div(indices, width, rounding_mode="floor")
    x = indices.remainder(width)
    return torch.stack(((x.float() + 0.5) / width, (y.float() + 0.5) / height), dim=-1)


def point_sample(mask_logits: Tensor, coords: Tensor) -> Tensor:
    """Bilinearly sample `[N,H,W]` logits at shared normalized `[P,2]` coordinates."""
    if mask_logits.ndim != 3:
        raise ValueError(f"Expected [N,H,W] logits, got {tuple(mask_logits.shape)}")
    if coords.ndim != 2 or coords.shape[-1] != 2:
        raise ValueError(f"Expected [P,2] coordinates, got {tuple(coords.shape)}")
    if coords.shape[0] == 0:
        return mask_logits.new_empty((mask_logits.shape[0], 0))
    grid = coords.to(device=mask_logits.device, dtype=mask_logits.dtype)
    grid = grid.mul(2.0).sub(1.0).view(1, 1, -1, 2).expand(mask_logits.shape[0], -1, -1, -1)
    sampled = F.grid_sample(
        mask_logits.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return sampled[:, 0, 0, :]


def sample_valid_point_coords(
    prediction_logits: Tensor,
    valid_mask: Tensor,
    *,
    num_points: int,
    oversample_ratio: float,
    importance_sample_ratio: float,
    generator: torch.Generator | None = None,
) -> ValidPointSample:
    """Choose shared uncertainty-biased points strictly from valid original pixels."""
    if prediction_logits.ndim != 3:
        raise ValueError(
            f"Expected prediction logits [Q,H,W], got {tuple(prediction_logits.shape)}"
        )
    if valid_mask.ndim != 2:
        raise ValueError(f"Expected valid mask [H,W], got {tuple(valid_mask.shape)}")
    if num_points <= 0 or oversample_ratio < 1.0:
        raise ValueError("num_points must be positive and oversample_ratio must be at least one")
    if not 0.0 <= importance_sample_ratio <= 1.0:
        raise ValueError("importance_sample_ratio must be in [0,1]")
    valid = valid_mask.to(device=prediction_logits.device, dtype=torch.bool)
    valid_indices = valid.flatten().nonzero(as_tuple=False).flatten()
    if valid_indices.numel() == 0:
        return ValidPointSample(
            coords=prediction_logits.new_empty((0, 2), dtype=torch.float32),
            flat_indices=valid_indices,
        )
    candidate_count = max(num_points, int(math.ceil(num_points * oversample_ratio)))
    candidate_choices = torch.randint(
        valid_indices.numel(), (candidate_count,), device=valid_indices.device, generator=generator
    )
    candidate_indices = valid_indices[candidate_choices]
    height, width = valid.shape
    candidate_coords = _indices_to_coords(candidate_indices, height, width)
    with torch.no_grad():
        candidate_logits = point_sample(prediction_logits.detach().float(), candidate_coords)
        uncertainty = -candidate_logits.abs().mean(dim=0)
    importance_count = min(num_points, int(num_points * importance_sample_ratio))
    if importance_count:
        important_positions = uncertainty.topk(importance_count, sorted=False).indices
        selected_indices = candidate_indices[important_positions]
    else:
        selected_indices = valid_indices.new_empty((0,))
    random_count = num_points - importance_count
    if random_count:
        random_choices = torch.randint(
            valid_indices.numel(), (random_count,), device=valid_indices.device, generator=generator
        )
        selected_indices = torch.cat((selected_indices, valid_indices[random_choices]))
    return ValidPointSample(
        coords=_indices_to_coords(selected_indices, height, width), flat_indices=selected_indices
    )


def _pairwise_sigmoid_bce_cost(inputs: Tensor, targets: Tensor) -> Tensor:
    point_count = max(inputs.shape[1], 1)
    positive = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
    negative = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )
    return (positive @ targets.t() + negative @ (1.0 - targets).t()) / point_count


def _pairwise_dice_cost(inputs: Tensor, targets: Tensor) -> Tensor:
    probabilities = inputs.sigmoid()
    numerator = 2.0 * (probabilities @ targets.t())
    denominator = probabilities.sum(-1, keepdim=True) + targets.sum(-1).unsqueeze(0)
    return 1.0 - (numerator + 1.0) / (denominator + 1.0)


class HungarianMatcher(nn.Module):

    def __init__(
        self,
        *,
        class_cost: float,
        mask_cost: float,
        dice_cost: float,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
    ) -> None:
        super().__init__()
        if class_cost == mask_cost == dice_cost == 0:
            raise ValueError("At least one matcher cost must be non-zero")
        self.class_cost = float(class_cost)
        self.mask_cost = float(mask_cost)
        self.dice_cost = float(dice_cost)
        self.num_points = int(num_points)
        self.oversample_ratio = float(oversample_ratio)
        self.importance_sample_ratio = float(importance_sample_ratio)

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, object],
        targets: list[dict[str, object]],
        *,
        generator: torch.Generator | None = None,
    ) -> list[tuple[Tensor, Tensor]]:
        logits = outputs["pred_logits"]
        masks = outputs["pred_masks"]
        if not isinstance(logits, Tensor) or not isinstance(masks, Tensor):
            raise TypeError("Matcher outputs must contain tensor pred_logits and pred_masks")
        if logits.shape[0] != len(targets):
            raise ValueError("Target batch length does not match outputs")
        probabilities = logits.float().softmax(-1)
        assignments: list[tuple[Tensor, Tensor]] = []
        for batch_index, target in enumerate(targets):
            labels = target["labels"]
            target_masks = target["masks"]
            valid_mask = target["valid_mask"]
            if (
                not isinstance(labels, Tensor)
                or not isinstance(target_masks, Tensor)
                or (not isinstance(valid_mask, Tensor))
            ):
                raise TypeError("Target labels, masks, and valid_mask must be tensors")
            if bool(target.get("skip_supervision", False)) or labels.numel() == 0:
                empty = torch.empty(0, dtype=torch.int64, device=logits.device)
                assignments.append((empty, empty.clone()))
                continue
            sample = sample_valid_point_coords(
                masks[batch_index],
                valid_mask,
                num_points=self.num_points,
                oversample_ratio=self.oversample_ratio,
                importance_sample_ratio=self.importance_sample_ratio,
                generator=generator,
            )
            pred_points = point_sample(masks[batch_index].float(), sample.coords).float()
            target_points = target_masks.to(device=masks.device, dtype=torch.float32).flatten(1)[
                :, sample.flat_indices
            ]
            class_cost = -probabilities[batch_index][:, labels.to(logits.device)]
            mask_cost = _pairwise_sigmoid_bce_cost(pred_points, target_points)
            dice_cost = _pairwise_dice_cost(pred_points, target_points)
            total_cost = (
                self.class_cost * class_cost
                + self.mask_cost * mask_cost
                + self.dice_cost * dice_cost
            )
            source, destination = linear_sum_assignment(total_cost.cpu().numpy())
            assignments.append(
                (
                    torch.as_tensor(source, dtype=torch.int64, device=logits.device),
                    torch.as_tensor(destination, dtype=torch.int64, device=logits.device),
                )
            )
        return assignments


class SourceWeightedSetCriterion(nn.Module):
    """Per-image Mask2Former loss with a fixed expected source normalizer.

    All main and auxiliary components are weighted before batch reduction.
    This preserves trainadd's 0.5 factor even for homogeneous or B=1 batches.
    """

    def __init__(
        self,
        *,
        num_classes,
        matcher,
        class_weight,
        mask_weight,
        dice_weight,
        no_object_weight,
        num_points,
        oversample_ratio,
        importance_sample_ratio,
        semantic_class_weights,
        hard_source_weight=0.5,
        expected_source_weight=1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.coefficients = {
            "loss_ce": class_weight,
            "loss_mask": mask_weight,
            "loss_dice": dice_weight,
        }
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.hard_source_weight = float(hard_source_weight)
        self.expected_source_weight = float(expected_source_weight)
        weights = torch.tensor([*semantic_class_weights, no_object_weight], dtype=torch.float32)
        if (
            len(weights) != num_classes + 1
            or not torch.isfinite(weights).all()
            or (weights <= 0).any()
        ):
            raise ValueError("Invalid class weights")
        if not 0 < self.hard_source_weight or not 0 < self.expected_source_weight:
            raise ValueError("Invalid source weights")
        self.register_buffer("empty_weight", weights)

    def _single_layer(self, outputs, targets, *, generator=None):
        logits, masks = (outputs["pred_logits"], outputs["pred_masks"])
        assignments = self.matcher(outputs, targets, generator=generator)
        parts = {k: [] for k in self.coefficients}
        for b, (source_idx, target_idx) in enumerate(assignments):
            zero = logits[b].sum() * 0.0 + masks[b].sum() * 0.0
            ce, mask_loss, dice = (zero, zero, zero)
            target = targets[b]
            if not target["skip_supervision"]:
                query_targets = torch.full(
                    (logits.shape[1],), self.num_classes, dtype=torch.long, device=logits.device
                )
                query_targets[source_idx] = target["labels"][target_idx]
                ce = F.cross_entropy(
                    logits[b].float(), query_targets, weight=self.empty_weight.float()
                )
                if source_idx.numel():
                    selected = masks[b, source_idx].float()
                    sample = sample_valid_point_coords(
                        selected,
                        target["valid_mask"],
                        num_points=self.num_points,
                        oversample_ratio=self.oversample_ratio,
                        importance_sample_ratio=self.importance_sample_ratio,
                        generator=generator,
                    )
                    if sample.flat_indices.numel():
                        pred = point_sample(selected, sample.coords).float()
                        truth = (
                            target["masks"].float().flatten(1)[target_idx][:, sample.flat_indices]
                        )
                        mask_loss = F.binary_cross_entropy_with_logits(pred, truth)
                        prob = pred.sigmoid()
                        dice = (
                            1.0
                            - (2.0 * (prob * truth).sum(-1) + 1.0)
                            / (prob.sum(-1) + truth.sum(-1) + 1.0)
                        ).mean()
            for name, value in zip(parts, (ce, mask_loss, dice)):
                parts[name].append(value)
        return {k: torch.stack(v) for k, v in parts.items()}

    def forward(self, outputs, targets, sources=None, *, training=True, generator=None):
        if len(targets) != outputs["pred_logits"].shape[0] or not targets:
            raise ValueError("Invalid target batch")
        main = self._single_layer(outputs, targets, generator=generator)
        per_image = sum((self.coefficients[k] * v for k, v in main.items()))
        aux = torch.zeros_like(per_image)
        for output in outputs.get("aux_outputs", []):
            values = self._single_layer(output, targets, generator=generator)
            aux = aux + sum((self.coefficients[k] * v for k, v in values.items()))
        per_image = per_image + aux
        if sources is None:
            sources = ["original"] * len(targets)
        if len(sources) != len(targets) or any(
            (s not in ("original", "trainadd") for s in sources)
        ):
            raise ValueError("Invalid source tags")
        if training:
            weights = per_image.new_tensor(
                [self.hard_source_weight if s == "trainadd" else 1.0 for s in sources]
            )
            total = (per_image * weights).mean() / self.expected_source_weight
        else:
            total = per_image.mean()
        return {
            "loss_total": total,
            **{k: v.mean() for k, v in main.items()},
            "loss_aux": aux.mean(),
            "per_image_total": per_image.detach(),
        }


# ==============================================================================
# 10. AdamW 参数分组与 Warmup + Polynomial 学习率
# ==============================================================================

_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def formal_optimizer_steps_per_epoch(
    *, sample_count: int, physical_batch_size: int, accumulation_steps: int
) -> int:
    """Compute the formal schedule length independently of diagnostic subsets."""
    if sample_count <= 0 or physical_batch_size <= 0 or accumulation_steps <= 0:
        raise ValueError("Sample, batch, and accumulation counts must be positive")
    microbatches = math.ceil(sample_count / physical_batch_size)
    return math.ceil(microbatches / accumulation_steps)


def build_adamw(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """Build exhaustive, disjoint decay/no-decay groups for trainable parameters."""
    owners = dict(model.named_modules())
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError(f"Trainable parameter is shared or duplicated: {name}")
        seen.add(id(parameter))
        module_name, _, local_name = name.rpartition(".")
        owner = owners[module_name] if module_name else model
        lowered = name.lower()
        zero_decay = (
            local_name == "bias"
            or parameter.ndim <= 1
            or isinstance(owner, _NORM_TYPES)
            or isinstance(owner, nn.Embedding)
            or any(
                (token in lowered for token in ("embedding", "embed", "query", "level_encoding"))
            )
        )
        (no_decay if zero_decay else decay).append(parameter)
    expected = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    if seen != expected:
        raise RuntimeError(
            "Optimizer grouping did not cover every trainable parameter exactly once"
        )
    if not seen:
        raise ValueError("Model has no trainable parameters")
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay), "group_name": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"})
    return torch.optim.AdamW(groups, lr=float(learning_rate), betas=betas)


class PolynomialWarmupScheduler:
    """Optimizer-step scheduler with linear warmup and polynomial decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_steps: int,
        warmup_start_factor: float,
        power: float,
        min_learning_rate: float,
    ) -> None:
        if total_steps <= 0 or not 0 <= warmup_steps < total_steps:
            raise ValueError("Require total_steps > warmup_steps >= 0")
        if not 0.0 < warmup_start_factor <= 1.0:
            raise ValueError("warmup_start_factor must be in (0, 1]")
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.warmup_start_factor = float(warmup_start_factor)
        self.power = float(power)
        self.min_learning_rate = float(min_learning_rate)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.step_count = 0
        self._apply()

    def _lr(self, base_lr: float) -> float:
        if self.warmup_steps and self.step_count < self.warmup_steps:
            fraction = self.step_count / self.warmup_steps
            factor = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * fraction
            return base_lr * factor
        if self.step_count == self.warmup_steps:
            return max(self.min_learning_rate, base_lr)
        progress = min(
            1.0, (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        )
        return max(self.min_learning_rate, base_lr * math.pow(1.0 - progress, self.power))

    def _apply(self) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = self._lr(base_lr)

    def step(self) -> None:
        self.step_count += 1
        self._apply()

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def set_step_count(self, step_count: int) -> None:
        requested = int(step_count)
        if not 0 <= requested <= self.total_steps:
            raise ValueError(
                f"Scheduler step_count must be in [0, {self.total_steps}], got {requested}"
            )
        self.step_count = requested
        self._apply()

    def state_dict(self) -> dict[str, object]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "warmup_start_factor": self.warmup_start_factor,
            "power": self.power,
            "min_learning_rate": self.min_learning_rate,
            "base_lrs": self.base_lrs,
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        structural = (
            "total_steps",
            "warmup_steps",
            "warmup_start_factor",
            "power",
            "min_learning_rate",
        )
        for key in structural:
            if state[key] != getattr(self, key):
                raise ValueError(f"Scheduler mismatch for {key}")
        loaded_base_lrs = [float(value) for value in state["base_lrs"]]
        if loaded_base_lrs != self.base_lrs:
            raise ValueError("Scheduler base learning rates do not match")
        self.step_count = int(state["step_count"])
        self._apply()


@dataclass(frozen=True)
class AccumulationController:
    accumulation_steps: int
    total_microbatches: int

    def __post_init__(self) -> None:
        if self.accumulation_steps <= 0 or self.total_microbatches <= 0:
            raise ValueError("Accumulation and microbatch counts must be positive")

    def _window_bounds(self, microbatch_index: int) -> tuple[int, int]:
        if not 0 <= microbatch_index < self.total_microbatches:
            raise IndexError("microbatch_index is outside the epoch")
        start = microbatch_index // self.accumulation_steps * self.accumulation_steps
        end = min(start + self.accumulation_steps, self.total_microbatches)
        return (start, end)

    def window_size(self, microbatch_index: int) -> int:
        start, end = self._window_bounds(microbatch_index)
        return end - start

    def should_step(self, microbatch_index: int) -> bool:
        _, end = self._window_bounds(microbatch_index)
        return microbatch_index + 1 == end

    def scale_loss(self, loss: Tensor, microbatch_index: int) -> Tensor:
        return loss / self.window_size(microbatch_index)


# ==============================================================================
# 11. 断点保存、优化器/学习率/随机状态恢复
# ==============================================================================

FROZEN_PREFIXES = ("dino_adapter.backbone.", "yolo_backbone.")


def frozen_weight_keys(config):
    return (
        ("dino_weights",)
        if config["model"].get("encoder") == "dino"
        else ("dino_weights", "yolo_weights")
    )


def run_signature(config):
    semantic = json.loads(json.dumps(config))
    for key in ["output_dir", "num_workers", "log_every_steps"]:
        semantic["training"].pop(key, None)
    files = {key: sha256(config["data"][key]) for key in ["train_list", "val_list", "hard_list"]}
    files.update({key: sha256(config["model"][key]) for key in frozen_weight_keys(config)})
    return {"config": semantic, "file_sha256": files}


def downstream_state(model):
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith(FROZEN_PREFIXES)
    }


def load_downstream(model, state):
    expected = {k for k in model.state_dict() if not k.startswith(FROZEN_PREFIXES)}
    if expected != set(state):
        raise ValueError(
            f"Checkpoint structure mismatch: missing={sorted(expected - set(state))[:8]}, extra={sorted(set(state) - expected)[:8]}"
        )
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(
        (not k.startswith(FROZEN_PREFIXES) for k in result.missing_keys)
    ):
        raise RuntimeError("Downstream checkpoint load failed")


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def save_checkpoint(
    path,
    model,
    *,
    config,
    signature,
    epoch,
    global_step,
    best_miou,
    best_epoch,
    bad_epochs,
    optimizer=None,
    scheduler=None,
    metrics_row=None,
):
    payload = {
        "format": "aic_dual_m2f_v1",
        "downstream": downstream_state(model),
        "config": config,
        "signature": signature,
        "epoch": epoch,
        "global_step": global_step,
        "best_miou": best_miou,
        "best_epoch": best_epoch,
        "bad_epochs": bad_epochs,
        "metrics_row": metrics_row,
    }
    if optimizer is not None:
        payload.update(
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=capture_rng()
        )
    atomic_save(payload, path)


def restore_checkpoint(path, model, *, signature, optimizer=None, scheduler=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "aic_dual_m2f_v1":
        raise ValueError("Unsupported checkpoint format")
    if payload["signature"] != signature:
        raise ValueError(
            "Config, split lists or pretrained weights changed; start a new experiment"
        )
    load_downstream(model, payload["downstream"])
    if optimizer is not None:
        if "optimizer" not in payload:
            raise ValueError("Use last.pth to resume training; best.pth is evaluation-only")
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        if payload["global_step"] != scheduler.step_count:
            raise ValueError("Scheduler step mismatch")
        restore_rng(payload["rng"])
    return payload


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and (not math.isfinite(value)):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_metrics_atomic(path, row):
    path = Path(path)
    old = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    if len(old) != int(row["epoch"]) - 1:
        raise ValueError("Metric row does not follow existing epochs")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(old)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def prepare_records(config):
    train, val = build_records(config["data"])
    diag = config["diagnostics"]
    return (
        diagnostic_subset(train, diag["train_limit"], config["seed"]),
        diagnostic_subset(val, diag["val_limit"], config["seed"] + 1),
    )


def parameter_report(model):
    groups = {}
    for name, p in model.named_parameters():
        prefix = (
            "dino_backbone" if name.startswith("dino_adapter.backbone.") else name.split(".")[0]
        )
        row = groups.setdefault(prefix, {"trainable": 0, "frozen": 0})
        row["trainable" if p.requires_grad else "frozen"] += p.numel()
    return groups


# ==============================================================================
# 12. 单轮训练与梯度累积
# ==============================================================================


class ConfusionMatrix8:

    def __init__(self) -> None:
        self.matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    def update(self, ground_truth: np.ndarray, prediction: np.ndarray) -> None:
        gt = np.asarray(ground_truth)
        pred = np.asarray(prediction)
        if gt.shape != pred.shape:
            raise ValueError(f"GT/prediction shape mismatch: {gt.shape} versus {pred.shape}")
        valid = gt != IGNORE_INTERNAL_ID
        valid_gt = gt[valid].astype(np.int64, copy=False)
        valid_pred = pred[valid].astype(np.int64, copy=False)
        if np.any((valid_gt < 0) | (valid_gt >= NUM_CLASSES)):
            raise ValueError("Ground truth contains an invalid scored class")
        if np.any((valid_pred < 0) | (valid_pred >= NUM_CLASSES)):
            raise ValueError("Prediction contains an invalid scored class")
        counts = np.bincount(
            valid_gt * NUM_CLASSES + valid_pred, minlength=NUM_CLASSES * NUM_CLASSES
        ).reshape(NUM_CLASSES, NUM_CLASSES)
        self.matrix += counts.astype(np.int64, copy=False)

    def compute(self, *, require_all_classes: bool = True) -> dict[str, object]:
        matrix = self.matrix.astype(np.float64)
        true_positive = np.diag(matrix)
        predicted = matrix.sum(axis=0)
        ground_truth = matrix.sum(axis=1)
        union = matrix.sum(axis=1) + matrix.sum(axis=0) - true_positive
        if require_all_classes and np.any(union == 0):
            missing = [CLASS_NAMES[index] for index in np.flatnonzero(union == 0)]
            raise RuntimeError(f"Global validation has zero union for classes: {missing}")
        iou = np.divide(
            true_positive,
            union,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=union > 0,
        )
        precision = np.divide(
            true_positive,
            predicted,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=predicted > 0,
        )
        recall = np.divide(
            true_positive,
            ground_truth,
            out=np.full(NUM_CLASSES, np.nan, dtype=np.float64),
            where=ground_truth > 0,
        )
        total = matrix.sum()
        pixel_accuracy = float(true_positive.sum() / total) if total else float("nan")
        return {
            "per_class_iou": iou,
            "per_class_iou_by_name": {
                name: float(iou[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "per_class_precision": precision,
            "per_class_precision_by_name": {
                name: float(precision[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "per_class_recall": recall,
            "per_class_recall_by_name": {
                name: float(recall[index]) for index, name in enumerate(CLASS_NAMES)
            },
            "miou": float(iou.mean()) if require_all_classes else float(np.nanmean(iou)),
            "pixel_accuracy": pixel_accuracy,
            "scored_pixels": int(total),
        }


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


def make_loader(dataset, *, batch_size, workers, seed, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def accumulation_window_samples(index, batch_size, accumulation_steps, total_samples):
    start = index // accumulation_steps * accumulation_steps * batch_size
    return min(start + accumulation_steps * batch_size, total_samples) - start


def run_epoch(
    model,
    loader,
    criterion,
    device,
    *,
    config,
    epoch,
    optimizer=None,
    scheduler=None,
    global_step=0,
):
    training = optimizer is not None
    model.train(training)
    model.assert_frozen()
    t = config["training"]
    v = config["validation"]
    accumulation = t["target_effective_batch"] // t["physical_batch_size"] if training else 1
    bf16 = bool(t["bf16"] and device.type == "cuda")
    if bf16 and (not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 unsupported on this GPU")
    if training:
        optimizer.zero_grad(set_to_none=True)
    totals = Counter()
    source_counts = Counter()
    source_totals = Counter()
    count = 0
    gradient_norm = None
    cm = ConfusionMatrix8() if not training else None
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for index, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        semantic = batch["semantic"].to(device, non_blocking=True)
        targets = targets_from_semantic(semantic)
        sources = list(batch["source"])
        n = len(sources)
        generator = (
            None
            if training
            else torch.Generator(device=device).manual_seed(int(v["loss_seed"]) + index)
        )
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                outputs = model(images)
            with torch.autocast(device_type=device.type, enabled=False):
                losses = criterion(
                    outputs, targets, sources, training=training, generator=generator
                )
            loss = losses["loss_total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {index}")
            if training:
                window = accumulation_window_samples(
                    index, loader.batch_size, accumulation, len(loader.dataset)
                )
                (loss * n / window).backward()
                if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                    gradient_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            t["gradient_clip_norm"],
                            error_if_nonfinite=True,
                        )
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
            else:
                scores = semantic_scores(
                    outputs["pred_logits"],
                    outputs["pred_masks"],
                    output_size=tuple(semantic.shape[-2:]),
                    query_chunk=v["query_chunk"],
                )
                predictions = scores.argmax(1).cpu().numpy()
                truths = semantic.cpu().numpy()
                for truth, prediction in zip(truths, predictions):
                    cm.update(truth, prediction)
                del scores
        for key in ["loss_total", "loss_ce", "loss_mask", "loss_dice", "loss_aux"]:
            totals[key] += float(losses[key].detach()) * n
        for source, raw_loss in zip(sources, losses["per_image_total"].cpu().tolist()):
            source_counts[source] += 1
            source_totals[source] += raw_loss
        count += n
        if (
            training
            and ((index + 1) % accumulation == 0 or index + 1 == len(loader))
            and (global_step % t["log_every_steps"] == 0)
        ):
            print(
                json.dumps(
                    {
                        "event": "train_step",
                        "epoch": epoch,
                        "step": global_step,
                        "samples": count,
                        "loss": totals["loss_total"] / count,
                        "lr": scheduler.get_last_lr()[0],
                        "gradient_norm": gradient_norm,
                        "seconds": round(time.perf_counter() - started, 2),
                    }
                ),
                flush=True,
            )
        del outputs, losses, loss, targets, images, semantic
    model.assert_frozen()
    if count != len(loader.dataset):
        raise RuntimeError("Epoch did not visit each configured record exactly once")
    result = {k: value / count for k, value in totals.items()}
    result.update(
        samples=count,
        seconds=time.perf_counter() - started,
        global_step=global_step,
        source_counts=dict(source_counts),
        source_raw_loss={s: source_totals[s] / n for s, n in source_counts.items()},
        peak_memory_gib=(
            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        ),
    )
    if cm is not None:
        partial = config.get("diagnostics", {}).get("val_limit") is not None
        result.update(cm.compute(require_all_classes=not partial))
        result["confusion"] = cm.matrix.tolist()
    return result


# ==============================================================================
# 13. 全量训练入口：无验证、无早停、每轮保存 last.pth
# ==============================================================================


def validate_full_config(config):
    if config["model"].get("encoder") != "dino" or config["data"].get("split_mode") != "full":
        raise ValueError("This entry point requires a single DINO and the full labelled split")
    if (
        config["validation"].get("enabled") is not False
        or config["training"].get("patience") is not None
    ):
        raise ValueError("Full training must disable validation and early stopping")
    if config["training"].get("initial_checkpoint"):
        raise ValueError(
            "Fresh downstream initialization is required; use --resume only for interruption recovery"
        )


def run_full_training(
    config, *, resume=None, check_only=False, stop_after_epoch=None, device="cuda"
):
    import fcntl

    validate_full_config(config)
    t = config["training"]
    output = Path(t["output_dir"])
    stop = t["max_epochs"] if stop_after_epoch is None else stop_after_epoch
    if not 1 <= stop <= t["max_epochs"]:
        raise ValueError("Invalid stopping epoch")
    if resume:
        if resume.resolve() != output.joinpath("last.pth").resolve() or not resume.is_file():
            raise ValueError("Resume requires this run's last.pth")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}")
    torch.set_num_threads(4)
    seed_all(config["seed"])
    device = torch.device(device)
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError("CUDA unavailable")
    records, val_records = prepare_records(config)
    if val_records:
        raise ValueError("Full-data training must not have a validation set")
    signature = run_signature(config)
    model = build_model(config).to(device)
    model.train()
    model.assert_frozen()
    if any(
        (name.startswith(("yolo_backbone.", "fusion.")) for name, _ in model.named_parameters())
    ):
        raise RuntimeError("Unexpected YOLO or dual-encoder fusion parameters")
    steps = math.ceil(len(records) / t["target_effective_batch"])
    report = {
        "event": "full_training_ready",
        "training_record_counts": dict(Counter((r[2] for r in records))),
        "train_records": len(records),
        "validation_count": 0,
        "max_epochs": t["max_epochs"],
        "steps_per_epoch": steps,
        "total_optimizer_steps": steps * t["max_epochs"],
        "parameter_counts": parameter_report(model),
        "initialization": "pretrained DINO; fresh downstream",
        "selected_checkpoint": "last.pth",
        "output": str(output),
    }
    if check_only:
        if resume:
            restore_checkpoint(resume, model, signature=signature)
        print(json.dumps(report), flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    lock_handle = (output / ".training.lock").open("a")
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not resume and any((p.name != ".training.lock" for p in output.iterdir())):
        raise FileExistsError(f"Run directory became nonempty: {output}")
    criterion = build_criterion(config, records).to(device)
    optimizer = build_adamw(model, learning_rate=t["learning_rate"], weight_decay=t["weight_decay"])
    scheduler = PolynomialWarmupScheduler(
        optimizer,
        total_steps=steps * t["max_epochs"],
        warmup_steps=steps * t["warmup_epochs"],
        warmup_start_factor=t["warmup_start_factor"],
        power=t["poly_power"],
        min_learning_rate=t["min_learning_rate"],
    )
    start = 1
    global_step = 0
    if resume:
        checkpoint = restore_checkpoint(
            resume, model, signature=signature, optimizer=optimizer, scheduler=scheduler
        )
        start = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        metrics = output / "epoch_metrics.csv"
        with (
            metrics.open(newline="", encoding="utf-8") if metrics.exists() else open("/dev/null")
        ) as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) == checkpoint["epoch"] - 1 and checkpoint.get("metrics_row"):
            append_metrics_atomic(metrics, checkpoint["metrics_row"])
            rows.append(checkpoint["metrics_row"])
        if len(rows) != checkpoint["epoch"] or int(rows[-1]["epoch"]) != checkpoint["epoch"]:
            raise ValueError("Checkpoint and metrics are inconsistent")
    else:
        (output / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        save_source_snapshot(output)
        write_json(
            output / "run_manifest.json",
            {
                **report,
                "signature": signature,
                "training_records": records,
                "validation_records": [],
                "diagnostic_run": config["diagnostics"]["train_limit"] is not None,
                "expected_source_weight": criterion.expected_source_weight,
            },
        )
    if start > stop + 1:
        raise ValueError("Requested stop is before the last completed epoch")
    print(json.dumps({**report, "event": "full_training_start", "next_epoch": start}), flush=True)
    dataset = AICDataset(
        records, image_size=config["data"]["image_size"], augmentation=config["augmentation"]
    )
    last_completed = start - 1
    try:
        for epoch in range(start, stop + 1):
            write_json(
                output / "status.json",
                {
                    "state": "running",
                    "last_epoch": last_completed,
                    "active_epoch": epoch,
                    "global_step": global_step,
                    "validation_enabled": False,
                },
            )
            loader = make_loader(
                dataset,
                batch_size=t["physical_batch_size"],
                workers=t["num_workers"],
                seed=config["seed"] + epoch,
                shuffle=True,
            )
            result = run_epoch(
                model,
                loader,
                criterion,
                device,
                config=config,
                epoch=epoch,
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
            )
            global_step = result["global_step"]
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "trainloss": result["loss_total"],
                "lr": scheduler.get_last_lr()[0],
                "train_seconds": result["seconds"],
                "peak_memory_gib": result["peak_memory_gib"],
            }
            for key in ("loss_ce", "loss_mask", "loss_dice", "loss_aux"):
                row["train_" + key] = result[key]
            for source in ("original", "trainadd"):
                row[source + "_count"] = result["source_counts"].get(source, 0)
                row[source + "_raw_loss"] = result["source_raw_loss"].get(source, 0.0)
            save_checkpoint(
                output / "last.pth",
                model,
                config=config,
                signature=signature,
                epoch=epoch,
                global_step=global_step,
                best_miou=None,
                best_epoch=None,
                bad_epochs=0,
                optimizer=optimizer,
                scheduler=scheduler,
                metrics_row=row,
            )
            append_metrics_atomic(output / "epoch_metrics.csv", row)
            last_completed = epoch
            print(json.dumps({"event": "epoch_complete", **row}), flush=True)
    except KeyboardInterrupt:
        write_json(
            output / "status.json",
            {
                "state": "paused",
                "last_epoch": last_completed,
                "validation_enabled": False,
                "resume_from": "last complete epoch",
            },
        )
        print("Interrupted: use last.pth to repeat the incomplete epoch.", flush=True)
        return
    state = "complete" if last_completed == t["max_epochs"] else "paused"
    write_json(
        output / "status.json",
        {
            "state": state,
            "last_epoch": last_completed,
            "global_step": global_step,
            "validation_enabled": False,
            "selected_checkpoint": "last.pth",
        },
    )
    print(
        json.dumps(
            {"event": "full_training_" + state, "last_epoch": last_completed, "output": str(output)}
        ),
        flush=True,
    )


# ==============================================================================
# 14. 路径设置、命令行与运行示例
# ==============================================================================


def save_source_snapshot(output):
    """记录实际执行的单文件哈希，便于追溯训练版本。"""
    source = Path(__file__).resolve()
    write_json(Path(output) / "source_hashes.json", {str(source): sha256(source)})


def read_names(path):
    """默认使用文末原始名单；也保留直接读取外部名单的能力。"""
    key = _SAMPLE_LIST_PATHS.get(str(path))
    text = EMBEDDED_LISTS[key] if key else Path(path).read_text(encoding="utf-8-sig")
    names = [line.strip() for line in text.splitlines() if line.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Empty or duplicate sample list: {path}")
    if any(Path(name).name != name or not name.endswith(".png") for name in names):
        raise ValueError(f"Invalid sample filename: {path}")
    return names


def sha256(path):
    """文件哈希；内置名单仍按原文本计算，以保持旧断点签名兼容。"""
    key = _SAMPLE_LIST_PATHS.get(str(path))
    if key:
        return hashlib.sha256(EMBEDDED_LISTS[key].encode("utf-8")).hexdigest()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_SAMPLE_LIST_PATHS = {
    DEFAULT_CONFIG["data"][key]: key for key in ("train_list", "val_list", "hard_list")
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, help="新训练输出目录")
    parser.add_argument(
        "--dino-weights", type=Path, help="本地 DINOv3 ViT-L/16 LVD1689M 预训练权重"
    )
    parser.add_argument("--images", type=Path, help="原始图像目录")
    parser.add_argument("--masks", type=Path, help="原始标注目录，官方标签0..8")
    parser.add_argument("--trainadd", type=Path, help="trainadd图像目录，复用原始标注")
    parser.add_argument("--resume", type=Path, help="恢复此训练目录的 last.pth")
    parser.add_argument("--stop-after-epoch", type=int, help="在指定轮末暂停，不改变学习率计划")
    parser.add_argument("--epochs", type=int, help="学习率计划总轮数，原版35")
    parser.add_argument("--workers", type=int, help="DataLoader进程数，原版4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-check", action="store_true", help="检查全部样本并打印计划")
    parser.add_argument("--check-only", action="store_true", help="构建模型并检查数据，不训练")
    parser.add_argument(
        "--smoke-test", action="store_true", help="8条样本×2轮，保持完整模型与1024分辨率"
    )
    args = parser.parse_args()

    config = deepcopy(DEFAULT_CONFIG)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        config = saved["config"]
        del saved
        config["training"]["output_dir"] = str(args.resume.resolve().parent)
    for value, group, key in [
        (args.output, "training", "output_dir"),
        (args.dino_weights, "model", "dino_weights"),
        (args.images, "data", "images_dir"),
        (args.masks, "data", "masks_dir"),
        (args.trainadd, "data", "hard_images_dir"),
    ]:
        if value is not None:
            config[group][key] = str(value.resolve())
    config["training"]["output_dir"] = str(Path(config["training"]["output_dir"]).resolve())
    _SAMPLE_LIST_PATHS.update({config["data"][key]: key for key in EMBEDDED_LISTS})
    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs
    if args.workers is not None:
        config["training"]["num_workers"] = args.workers
    if args.smoke_test:
        if not args.output and not args.resume:
            parser.error("短测需要独立的 --output 目录")
        config["diagnostics"]["train_limit"] = 8
        config["training"].update(max_epochs=2, warmup_epochs=0, log_every_steps=1)
    training = config["training"]
    if not 0 <= training["warmup_epochs"] < training["max_epochs"]:
        parser.error("总训练轮数必须大于预热轮数")
    if training["num_workers"] < 0:
        parser.error("workers不能为负数")
    if not Path(config["model"]["dino_weights"]).is_file():
        parser.error("找不到预训练权重，请设置 --dino-weights")
    validate_full_config(config)
    if args.data_check:
        records, val = prepare_records(config)
        print(
            json.dumps(
                {
                    "records": len(records),
                    "sources": dict(Counter(record[2] for record in records)),
                    "validation_records": len(val),
                    "epochs": training["max_epochs"],
                    "steps_per_epoch": math.ceil(len(records) / training["target_effective_batch"]),
                    "output": training["output_dir"],
                }
            )
        )
        return
    run_full_training(
        config,
        resume=args.resume.resolve() if args.resume else None,
        check_only=args.check_only,
        stop_after_epoch=args.stop_after_epoch,
        device=args.device,
    )


# ==============================================================================
# 附录 A. 原始样本名单（这里是数据，按原名单顺序保留）
# ==============================================================================

EMBEDDED_LISTS = {
    "train_list": "\n".join(
        """
        0001.png 0003.png 0004.png 0005.png 0006.png 0007.png 0011.png 0012.png 0013.png 0014.png 0016.png 0017.png
        0018.png 0019.png 0020.png 0022.png 0023.png 0024.png 0025.png 0026.png 0027.png 0029.png 0030.png 0033.png
        0034.png 0035.png 0036.png 0037.png 0038.png 0040.png 0044.png 0045.png 0047.png 0048.png 0050.png 0051.png
        0052.png 0053.png 0054.png 0055.png 0056.png 0057.png 0060.png 0062.png 0064.png 0065.png 0066.png 0067.png
        0069.png 0070.png 0071.png 0073.png 0074.png 0076.png 0077.png 0078.png 0079.png 0080.png 0081.png 0082.png
        0084.png 0086.png 0087.png 0088.png 0089.png 0091.png 0092.png 0093.png 0094.png 0095.png 0096.png 0097.png
        0098.png 0100.png 0101.png 0102.png 0103.png 0104.png 0105.png 0106.png 0109.png 0111.png 0112.png 0113.png
        0114.png 0115.png 0116.png 0117.png 0118.png 0119.png 0120.png 0121.png 0122.png 0123.png 0126.png 0127.png
        0128.png 0129.png 0130.png 0131.png 0132.png 0133.png 0134.png 0136.png 0138.png 0139.png 0142.png 0143.png
        0144.png 0145.png 0148.png 0149.png 0150.png 0152.png 0153.png 0156.png 0157.png 0158.png 0159.png 0161.png
        0162.png 0163.png 0164.png 0166.png 0167.png 0168.png 0170.png 0172.png 0173.png 0174.png 0176.png 0179.png
        0180.png 0181.png 0182.png 0183.png 0184.png 0185.png 0186.png 0187.png 0188.png 0190.png 0191.png 0192.png
        0193.png 0194.png 0195.png 0196.png 0197.png 0198.png 0199.png 0200.png 0201.png 0202.png 0203.png 0205.png
        0207.png 0208.png 0209.png 0210.png 0212.png 0213.png 0214.png 0215.png 0216.png 0217.png 0218.png 0219.png
        0220.png 0221.png 0222.png 0223.png 0225.png 0227.png 0228.png 0229.png 0230.png 0232.png 0233.png 0234.png
        0235.png 0237.png 0238.png 0239.png 0240.png 0241.png 0242.png 0245.png 0246.png 0247.png 0249.png 0251.png
        0252.png 0253.png 0254.png 0255.png 0256.png 0257.png 0258.png 0259.png 0261.png 0263.png 0264.png 0265.png
        0267.png 0268.png 0269.png 0271.png 0272.png 0273.png 0274.png 0275.png 0276.png 0277.png 0278.png 0279.png
        0280.png 0281.png 0282.png 0283.png 0284.png 0285.png 0286.png 0287.png 0289.png 0290.png 0291.png 0292.png
        0293.png 0294.png 0295.png 0296.png 0297.png 0298.png 0299.png 0300.png 0301.png 0302.png 0303.png 0304.png
        0306.png 0307.png 0308.png 0309.png 0310.png 0312.png 0313.png 0315.png 0316.png 0317.png 0318.png 0320.png
        0321.png 0322.png 0325.png 0326.png 0327.png 0328.png 0329.png 0330.png 0331.png 0332.png 0333.png 0334.png
        0335.png 0336.png 0337.png 0338.png 0340.png 0341.png 0342.png 0345.png 0348.png 0349.png 0351.png 0352.png
        0353.png 0354.png 0356.png 0358.png 0359.png 0360.png 0361.png 0363.png 0364.png 0365.png 0366.png 0368.png
        0369.png 0371.png 0372.png 0373.png 0374.png 0375.png 0376.png 0379.png 0380.png 0382.png 0383.png 0385.png
        0386.png 0387.png 0389.png 0390.png 0391.png 0392.png 0393.png 0394.png 0396.png 0397.png 0401.png 0402.png
        0403.png 0404.png 0405.png 0407.png 0409.png 0410.png 0411.png 0413.png 0415.png 0416.png 0417.png 0418.png
        0419.png 0420.png 0421.png 0422.png 0423.png 0424.png 0425.png 0427.png 0428.png 0431.png 0432.png 0433.png
        0434.png 0435.png 0437.png 0438.png 0439.png 0441.png 0443.png 0444.png 0445.png 0446.png 0447.png 0448.png
        0450.png 0451.png 0452.png 0454.png 0455.png 0456.png 0457.png 0458.png 0459.png 0461.png 0462.png 0463.png
        0464.png 0465.png 0467.png 0469.png 0470.png 0471.png 0472.png 0473.png 0474.png 0475.png 0476.png 0477.png
        0478.png 0479.png 0480.png 0481.png 0482.png 0483.png 0485.png 0487.png 0488.png 0490.png 0492.png 0493.png
        0494.png 0495.png 0496.png 0497.png 0499.png 0500.png 0502.png 0504.png 0505.png 0506.png 0507.png 0508.png
        0510.png 0513.png 0514.png 0516.png 0517.png 0518.png 0519.png 0520.png 0521.png 0522.png 0523.png 0524.png
        0525.png 0526.png 0527.png 0528.png 0529.png 0530.png 0533.png 0534.png 0535.png 0537.png 0538.png 0539.png
        0541.png 0543.png 0544.png 0545.png 0546.png 0547.png 0549.png 0550.png 0552.png 0553.png 0554.png 0555.png
        0557.png 0558.png 0559.png 0560.png 0561.png 0562.png 0563.png 0564.png 0565.png 0566.png 0567.png 0568.png
        0569.png 0570.png 0571.png 0572.png 0575.png 0578.png 0580.png 0581.png 0584.png 0585.png 0586.png 0587.png
        0588.png 0589.png 0592.png 0593.png 0594.png 0595.png 0597.png 0599.png 0600.png 0602.png 0603.png 0604.png
        0605.png 0607.png 0608.png 0610.png 0611.png 0612.png 0613.png 0614.png 0615.png 0616.png 0617.png 0618.png
        0619.png 0620.png 0621.png 0623.png 0624.png 0625.png 0626.png 0627.png 0628.png 0629.png 0630.png 0631.png
        0634.png 0635.png 0636.png 0637.png 0639.png 0640.png 0642.png 0643.png 0644.png 0645.png 0646.png 0649.png
        0651.png 0653.png 0655.png 0656.png 0657.png 0659.png 0660.png 0661.png 0662.png 0663.png 0664.png 0665.png
        0667.png 0668.png 0669.png 0670.png 0672.png 0673.png 0674.png 0675.png 0678.png 0679.png 0680.png 0682.png
        0683.png 0684.png 0685.png 0686.png 0687.png 0691.png 0693.png 0694.png 0695.png 0696.png 0697.png 0698.png
        0699.png 0702.png 0703.png 0704.png 0705.png 0706.png 0708.png 0709.png 0710.png 0711.png 0712.png 0713.png
        0714.png 0715.png 0716.png 0717.png 0718.png 0720.png 0721.png 0724.png 0726.png 0727.png 0728.png 0729.png
        0730.png 0731.png 0732.png 0733.png 0734.png 0735.png 0737.png 0738.png 0739.png 0740.png 0741.png 0742.png
        0743.png 0745.png 0748.png 0749.png 0750.png 0751.png 0752.png 0753.png 0755.png 0757.png 0758.png 0759.png
        0760.png 0761.png 0762.png 0763.png 0764.png 0765.png 0767.png 0768.png 0769.png 0770.png 0771.png 0772.png
        0774.png 0775.png 0776.png 0777.png 0778.png 0780.png 0781.png 0782.png 0783.png 0786.png 0787.png 0790.png
        0792.png 0794.png 0795.png 0796.png 0797.png 0799.png 0800.png 0802.png 0803.png 0804.png 0808.png 0809.png
        0810.png 0811.png 0812.png 0813.png 0814.png 0815.png 0816.png 0817.png 0818.png 0819.png 0820.png 0821.png
        0822.png 0823.png 0824.png 0825.png 0826.png 0829.png 0830.png 0831.png 0832.png 0833.png 0834.png 0835.png
        0836.png 0837.png 0838.png 0839.png 0840.png 0841.png 0842.png 0844.png 0846.png 0850.png 0851.png 0853.png
        0854.png 0855.png 0856.png 0858.png 0859.png 0860.png 0861.png 0863.png 0864.png 0865.png 0867.png 0868.png
        0869.png 0870.png 0871.png 0872.png 0874.png 0875.png 0876.png 0877.png 0878.png 0879.png 0880.png 0881.png
        0882.png 0883.png 0884.png 0885.png 0887.png 0888.png 0889.png 0891.png 0893.png 0894.png 0896.png 0897.png
        0898.png 0899.png 0900.png 0902.png 0903.png 0904.png 0905.png 0906.png 0907.png 0908.png 0909.png 0910.png
        0911.png 0912.png 0913.png 0915.png 0916.png 0917.png 0918.png 0920.png 0922.png 0923.png 0925.png 0927.png
        0928.png 0929.png 0931.png 0933.png 0934.png 0935.png 0936.png 0937.png 0938.png 0940.png 0942.png 0943.png
        0945.png 0946.png 0947.png 0948.png 0949.png 0950.png 0952.png 0953.png 0954.png 0955.png 0956.png 0957.png
        0958.png 0959.png 0960.png 0961.png 0962.png 0964.png 0965.png 0967.png 0968.png 0969.png 0970.png 0971.png
        0973.png 0974.png 0975.png 0976.png 0977.png 0979.png 0980.png 0981.png 0983.png 0984.png 0985.png 0987.png
        0988.png 0989.png 0990.png 0991.png 0992.png 0993.png 0995.png 0996.png 0997.png 0998.png 0999.png 1000.png
        1001.png 1002.png 1003.png 1004.png 1005.png 1006.png 1007.png 1008.png 1009.png 1010.png 1011.png 1012.png
        1013.png 1014.png 1015.png 1017.png 1020.png 1021.png 1023.png 1024.png 1026.png 1027.png 1029.png 1030.png
        1031.png 1032.png 1033.png 1035.png 1037.png 1038.png 1039.png 1040.png 1043.png 1044.png 1046.png 1047.png
        1048.png 1049.png 1050.png 1051.png 1052.png 1053.png 1054.png 1055.png 1057.png 1058.png 1059.png 1060.png
        1061.png 1062.png 1063.png 1065.png 1066.png 1067.png 1068.png 1069.png 1071.png 1072.png 1073.png 1074.png
        1076.png 1079.png 1080.png 1081.png 1084.png 1085.png 1086.png 1088.png 1089.png 1090.png 1091.png 1092.png
        1093.png 1094.png 1097.png 1099.png 1100.png 1101.png 1102.png 1103.png 1104.png 1105.png 1106.png 1107.png
        1108.png 1109.png 1110.png 1111.png 1112.png 1114.png 1115.png 1116.png 1117.png 1118.png 1119.png 1120.png
        1121.png 1122.png 1124.png 1125.png 1126.png 1129.png 1130.png 1131.png 1133.png 1135.png 1136.png 1137.png
        1138.png 1139.png 1140.png 1142.png 1143.png 1144.png 1145.png 1146.png 1147.png 1148.png 1149.png 1150.png
        1151.png 1152.png 1153.png 1154.png 1157.png 1158.png 1159.png 1160.png 1161.png 1162.png 1163.png 1164.png
        1165.png 1166.png 1168.png 1169.png 1170.png 1171.png 1172.png 1173.png 1174.png 1175.png 1176.png 1177.png
        1178.png 1179.png 1180.png 1182.png 1183.png 1184.png 1185.png 1187.png 1188.png 1189.png 1192.png 1198.png
        1199.png 1201.png 1202.png 1203.png 1204.png 1205.png 1207.png 1208.png 1209.png 1210.png 1211.png 1212.png
        1214.png 1215.png 1216.png 1217.png 1219.png 1220.png 1221.png 1222.png 1223.png 1224.png 1225.png 1226.png
        1227.png 1228.png 1229.png 1230.png 1231.png 1232.png 1233.png 1234.png 1236.png 1237.png 1238.png 1240.png
        1242.png 1244.png 1245.png 1246.png 1247.png 1248.png 1249.png 1250.png 1253.png 1256.png 1257.png 1260.png
        1261.png 1262.png 1263.png 1264.png 1265.png 1266.png 1269.png 1270.png 1271.png 1272.png 1273.png 1274.png
        1275.png 1276.png 1277.png 1278.png 1279.png 1280.png 1281.png 1283.png 1284.png 1285.png 1286.png 1287.png
        1288.png 1289.png 1290.png 1291.png 1292.png 1293.png 1294.png 1296.png 1297.png 1298.png 1299.png 1300.png
        1301.png 1302.png 1303.png 1304.png 1306.png 1308.png 1309.png 1310.png 1311.png 1313.png 1314.png 1315.png
        1317.png 1318.png 1319.png 1320.png 1323.png 1324.png 1325.png 1326.png 1327.png 1328.png 1329.png 1330.png
        1331.png 1333.png 1334.png 1335.png 1336.png 1337.png 1338.png 1339.png 1340.png 1342.png 1343.png 1344.png
        1345.png 1346.png 1347.png 1348.png 1349.png 1351.png 1353.png 1354.png 1355.png 1356.png 1357.png 1358.png
        1359.png 1360.png 1362.png 1363.png 1364.png 1365.png 1366.png 1367.png 1368.png 1369.png 1370.png 1371.png
        1373.png 1374.png 1375.png 1376.png 1377.png 1378.png 1379.png 1380.png 1381.png 1382.png 1385.png 1386.png
        1387.png 1388.png 1389.png 1390.png 1392.png 1393.png 1394.png 1395.png 1396.png 1397.png 1399.png 1401.png
        1404.png 1405.png 1406.png 1407.png 1409.png 1410.png 1411.png 1412.png 1413.png 1414.png 1415.png 1416.png
        1417.png 1418.png 1419.png 1420.png 1421.png 1422.png 1423.png 1424.png 1426.png 1427.png 1428.png 1429.png
        1430.png 1432.png 1435.png 1436.png 1437.png 1439.png 1440.png 1441.png 1442.png 1443.png 1448.png 1449.png
        1450.png 1452.png 1453.png 1454.png 1455.png 1456.png 1457.png 1458.png 1459.png 1460.png 1461.png 1463.png
        1465.png 1466.png 1467.png 1468.png 1470.png 1471.png 1472.png 1473.png 1474.png 1475.png 1477.png 1478.png
        1479.png 1480.png 1481.png 1482.png 1483.png 1484.png 1485.png 1486.png 1488.png 1489.png 1490.png 1491.png
        1492.png 1493.png 1494.png 1495.png 1496.png 1498.png 1499.png 1500.png 1502.png 1503.png 1506.png 1507.png
        1508.png 1511.png 1512.png 1513.png 1514.png 1515.png 1517.png 1518.png 1519.png 1520.png 1521.png 1522.png
        1523.png 1524.png 1526.png 1529.png 1530.png 1531.png 1532.png 1533.png 1534.png 1535.png 1536.png 1537.png
        1538.png 1540.png 1541.png 1542.png 1543.png 1544.png 1546.png 1547.png 1548.png 1549.png 1550.png 1551.png
        1553.png 1554.png 1555.png 1556.png 1557.png 1558.png 1559.png 1560.png 1562.png 1563.png 1564.png 1565.png
        1566.png 1568.png 1569.png 1570.png 1571.png 1572.png 1573.png 1574.png 1575.png 1576.png 1577.png 1578.png
        1579.png 1580.png 1581.png 1582.png 1583.png 1584.png 1585.png 1586.png 1588.png 1589.png 1590.png 1591.png
        1592.png 1593.png 1594.png 1595.png 1596.png 1598.png 1601.png 1602.png 1603.png 1604.png 1606.png 1608.png
        1609.png 1611.png 1612.png 1613.png 1614.png 1616.png 1617.png 1618.png 1619.png 1620.png 1621.png 1622.png
        1623.png 1624.png 1629.png 1630.png 1631.png 1635.png 1636.png 1637.png 1638.png 1640.png 1641.png 1642.png
        1643.png 1645.png 1646.png 1647.png 1648.png 1649.png 1651.png 1652.png 1653.png 1654.png 1655.png 1656.png
        1657.png 1659.png 1660.png 1661.png 1662.png 1663.png 1664.png 1665.png 1666.png 1667.png 1668.png 1669.png
        1670.png 1671.png 1672.png 1673.png 1674.png 1676.png 1677.png 1679.png 1680.png 1681.png 1682.png 1685.png
        1687.png 1688.png 1689.png 1690.png 1692.png 1693.png 1694.png 1695.png 1696.png 1697.png 1698.png 1699.png
        1700.png 1702.png 1704.png 1705.png 1706.png 1707.png 1708.png 1709.png 1710.png 1711.png 1712.png 1714.png
        1715.png 1716.png 1717.png 1719.png 1720.png 1722.png 1723.png 1724.png 1726.png 1727.png 1729.png 1730.png
        1731.png 1733.png 1734.png 1738.png 1739.png 1741.png 1742.png 1743.png 1744.png 1745.png 1746.png 1747.png
        1748.png 1749.png 1750.png 1751.png 1752.png 1753.png 1754.png 1756.png 1757.png 1758.png 1759.png 1760.png
        1761.png 1762.png 1763.png 1764.png 1767.png 1768.png 1769.png 1771.png 1772.png 1773.png 1774.png 1778.png
        1779.png 1780.png 1782.png 1783.png 1785.png 1787.png 1788.png 1789.png 1790.png 1791.png 1792.png 1794.png
        1795.png 1796.png 1797.png 1798.png 1799.png 1800.png 1803.png 1805.png 1806.png 1807.png 1808.png 1809.png
        1810.png 1812.png 1813.png 1815.png 1816.png 1817.png 1819.png 1820.png 1821.png 1825.png 1826.png 1827.png
        1829.png 1830.png 1831.png 1832.png 1833.png 1834.png 1835.png 1836.png 1837.png 1838.png 1839.png 1840.png
        1841.png 1842.png 1844.png 1845.png 1847.png 1848.png 1849.png 1850.png 1852.png 1853.png 1854.png 1855.png
        1856.png 1857.png 1858.png 1859.png 1860.png 1862.png 1863.png 1864.png 1866.png 1868.png 1870.png 1872.png
        1873.png 1874.png 1875.png 1876.png 1878.png 1879.png 1883.png 1885.png 1887.png 1888.png 1889.png 1891.png
        1892.png 1894.png 1895.png 1897.png 1898.png 1900.png 1902.png 1903.png 1904.png 1906.png 1908.png 1909.png
        1910.png 1911.png 1912.png 1914.png 1915.png 1918.png 1919.png 1920.png 1923.png 1924.png 1925.png 1926.png
        1927.png 1928.png 1929.png 1930.png 1933.png 1934.png 1935.png 1937.png 1939.png 1941.png 1942.png 1944.png
        1946.png 1947.png 1948.png 1949.png 1950.png 1952.png 1954.png 1955.png 1957.png 1958.png 1959.png 1960.png
        1963.png 1964.png 1965.png 1966.png 1968.png 1969.png 1970.png 1971.png 1972.png 1975.png 1976.png 1977.png
        1978.png 1979.png 1980.png 1981.png 1982.png 1983.png 1984.png 1985.png 1986.png 1987.png 1988.png 1990.png
        1991.png 1992.png 1993.png 1997.png 1999.png 2000.png 2001.png 2002.png 2004.png 2005.png 2006.png 2007.png
        2008.png 2009.png 2010.png 2011.png 2012.png 2014.png 2015.png 2016.png 2017.png 2018.png 2019.png 2020.png
        2021.png 2024.png 2025.png 2026.png 2027.png 2028.png 2030.png 2032.png 2033.png 2034.png 2035.png 2037.png
        2038.png 2039.png 2040.png 2041.png 2042.png 2043.png 2044.png 2045.png 2047.png 2048.png 2050.png 2052.png
        2053.png 2055.png 2056.png 2058.png 2059.png 2062.png 2063.png 2064.png 2065.png 2066.png 2067.png 2068.png
        2069.png 2070.png 2071.png 2072.png 2073.png 2074.png 2075.png 2076.png 2077.png 2078.png 2080.png 2081.png
        2083.png 2084.png 2085.png 2087.png 2089.png 2091.png 2092.png 2093.png 2094.png 2095.png 2096.png 2097.png
        2098.png 2100.png 2101.png 2102.png 2103.png 2104.png 2105.png 2106.png 2107.png 2108.png 2109.png 2112.png
        2114.png 2117.png 2118.png 2119.png 2120.png 2121.png 2122.png 2124.png 2125.png 2126.png 2127.png 2128.png
        2129.png 2130.png 2132.png 2133.png 2134.png 2135.png 2136.png 2137.png 2138.png 2139.png 2140.png 2142.png
        2143.png 2144.png 2146.png 2147.png 2148.png 2149.png 2151.png 2152.png 2153.png 2155.png 2157.png 2158.png
        2159.png 2160.png 2161.png 2162.png 2163.png 2165.png 2166.png 2167.png 2169.png 2170.png 2171.png 2172.png
        2173.png 2174.png 2175.png 2176.png 2177.png 2178.png 2180.png 2181.png 2183.png 2185.png 2188.png 2189.png
        2190.png 2191.png 2193.png 2196.png 2197.png 2199.png 2200.png 2201.png 2202.png 2203.png 2204.png 2205.png
        2207.png 2210.png 2211.png 2212.png 2213.png 2214.png 2217.png 2218.png 2219.png 2220.png 2221.png 2222.png
        2223.png 2224.png 2225.png 2226.png 2227.png 2228.png 2229.png 2232.png 2233.png 2234.png 2235.png 2236.png
        2237.png 2239.png 2242.png 2243.png 2245.png 2246.png 2247.png 2248.png 2249.png 2250.png 2253.png 2255.png
        2256.png 2257.png 2259.png 2260.png 2261.png 2262.png 2264.png 2265.png 2266.png 2267.png 2268.png 2269.png
        2270.png 2271.png 2272.png 2273.png 2274.png 2275.png 2277.png 2278.png 2279.png 2280.png 2282.png 2283.png
        2285.png 2286.png 2287.png 2289.png 2290.png 2291.png 2293.png 2296.png 2297.png 2298.png 2299.png 2300.png
        2301.png 2305.png 2307.png 2309.png 2310.png 2311.png 2312.png 2313.png 2314.png 2315.png 2316.png 2318.png
        2319.png 2320.png 2321.png 2323.png 2324.png 2325.png 2326.png 2327.png 2328.png 2329.png 2330.png 2331.png
        2332.png 2333.png 2334.png 2335.png 2336.png 2337.png 2338.png 2340.png 2341.png 2342.png 2343.png 2344.png
        2346.png 2348.png 2350.png 2351.png 2352.png 2353.png 2354.png 2355.png 2356.png 2358.png 2360.png 2362.png
        2363.png 2364.png 2365.png 2367.png 2368.png 2369.png 2370.png 2371.png 2372.png 2374.png 2375.png 2376.png
        2377.png 2378.png 2379.png 2380.png 2381.png 2382.png 2383.png 2385.png 2386.png 2387.png 2389.png 2390.png
        2391.png 2392.png 2393.png 2394.png 2395.png 2397.png 2398.png 2399.png 2400.png 2401.png 2402.png 2404.png
        2406.png 2407.png 2408.png 2409.png 2410.png 2412.png 2413.png 2415.png 2416.png 2418.png 2421.png 2422.png
        2425.png 2426.png 2427.png 2428.png 2431.png 2432.png 2433.png 2435.png 2436.png 2437.png 2439.png 2440.png
        2441.png 2442.png 2443.png 2444.png 2445.png 2446.png 2447.png 2453.png 2456.png 2457.png 2458.png 2459.png
        2461.png 2463.png 2464.png 2467.png 2469.png 2470.png 2471.png 2472.png 2473.png 2474.png 2475.png 2476.png
        2478.png 2479.png 2480.png 2481.png 2482.png 2484.png 2485.png 2486.png 2487.png 2488.png 2489.png 2490.png
        2491.png 2492.png 2498.png 2500.png 2502.png 2503.png 2504.png 2505.png 2506.png 2508.png 2509.png 2511.png
        2512.png 2513.png 2514.png 2515.png 2517.png 2518.png 2520.png 2521.png 2523.png 2526.png 2529.png 2530.png
        2531.png 2532.png 2534.png 2535.png 2536.png 2538.png 2539.png 2541.png 2543.png 2544.png 2545.png 2546.png
        2547.png 2550.png 2552.png 2553.png 2555.png 2556.png 2558.png 2560.png 2561.png 2562.png 2563.png 2564.png
        2565.png 2566.png 2567.png 2568.png 2569.png 2571.png 2572.png 2574.png 2575.png 2577.png 2578.png 2579.png
        2580.png 2581.png 2582.png 2583.png 2584.png 2586.png 2588.png 2590.png 2591.png 2592.png 2593.png 2595.png
        2597.png 2599.png 2600.png 2601.png 2602.png 2604.png 2605.png 2607.png 2608.png 2609.png 2610.png 2611.png
        2612.png 2613.png 2617.png 2618.png 2619.png 2620.png 2621.png 2622.png 2623.png 2624.png 2625.png 2626.png
        2627.png 2628.png 2629.png 2630.png 2631.png 2632.png 2633.png 2634.png 2635.png 2636.png 2637.png 2638.png
        2639.png 2640.png 2641.png 2642.png 2643.png 2644.png 2646.png 2647.png 2648.png 2649.png 2650.png 2651.png
        2653.png 2654.png 2655.png 2656.png 2657.png 2659.png 2660.png 2662.png 2663.png 2664.png 2665.png 2667.png
        2668.png 2669.png 2670.png 2671.png 2672.png 2673.png 2674.png 2675.png 2676.png 2677.png 2680.png 2681.png
        2682.png 2684.png 2685.png 2686.png 2687.png 2688.png 2692.png 2694.png 2695.png 2698.png 2699.png 2700.png
        2702.png 2703.png 2704.png 2705.png 2706.png 2708.png 2710.png 2711.png 2712.png 2713.png 2714.png 2716.png
        2717.png 2718.png 2719.png 2720.png 2721.png 2722.png 2723.png 2724.png 2725.png 2726.png 2728.png 2730.png
        2731.png 2732.png 2733.png 2734.png 2735.png 2737.png 2738.png 2740.png 2742.png 2744.png 2745.png 2746.png
        2747.png 2748.png 2749.png 2750.png 2753.png 2754.png 2756.png 2757.png 2758.png 2759.png 2760.png 2762.png
        2763.png 2765.png 2766.png 2767.png 2768.png 2769.png 2770.png 2771.png 2772.png 2773.png 2774.png 2775.png
        2778.png 2779.png 2780.png 2782.png 2783.png 2784.png 2785.png 2786.png 2787.png 2789.png 2790.png 2793.png
        2794.png 2795.png 2796.png 2797.png 2799.png 2800.png 2802.png 2803.png 2805.png 2806.png 2807.png 2808.png
        2810.png 2812.png 2813.png 2814.png 2815.png 2816.png 2817.png 2818.png 2819.png 2823.png 2826.png 2827.png
        2828.png 2829.png 2831.png 2832.png 2834.png 2835.png 2836.png 2838.png 2839.png 2840.png 2841.png 2842.png
        2844.png 2845.png 2846.png 2847.png 2848.png 2849.png 2850.png 2854.png 2855.png 2858.png 2859.png 2860.png
        2861.png 2862.png 2863.png 2864.png 2865.png 2866.png 2867.png 2868.png 2869.png 2870.png 2871.png 2872.png
        2873.png 2875.png 2876.png 2877.png 2878.png 2879.png 2880.png 2881.png 2882.png 2883.png 2884.png 2885.png
        2886.png 2887.png 2888.png 2889.png 2890.png 2891.png 2893.png 2894.png 2895.png 2896.png 2897.png 2899.png
        2900.png 2902.png 2903.png 2906.png 2907.png 2909.png 2910.png 2911.png 2912.png 2913.png 2915.png 2916.png
        2917.png 2918.png 2920.png 2921.png 2923.png 2924.png 2925.png 2926.png 2928.png 2929.png 2930.png 2933.png
        2934.png 2935.png 2937.png 2938.png 2940.png 2941.png 2943.png 2945.png 2947.png 2948.png 2950.png 2951.png
        2952.png 2954.png 2955.png 2956.png 2957.png 2958.png 2960.png 2961.png 2962.png 2963.png 2964.png 2966.png
        2967.png 2968.png 2969.png 2970.png 2971.png 2972.png 2975.png 2976.png 2977.png 2978.png 2979.png 2980.png
        2982.png 2983.png 2984.png 2985.png 2986.png 2987.png 2988.png 2989.png 2991.png 2992.png 2993.png 2994.png
        2995.png 2996.png 2997.png 2998.png 2999.png 3002.png 3003.png 3004.png 3005.png 3006.png 3007.png 3009.png
        3010.png 3011.png 3012.png 3014.png 3016.png 3017.png 3018.png 3019.png 3020.png 3021.png 3022.png 3023.png
        3025.png 3026.png 3027.png 3028.png 3029.png 3030.png 3032.png 3033.png 3035.png 3036.png 3037.png 3038.png
        3039.png 3040.png 3041.png 3043.png 3044.png 3045.png 3046.png 3047.png 3048.png 3049.png 3050.png 3051.png
        3054.png 3055.png 3056.png 3057.png 3058.png 3059.png 3060.png 3061.png 3062.png 3063.png 3064.png 3065.png
        3068.png 3069.png 3070.png 3071.png 3072.png 3075.png 3076.png 3078.png 3079.png 3080.png 3081.png 3082.png
        3083.png 3084.png 3085.png 3086.png 3087.png 3088.png 3090.png 3091.png 3095.png 3096.png 3097.png 3099.png
        3101.png 3102.png 3105.png 3106.png 3108.png 3109.png 3111.png 3112.png 3113.png 3114.png 3115.png 3117.png
        3118.png 3120.png 3121.png 3122.png 3123.png 3124.png 3125.png 3126.png 3128.png 3129.png 3130.png 3132.png
        3134.png 3135.png 3136.png 3137.png 3139.png 3140.png 3142.png 3143.png 3146.png 3149.png 3150.png 3151.png
        3152.png 3153.png 3154.png 3156.png 3157.png 3158.png 3159.png 3160.png 3161.png 3162.png 3163.png 3164.png
        3165.png 3166.png 3167.png 3168.png 3169.png 3171.png 3172.png 3173.png 3174.png 3175.png 3176.png 3177.png
        3178.png 3180.png 3181.png 3182.png 3183.png 3184.png 3185.png 3186.png 3188.png 3189.png 3192.png 3193.png
        3194.png 3195.png 3196.png 3197.png 3198.png 3199.png 3200.png 3202.png 3203.png 3204.png 3205.png 3206.png
        3208.png 3209.png 3213.png 3215.png 3216.png 3218.png 3220.png 3221.png 3222.png 3224.png 3225.png 3226.png
        3227.png 3228.png 3232.png 3235.png 3236.png 3237.png 3238.png 3239.png 3240.png 3241.png 3243.png 3244.png
        3245.png 3246.png 3247.png 3248.png 3249.png 3250.png 3251.png 3252.png 3254.png 3255.png 3256.png 3258.png
        3259.png 3260.png 3261.png 3262.png 3264.png 3265.png 3266.png 3267.png 3268.png 3269.png 3270.png 3272.png
        3273.png 3274.png 3276.png 3277.png 3279.png 3280.png 3281.png 3282.png 3283.png 3284.png 3285.png 3288.png
        3290.png 3293.png 3294.png 3295.png 3296.png 3297.png 3299.png 3300.png 3302.png 3303.png 3305.png 3306.png
        3307.png 3308.png 3309.png 3312.png 3313.png 3316.png 3317.png 3318.png 3319.png 3320.png 3321.png 3322.png
        3323.png 3324.png 3325.png 3326.png 3328.png 3329.png 3332.png 3333.png 3334.png 3335.png 3336.png 3337.png
        3338.png 3339.png 3340.png 3342.png 3343.png 3345.png 3346.png 3349.png 3350.png 3351.png 3352.png 3353.png
        3354.png 3355.png 3358.png 3359.png 3360.png 3361.png 3362.png 3363.png 3364.png 3365.png 3366.png 3367.png
        3368.png 3371.png 3374.png 3377.png 3378.png 3381.png 3382.png 3383.png 3385.png 3386.png 3388.png 3389.png
        3390.png 3393.png 3394.png 3395.png 3396.png 3397.png 3398.png 3399.png 3400.png 3402.png 3404.png 3405.png
        3406.png 3407.png 3408.png 3409.png 3410.png 3412.png 3413.png 3414.png 3415.png 3416.png 3417.png 3418.png
        3419.png 3420.png 3421.png 3422.png 3423.png 3424.png 3425.png 3427.png 3429.png 3430.png 3432.png 3433.png
        3435.png 3436.png 3437.png 3438.png 3439.png 3440.png 3441.png 3442.png 3443.png 3444.png 3446.png 3447.png
        3448.png 3449.png 3450.png 3451.png 3452.png 3453.png 3454.png 3455.png 3456.png 3458.png 3459.png 3460.png
        3461.png 3462.png 3463.png 3466.png 3467.png 3468.png 3469.png 3470.png 3471.png 3472.png 3473.png 3474.png
        3475.png 3476.png 3477.png 3478.png 3479.png 3480.png 3481.png 3485.png 3486.png 3488.png 3489.png 3490.png
        3493.png 3494.png 3496.png 3497.png 3498.png 3499.png 3500.png 3501.png 3502.png 3503.png 3504.png 3505.png
        3507.png 3508.png 3510.png 3513.png 3514.png 3515.png 3516.png 3517.png 3519.png 3520.png 3521.png 3522.png
        3524.png 3525.png 3526.png 3528.png 3529.png 3531.png 3532.png 3533.png 3534.png 3535.png 3538.png 3539.png
        3541.png 3542.png 3543.png 3544.png 3546.png 3547.png 3549.png 3550.png 3551.png 3552.png 3553.png 3554.png
        3556.png 3557.png 3558.png 3559.png 3560.png 3562.png 3563.png 3564.png 3565.png 3566.png 3567.png 3569.png
        3570.png 3572.png 3573.png 3575.png 3576.png 3578.png 3580.png 3581.png 3582.png 3583.png 3584.png 3585.png
        3586.png 3588.png 3589.png 3590.png 3592.png 3593.png 3594.png 3595.png 3596.png 3598.png 3599.png 3600.png
        3601.png 3602.png 3603.png 3604.png 3605.png 3606.png 3607.png 3608.png 3609.png 3610.png 3611.png 3612.png
        3613.png 3614.png 3615.png 3616.png 3617.png 3618.png 3620.png 3621.png 3622.png 3624.png 3625.png 3626.png
        3627.png 3628.png 3629.png 3630.png 3631.png 3632.png 3633.png 3634.png 3635.png 3636.png 3637.png 3638.png
        3640.png 3642.png 3643.png 3644.png 3646.png 3649.png 3650.png 3651.png 3653.png 3654.png 3655.png 3656.png
        3658.png 3659.png 3661.png 3662.png 3664.png 3665.png 3666.png 3667.png 3668.png 3671.png 3673.png 3674.png
        3675.png 3676.png 3677.png 3678.png 3679.png 3680.png 3682.png 3683.png 3684.png 3685.png 3686.png 3687.png
        3688.png 3689.png 3690.png 3691.png 3692.png 3695.png 3696.png 3697.png 3699.png 3700.png 3701.png 3702.png
        3704.png 3705.png 3706.png 3707.png 3708.png 3709.png 3710.png 3715.png 3716.png 3717.png 3718.png 3719.png
        3720.png 3721.png 3722.png 3723.png 3725.png 3726.png 3727.png 3728.png 3729.png 3731.png 3732.png 3733.png
        3734.png 3735.png 3736.png 3737.png 3738.png 3740.png 3741.png 3742.png 3743.png 3745.png 3749.png 3750.png
        3751.png 3752.png 3753.png 3754.png 3755.png 3756.png 3757.png 3758.png 3759.png 3762.png 3763.png 3764.png
        3765.png 3766.png 3767.png 3768.png 3769.png 3770.png 3773.png 3774.png 3776.png 3778.png 3779.png 3780.png
        3781.png 3782.png 3783.png 3784.png 3786.png 3788.png 3789.png 3790.png 3791.png 3792.png 3793.png 3794.png
        3795.png 3797.png 3798.png 3799.png 3800.png 3801.png 3802.png 3803.png 3804.png 3805.png 3806.png 3807.png
        3808.png 3809.png 3811.png 3813.png 3814.png 3815.png 3816.png 3818.png 3819.png 3820.png 3821.png 3822.png
        3823.png 3824.png 3825.png 3826.png 3827.png 3828.png 3829.png 3830.png 3832.png 3833.png 3836.png 3837.png
        3838.png 3840.png 3841.png 3842.png 3843.png 3844.png 3845.png 3847.png 3848.png 3849.png 3850.png 3852.png
        3853.png 3855.png 3857.png 3858.png 3859.png 3860.png 3861.png 3862.png 3863.png 3864.png 3866.png 3867.png
        3868.png 3869.png 3870.png 3872.png 3873.png 3874.png 3875.png 3876.png 3877.png 3878.png 3879.png 3880.png
        3881.png 3882.png 3883.png 3884.png 3885.png 3886.png 3887.png 3888.png 3890.png 3891.png 3895.png 3896.png
        3898.png 3899.png 3900.png 3901.png 3902.png 3903.png 3904.png 3905.png 3906.png 3907.png 3908.png 3910.png
        3911.png 3913.png 3915.png 3917.png 3920.png 3923.png 3924.png 3925.png 3928.png 3929.png 3930.png 3931.png
        3932.png 3933.png 3934.png 3935.png 3936.png 3938.png 3939.png 3940.png 3941.png 3942.png 3943.png 3944.png
        3945.png 3947.png 3948.png 3949.png 3950.png 3951.png 3952.png 3953.png 3955.png 3957.png 3959.png 3961.png
        3963.png 3964.png 3967.png 3968.png 3969.png 3970.png 3971.png 3972.png 3974.png 3975.png 3976.png 3977.png
        3979.png 3980.png 3981.png 3982.png 3983.png 3984.png 3986.png 3988.png 3989.png 3991.png 3992.png 3993.png
        3994.png 3995.png 3996.png 3997.png 3998.png 3999.png 4001.png 4002.png 4003.png 4004.png 4005.png 4006.png
        4007.png 4008.png 4009.png 4010.png 4011.png 4012.png 4013.png 4014.png 4015.png 4016.png 4017.png 4020.png
        4021.png 4023.png 4024.png 4025.png 4026.png 4027.png 4028.png 4029.png 4030.png 4031.png 4033.png 4034.png
        4035.png 4036.png 4037.png 4039.png 4040.png 4041.png 4042.png 4043.png 4044.png 4045.png 4046.png 4048.png
        4049.png 4050.png 4051.png 4052.png 4053.png 4054.png 4055.png 4056.png 4057.png 4058.png 4059.png 4060.png
        4062.png 4063.png 4064.png 4066.png 4067.png 4068.png 4069.png 4070.png 4071.png 4072.png 4075.png 4076.png
        4077.png 4078.png 4079.png 4080.png 4081.png 4083.png 4084.png 4085.png 4086.png 4087.png 4088.png 4089.png
        4090.png 4091.png 4092.png 4093.png 4095.png 4097.png 4098.png 4099.png 4100.png 4101.png 4102.png 4104.png
        4105.png 4106.png 4107.png 4108.png 4110.png 4111.png 4112.png 4114.png 4115.png 4116.png 4117.png 4118.png
        4119.png 4120.png 4121.png 4122.png 4123.png 4124.png 4125.png 4126.png 4127.png 4128.png 4129.png 4130.png
        4131.png 4132.png 4133.png 4135.png 4136.png 4138.png 4139.png 4141.png 4142.png 4143.png 4146.png 4147.png
        4149.png 4151.png 4152.png 4153.png 4155.png 4156.png 4157.png 4159.png 4160.png 4161.png 4162.png 4164.png
        4165.png 4166.png 4167.png 4169.png 4170.png 4172.png 4173.png 4174.png 4176.png 4177.png 4178.png 4179.png
        4180.png 4181.png 4182.png 4183.png 4184.png 4186.png 4187.png 4188.png 4189.png 4190.png 4191.png 4192.png
        4193.png 4194.png 4195.png 4197.png 4198.png 4199.png 4200.png 4201.png 4202.png 4204.png 4205.png 4206.png
        4207.png 4208.png 4209.png 4211.png 4212.png 4213.png 4214.png 4215.png 4216.png 4217.png 4218.png 4220.png
        4221.png 4224.png 4225.png 4226.png 4227.png 4228.png 4229.png 4231.png 4232.png 4233.png 4234.png 4236.png
        4237.png 4238.png 4240.png 4244.png 4245.png 4246.png 4247.png 4249.png 4250.png 4251.png 4252.png 4254.png
        4255.png 4257.png 4259.png 4260.png 4261.png 4262.png 4263.png 4265.png 4266.png 4267.png 4268.png 4270.png
        4272.png 4273.png 4274.png 4275.png 4278.png 4279.png 4280.png 4281.png 4282.png 4283.png 4284.png 4285.png
        4286.png 4287.png 4288.png 4290.png 4291.png 4292.png 4293.png 4295.png 4296.png 4297.png 4298.png 4300.png
        4301.png 4302.png 4303.png 4304.png 4305.png 4306.png 4307.png 4309.png 4310.png 4312.png 4314.png 4315.png
        4316.png 4320.png 4321.png 4322.png 4323.png 4324.png 4326.png 4328.png 4329.png 4330.png 4332.png 4333.png
        4334.png 4335.png 4336.png 4337.png 4341.png 4342.png 4343.png 4345.png 4346.png 4348.png 4350.png 4351.png
        4353.png 4354.png 4355.png 4356.png 4357.png 4358.png 4359.png 4360.png 4361.png 4362.png 4363.png 4364.png
        4365.png 4366.png 4367.png 4368.png 4369.png 4370.png 4371.png 4372.png 4375.png 4377.png 4379.png 4381.png
        4382.png 4383.png 4384.png 4385.png 4386.png 4387.png 4388.png 4390.png 4393.png 4396.png 4397.png 4398.png
        4402.png 4403.png 4404.png 4406.png 4408.png 4409.png 4411.png 4412.png 4413.png 4415.png 4416.png 4417.png
        4418.png 4420.png 4421.png 4422.png 4427.png 4429.png 4430.png 4431.png 4432.png 4433.png 4435.png 4436.png
        4437.png 4438.png 4439.png 4440.png 4441.png 4442.png 4443.png 4444.png 4445.png 4446.png 4448.png 4450.png
        4451.png 4452.png 4453.png 4454.png 4455.png 4456.png 4457.png 4458.png 4459.png 4460.png 4461.png 4462.png
        4463.png 4464.png 4465.png 4466.png 4467.png 4468.png 4469.png 4470.png 4471.png 4472.png 4473.png 4474.png
        4475.png 4477.png 4478.png 4479.png 4480.png 4481.png 4482.png 4484.png 4485.png 4487.png 4488.png 4489.png
        4490.png 4491.png 4492.png 4494.png 4495.png 4496.png 4497.png 4498.png 4499.png 4500.png 4501.png 4502.png
        4503.png 4504.png 4505.png 4506.png 4509.png 4510.png 4512.png 4513.png 4514.png 4516.png 4518.png 4519.png
        4520.png 4521.png 4522.png 4524.png 4526.png 4528.png 4529.png 4534.png 4535.png 4536.png 4537.png 4538.png
        4539.png 4540.png 4541.png 4542.png 4543.png 4544.png 4545.png 4546.png 4548.png 4549.png 4550.png 4551.png
        4553.png 4554.png 4555.png 4556.png 4557.png 4559.png 4560.png 4563.png 4566.png 4567.png 4568.png 4569.png
        4570.png 4571.png 4573.png 4575.png 4576.png 4577.png 4578.png 4579.png 4582.png 4583.png 4584.png 4585.png
        4586.png 4588.png 4589.png 4590.png 4591.png 4592.png 4593.png 4594.png 4595.png 4596.png 4597.png 4598.png
        4599.png 4600.png 4601.png 4602.png 4605.png 4606.png 4608.png 4609.png 4611.png 4613.png 4614.png 4615.png
        4616.png 4617.png 4618.png 4620.png 4622.png 4623.png 4624.png 4625.png 4626.png 4627.png 4628.png 4629.png
        4630.png 4631.png 4632.png 4633.png 4634.png 4639.png 4640.png 4641.png 4642.png 4644.png 4645.png 4646.png
        4647.png 4649.png 4650.png 4651.png 4652.png 4653.png 4654.png 4655.png 4656.png 4658.png 4659.png 4660.png
        4661.png 4663.png 4665.png 4667.png 4668.png 4669.png 4670.png 4671.png 4672.png 4674.png 4675.png 4676.png
        4677.png 4678.png 4679.png 4680.png 4683.png 4685.png 4688.png 4689.png 4691.png 4692.png 4693.png 4694.png
        4695.png 4696.png 4697.png 4698.png 4699.png 4701.png 4702.png 4703.png 4704.png 4705.png 4706.png 4707.png
        4709.png 4710.png 4711.png 4712.png 4713.png 4714.png 4715.png 4716.png 4717.png 4720.png 4721.png 4722.png
        4723.png 4724.png 4727.png 4728.png 4729.png 4730.png 4731.png 4732.png 4734.png 4736.png 4737.png 4738.png
        4739.png 4740.png 4741.png 4742.png 4743.png 4744.png 4746.png 4748.png 4750.png 4751.png 4752.png 4753.png
        4754.png 4756.png 4758.png 4759.png 4761.png 4762.png 4763.png 4765.png 4766.png 4768.png 4769.png 4771.png
        4772.png 4773.png 4774.png 4775.png 4776.png 4777.png 4778.png 4779.png 4780.png 4781.png 4782.png 4783.png
        4785.png 4786.png 4787.png 4788.png 4789.png 4790.png 4791.png 4793.png 4794.png 4795.png 4797.png 4798.png
        4799.png 4800.png 4801.png 4802.png 4803.png 4804.png 4805.png 4806.png 4807.png 4808.png 4809.png 4810.png
        4811.png 4812.png 4813.png 4814.png 4815.png 4816.png 4817.png 4818.png 4819.png 4820.png 4822.png 4823.png
        4825.png 4826.png 4827.png 4828.png 4830.png 4833.png 4834.png 4836.png 4838.png 4839.png 4840.png 4841.png
        4842.png 4843.png 4844.png 4846.png 4847.png 4848.png 4850.png 4851.png 4852.png 4853.png 4854.png 4855.png
        4856.png 4859.png 4860.png 4861.png 4863.png 4865.png 4867.png 4868.png 4870.png 4872.png 4873.png 4874.png
        4876.png 4877.png 4878.png 4879.png 4880.png 4883.png 4884.png 4885.png 4886.png 4888.png 4889.png 4891.png
        4892.png 4893.png 4894.png 4895.png 4896.png 4897.png 4898.png 4900.png 4901.png 4902.png 4904.png 4905.png
        4906.png 4907.png 4908.png 4910.png 4911.png 4912.png 4913.png 4914.png 4915.png 4916.png 4917.png 4919.png
        4920.png 4921.png 4922.png 4923.png 4924.png 4925.png 4926.png 4927.png 4928.png 4929.png 4930.png 4931.png
        4932.png 4933.png 4934.png 4936.png 4937.png 4940.png 4941.png 4942.png 4943.png 4944.png 4947.png 4949.png
        4951.png 4952.png 4953.png 4954.png 4955.png 4957.png 4958.png 4959.png 4960.png 4967.png 4968.png 4969.png
        4970.png 4971.png 4973.png 4974.png 4975.png 4976.png 4977.png 4979.png 4982.png 4983.png 4984.png 4985.png
        4987.png 4988.png 4989.png 4990.png 4992.png 4993.png 4994.png 4996.png 4997.png 4998.png 4999.png 5001.png
        5002.png 5003.png 5004.png 5005.png 5006.png 5008.png 5009.png 5015.png 5019.png 5020.png 5021.png 5023.png
        5025.png 5026.png 5027.png 5028.png 5029.png 5031.png 5033.png 5034.png 5035.png 5036.png 5038.png 5040.png
        5041.png 5044.png 5045.png 5046.png 5048.png 5049.png 5050.png 5051.png 5052.png 5053.png 5054.png 5055.png
        5056.png 5059.png 5061.png 5062.png 5063.png 5064.png 5067.png 5068.png 5069.png 5070.png 5073.png 5074.png
        5075.png 5076.png 5077.png 5079.png 5081.png 5082.png 5083.png 5084.png 5085.png 5086.png 5089.png 5091.png
        5093.png 5094.png 5095.png 5097.png 5098.png 5099.png 5100.png 5101.png 5102.png 5103.png 5104.png 5106.png
        5107.png 5109.png 5110.png 5111.png 5112.png 5113.png 5114.png 5115.png 5117.png 5118.png 5119.png 5121.png
        5123.png 5124.png 5125.png 5126.png 5127.png 5128.png 5130.png 5131.png 5132.png 5133.png 5134.png 5136.png
        5137.png 5138.png 5139.png 5140.png 5141.png 5142.png 5144.png 5145.png 5146.png 5147.png 5149.png 5150.png
        5151.png 5152.png 5153.png 5154.png 5155.png 5156.png 5157.png 5158.png 5159.png 5160.png 5162.png 5163.png
        5164.png 5165.png 5166.png 5167.png 5168.png 5169.png 5170.png 5171.png 5172.png 5173.png 5174.png 5175.png
        5176.png 5177.png 5180.png 5181.png 5182.png 5183.png 5186.png 5187.png 5188.png 5189.png 5192.png 5193.png
        5194.png 5195.png 5196.png 5197.png 5198.png 5199.png 5200.png 5202.png 5203.png 5204.png 5205.png 5206.png
        5207.png 5208.png 5209.png 5210.png 5211.png 5212.png 5213.png 5214.png 5215.png 5217.png 5218.png 5219.png
        5220.png 5222.png 5223.png 5225.png 5228.png 5231.png 5232.png 5233.png 5235.png 5237.png 5238.png 5239.png
        5240.png 5241.png 5243.png 5245.png 5246.png 5248.png 5249.png 5250.png 5251.png 5252.png 5253.png 5254.png
        5255.png 5256.png 5257.png 5259.png 5261.png 5262.png 5263.png 5264.png 5265.png 5266.png 5267.png 5269.png
        5270.png 5271.png 5272.png 5275.png 5277.png 5278.png 5279.png 5280.png 5281.png 5282.png 5283.png 5284.png
        5285.png 5286.png 5287.png 5288.png 5289.png 5290.png 5291.png 5292.png 5293.png 5294.png 5295.png 5297.png
        5298.png 5299.png 5302.png 5303.png 5304.png 5305.png 5306.png 5307.png 5308.png 5309.png 5310.png 5311.png
        5312.png 5315.png 5316.png 5317.png 5318.png 5319.png 5321.png 5323.png 5324.png 5325.png 5327.png 5329.png
        5330.png 5331.png 5333.png 5335.png 5336.png 5338.png 5339.png 5340.png 5341.png 5343.png 5344.png 5347.png
        5350.png 5353.png 5354.png 5355.png 5356.png 5357.png 5358.png 5360.png 5361.png 5362.png 5363.png 5364.png
        5365.png 5368.png 5369.png 5370.png 5371.png 5373.png 5374.png 5375.png 5376.png 5377.png 5379.png 5380.png
        5383.png 5384.png 5385.png 5389.png 5390.png 5391.png 5392.png 5394.png 5395.png 5396.png 5398.png 5400.png
        5401.png 5402.png 5403.png 5405.png 5406.png 5407.png 5410.png 5412.png 5413.png 5415.png 5416.png 5417.png
        5419.png 5422.png 5424.png 5425.png 5426.png 5427.png 5428.png 5429.png 5430.png 5432.png 5433.png 5434.png
        5435.png 5436.png 5437.png 5438.png 5440.png 5441.png 5442.png 5443.png 5446.png 5449.png 5451.png 5452.png
        5453.png 5454.png 5455.png 5456.png 5457.png 5458.png 5459.png 5460.png 5461.png 5462.png 5463.png 5464.png
        5465.png 5466.png 5467.png 5469.png 5470.png 5471.png 5472.png 5473.png 5474.png 5476.png 5477.png 5478.png
        5480.png 5481.png 5482.png 5483.png 5485.png 5486.png 5487.png 5489.png 5491.png 5492.png 5493.png 5496.png
        5498.png 5499.png 5500.png 5501.png 5502.png 5503.png 5504.png 5505.png 5507.png 5508.png 5510.png 5511.png
        5512.png 5513.png 5514.png 5516.png 5517.png 5518.png 5519.png 5520.png 5521.png 5522.png 5523.png 5524.png
        5527.png 5528.png 5529.png 5530.png 5531.png 5532.png 5533.png 5537.png 5539.png 5540.png 5541.png 5543.png
        5546.png 5547.png 5548.png 5549.png 5550.png 5551.png 5552.png 5553.png 5554.png 5555.png 5556.png 5557.png
        5560.png 5561.png 5562.png 5563.png 5564.png 5565.png 5566.png 5567.png 5568.png 5569.png 5571.png 5572.png
        5573.png 5574.png 5577.png 5579.png 5580.png 5581.png 5582.png 5585.png 5586.png 5587.png 5589.png 5590.png
        5591.png 5592.png 5594.png 5596.png 5598.png 5599.png 5600.png 5602.png 5603.png 5604.png 5605.png 5606.png
        5607.png 5608.png 5609.png 5610.png 5611.png 5614.png 5615.png 5616.png 5619.png 5624.png 5626.png 5627.png
        5628.png 5629.png 5631.png 5632.png 5633.png 5634.png 5635.png 5636.png 5637.png 5638.png 5639.png 5641.png
        5642.png 5643.png 5645.png 5646.png 5647.png 5648.png 5649.png 5650.png 5652.png 5653.png 5655.png 5656.png
        5657.png 5658.png 5659.png 5660.png 5662.png 5663.png 5666.png 5667.png 5669.png 5670.png 5671.png 5672.png
        5674.png 5675.png 5676.png 5677.png 5678.png 5679.png 5680.png 5682.png 5684.png 5685.png 5687.png 5688.png
        5689.png 5690.png 5691.png 5692.png 5693.png 5694.png 5695.png 5696.png 5697.png 5698.png 5699.png 5700.png
        5701.png 5703.png 5704.png 5705.png 5706.png 5707.png 5708.png 5710.png 5711.png 5712.png 5714.png 5715.png
        5716.png 5717.png 5720.png 5721.png 5722.png 5723.png 5724.png 5725.png 5726.png 5727.png 5729.png 5730.png
        5731.png 5735.png 5736.png 5737.png 5738.png 5739.png 5741.png 5742.png 5743.png 5744.png 5745.png 5747.png
        5748.png 5749.png 5750.png 5752.png 5753.png 5754.png 5755.png 5756.png 5760.png 5761.png 5762.png 5764.png
        5765.png 5766.png 5768.png 5772.png 5773.png 5774.png 5775.png 5777.png 5778.png 5780.png 5781.png 5782.png
        5783.png 5784.png 5786.png 5787.png 5788.png 5790.png 5792.png 5793.png 5794.png 5795.png 5798.png 5799.png
        5800.png 5801.png 5803.png 5804.png 5806.png 5807.png 5809.png 5810.png 5811.png 5813.png 5814.png 5815.png
        5816.png 5818.png 5819.png 5820.png 5821.png 5823.png 5824.png 5825.png 5826.png 5827.png 5828.png 5830.png
        5832.png 5833.png 5835.png 5837.png 5838.png 5839.png 5840.png 5841.png 5842.png 5843.png 5844.png 5846.png
        5847.png 5848.png 5849.png 5854.png 5855.png 5856.png 5857.png 5858.png 5859.png 5860.png 5861.png 5863.png
        5865.png 5866.png 5867.png 5868.png 5869.png 5871.png 5872.png 5873.png 5875.png 5876.png 5877.png 5878.png
        5879.png 5880.png 5882.png 5884.png 5885.png 5886.png 5887.png 5888.png 5889.png 5890.png 5891.png 5892.png
        5894.png 5895.png 5896.png 5897.png 5898.png 5900.png 5901.png 5902.png 5903.png 5905.png 5906.png 5908.png
        5909.png 5910.png 5911.png 5912.png 5913.png 5914.png 5915.png 5916.png 5917.png 5918.png 5922.png 5923.png
        5924.png 5925.png 5927.png 5928.png 5929.png 5931.png 5932.png 5936.png 5937.png 5938.png 5939.png 5940.png
        5942.png 5943.png 5944.png 5945.png 5946.png 5947.png 5948.png 5949.png 5950.png 5951.png 5952.png 5953.png
        5954.png 5955.png 5956.png 5957.png 5958.png 5960.png 5963.png 5964.png 5965.png 5966.png 5967.png 5970.png
        5971.png 5972.png 5975.png 5976.png 5977.png 5978.png 5979.png 5980.png 5984.png 5985.png 5986.png 5987.png
        5988.png 5989.png 5990.png 5991.png 5992.png 5993.png 5994.png 5995.png 5997.png 5998.png 6000.png 6002.png
        6004.png 6005.png 6006.png 6007.png 6008.png 6009.png 6010.png 6013.png 6014.png 6015.png 6016.png 6018.png
        6019.png 6020.png 6021.png 6023.png 6024.png 6025.png 6026.png 6027.png 6028.png 6031.png 6032.png 6033.png
        6034.png 6035.png 6037.png 6038.png 6039.png 6040.png 6041.png 6043.png 6044.png 6046.png 6047.png 6049.png
        6050.png 6051.png 6052.png 6053.png 6054.png 6056.png 6057.png 6060.png 6061.png 6062.png 6063.png 6064.png
        6065.png 6066.png 6067.png 6070.png 6071.png 6073.png 6074.png 6076.png 6077.png 6078.png 6080.png 6081.png
        6082.png 6083.png 6084.png 6085.png 6086.png 6087.png 6090.png 6091.png 6092.png 6093.png 6094.png 6096.png
        6097.png 6098.png 6099.png 6100.png 6101.png 6102.png 6105.png 6106.png 6108.png 6109.png 6110.png 6111.png
        6114.png 6115.png 6116.png 6117.png 6118.png 6120.png 6121.png 6124.png 6125.png 6127.png 6128.png 6129.png
        6130.png 6131.png 6132.png 6133.png 6135.png 6136.png 6137.png 6138.png 6139.png 6140.png 6141.png 6142.png
        6143.png 6144.png 6145.png 6146.png 6148.png 6150.png 6152.png 6153.png 6154.png 6156.png 6157.png 6158.png
        6159.png 6160.png 6161.png 6162.png 6163.png 6164.png 6165.png 6166.png 6167.png 6168.png 6171.png 6172.png
        6173.png 6174.png 6175.png 6176.png 6177.png 6178.png 6179.png 6180.png 6181.png 6182.png 6184.png 6185.png
        6186.png 6187.png 6188.png 6190.png 6191.png 6192.png 6193.png 6194.png 6195.png 6196.png 6197.png 6198.png
        6199.png 6200.png 6201.png 6202.png 6203.png 6204.png 6205.png 6206.png 6207.png 6208.png 6209.png 6210.png
        6212.png 6214.png 6215.png 6216.png 6217.png 6218.png 6220.png 6221.png 6222.png 6224.png 6227.png 6228.png
        6230.png 6231.png 6232.png 6233.png 6234.png 6236.png 6237.png 6238.png 6239.png 6241.png 6242.png 6243.png
        6244.png 6245.png 6246.png 6247.png 6248.png 6249.png 6251.png 6252.png 6253.png 6254.png 6255.png 6256.png
        6257.png 6259.png 6260.png 6261.png 6262.png 6263.png 6264.png 6265.png 6266.png 6267.png 6269.png 6270.png
        6271.png 6272.png 6273.png 6275.png 6276.png 6277.png 6278.png 6279.png 6280.png 6281.png 6282.png 6283.png
        6284.png 6285.png 6287.png 6288.png 6289.png 6290.png 6291.png 6293.png 6294.png 6295.png 6296.png 6297.png
        6298.png 6299.png 6300.png 6302.png 6303.png 6305.png 6306.png 6307.png 6308.png 6309.png 6310.png 6311.png
        6312.png 6313.png 6314.png 6315.png 6317.png 6318.png 6319.png 6320.png 6321.png 6322.png 6323.png 6324.png
        6325.png 6326.png 6327.png 6328.png 6329.png 6330.png 6331.png 6332.png 6333.png 6335.png 6337.png 6338.png
        6339.png 6340.png 6341.png 6342.png 6343.png 6344.png 6347.png 6348.png 6349.png 6350.png 6351.png 6352.png
        6353.png 6354.png 6355.png 6356.png 6357.png 6359.png 6361.png 6363.png 6364.png 6365.png 6366.png 6368.png
        6369.png 6370.png 6371.png 6372.png 6375.png 6376.png 6377.png 6378.png 6380.png 6382.png 6383.png 6386.png
        6387.png 6388.png 6389.png 6390.png 6391.png 6392.png 6393.png 6394.png 6395.png 6396.png 6397.png 6398.png
        6400.png 6401.png 6402.png 6404.png 6406.png 6407.png 6408.png 6409.png 6410.png 6411.png 6412.png 6413.png
        6415.png 6417.png 6418.png 6419.png 6421.png 6422.png 6423.png 6424.png 6425.png 6427.png 6428.png 6429.png
        6430.png 6431.png 6432.png 6433.png 6434.png 6435.png 6436.png 6437.png 6442.png 6443.png 6444.png 6445.png
        6447.png 6448.png 6449.png 6450.png 6452.png 6453.png 6454.png 6455.png 6456.png 6459.png 6461.png 6462.png
        6463.png 6464.png 6465.png 6466.png 6467.png 6469.png 6470.png 6471.png 6472.png 6473.png 6474.png 6475.png
        6477.png 6480.png 6481.png 6482.png 6483.png 6484.png 6485.png 6486.png 6487.png 6488.png 6489.png 6490.png
        6491.png 6493.png 6494.png 6495.png 6497.png 6498.png 6499.png 6500.png 6501.png 6503.png 6504.png 6505.png
        6506.png 6507.png 6511.png 6513.png 6514.png 6517.png 6518.png 6519.png 6520.png 6521.png 6522.png 6523.png
        6524.png 6525.png 6526.png 6528.png 6529.png 6530.png 6531.png 6534.png 6535.png 6536.png 6537.png 6538.png
        6539.png 6540.png 6541.png 6542.png 6543.png 6544.png 6545.png 6547.png 6548.png 6549.png 6550.png 6551.png
        6552.png 6553.png 6554.png 6555.png 6556.png 6557.png 6558.png 6559.png 6560.png 6561.png 6562.png 6564.png
        6565.png 6566.png 6567.png 6568.png 6569.png 6570.png 6571.png 6572.png 6573.png 6574.png 6575.png 6577.png
        6578.png 6579.png 6580.png 6581.png 6583.png 6585.png 6586.png 6588.png 6591.png 6592.png 6593.png 6595.png
        6596.png 6597.png 6598.png 6599.png 6600.png 6601.png 6602.png 6603.png 6604.png 6605.png 6606.png 6607.png
        6608.png 6609.png 6610.png 6611.png 6612.png 6613.png 6614.png 6615.png 6616.png 6618.png 6619.png 6620.png
        6621.png 6622.png 6623.png 6624.png 6626.png 6627.png 6628.png 6630.png 6631.png 6633.png 6634.png 6635.png
        6637.png 6638.png 6641.png 6642.png 6643.png 6644.png 6645.png 6647.png 6649.png 6650.png 6651.png 6652.png
        6653.png 6654.png 6655.png 6656.png 6657.png 6658.png 6659.png 6660.png 6661.png 6662.png 6663.png 6664.png
        6665.png 6666.png 6667.png 6669.png 6671.png 6672.png 6673.png 6674.png 6677.png 6678.png 6679.png 6680.png
        6681.png 6682.png 6683.png 6685.png 6686.png 6687.png 6689.png 6691.png 6693.png 6694.png 6696.png 6697.png
        6698.png 6699.png 6700.png 6701.png 6702.png 6703.png 6704.png 6705.png 6706.png 6707.png 6708.png 6709.png
        6710.png 6711.png 6712.png 6714.png 6715.png 6716.png 6717.png 6718.png 6720.png 6722.png 6723.png 6725.png
        6726.png 6727.png 6728.png 6729.png 6730.png 6731.png 6732.png 6734.png 6735.png 6737.png 6739.png 6740.png
        6741.png 6744.png 6745.png 6746.png 6747.png 6748.png 6749.png 6750.png 6751.png 6753.png 6755.png 6756.png
        6757.png 6758.png 6759.png 6760.png 6761.png 6762.png 6764.png 6765.png 6766.png 6767.png 6768.png 6769.png
        6770.png 6771.png 6772.png 6773.png 6774.png 6775.png 6776.png 6777.png 6779.png 6780.png 6782.png 6784.png
        6785.png 6787.png 6788.png 6789.png 6790.png 6791.png 6792.png 6793.png 6794.png 6795.png 6796.png 6797.png
        6799.png 6800.png 6801.png 6802.png 6803.png 6804.png 6806.png 6807.png 6808.png 6810.png 6812.png 6813.png
        6815.png 6816.png 6817.png 6818.png 6820.png 6821.png 6823.png 6824.png 6825.png 6826.png 6827.png 6829.png
        6830.png 6831.png 6832.png 6835.png 6836.png 6837.png 6838.png 6839.png 6840.png 6841.png 6842.png 6843.png
        6844.png 6845.png 6846.png 6847.png 6848.png 6850.png 6851.png 6852.png 6853.png 6855.png 6856.png 6858.png
        6859.png 6860.png 6861.png 6862.png 6864.png 6865.png 6868.png 6870.png 6871.png 6872.png 6873.png 6874.png
        6875.png 6876.png 6877.png 6878.png 6879.png 6880.png 6881.png 6882.png 6883.png 6884.png 6886.png 6887.png
        6889.png 6890.png 6892.png 6893.png 6894.png 6895.png 6896.png 6897.png 6898.png 6900.png 6901.png 6902.png
        6903.png 6904.png 6906.png 6908.png 6909.png 6910.png 6912.png 6913.png 6914.png 6915.png 6916.png 6918.png
        6919.png 6920.png 6921.png 6922.png 6923.png 6924.png 6926.png 6928.png 6930.png 6931.png 6932.png 6934.png
        6935.png 6936.png 6937.png 6938.png 6939.png 6940.png 6941.png 6942.png 6943.png 6944.png 6945.png 6946.png
        6947.png 6948.png 6949.png 6950.png 6952.png 6953.png 6954.png 6955.png 6956.png 6957.png 6958.png 6959.png
        6961.png 6963.png 6964.png 6966.png 6967.png 6969.png 6970.png 6971.png 6972.png 6973.png 6975.png 6976.png
        6977.png 6979.png 6980.png 6981.png 6983.png 6984.png 6985.png 6986.png 6987.png 6988.png 6989.png 6990.png
        6991.png 6992.png 6994.png 6995.png
    """.split()
    )
    + "\n",
    "val_list": "\n".join(
        """
        0000.png 0002.png 0008.png 0009.png 0010.png 0015.png 0021.png 0028.png 0031.png 0032.png 0039.png 0041.png
        0042.png 0043.png 0046.png 0049.png 0058.png 0059.png 0061.png 0063.png 0068.png 0072.png 0075.png 0083.png
        0085.png 0090.png 0099.png 0107.png 0108.png 0110.png 0124.png 0125.png 0135.png 0137.png 0140.png 0141.png
        0146.png 0147.png 0151.png 0154.png 0155.png 0160.png 0165.png 0169.png 0171.png 0175.png 0177.png 0178.png
        0189.png 0204.png 0206.png 0211.png 0224.png 0226.png 0231.png 0236.png 0243.png 0244.png 0248.png 0250.png
        0260.png 0262.png 0266.png 0270.png 0288.png 0305.png 0311.png 0314.png 0319.png 0323.png 0324.png 0339.png
        0343.png 0344.png 0346.png 0347.png 0350.png 0355.png 0357.png 0362.png 0367.png 0370.png 0377.png 0378.png
        0381.png 0384.png 0388.png 0395.png 0398.png 0399.png 0400.png 0406.png 0408.png 0412.png 0414.png 0426.png
        0430.png 0436.png 0440.png 0442.png 0449.png 0453.png 0466.png 0468.png 0486.png 0489.png 0491.png 0498.png
        0501.png 0503.png 0509.png 0511.png 0512.png 0515.png 0532.png 0536.png 0540.png 0542.png 0551.png 0556.png
        0573.png 0574.png 0576.png 0577.png 0579.png 0582.png 0583.png 0590.png 0591.png 0596.png 0601.png 0606.png
        0609.png 0622.png 0641.png 0648.png 0650.png 0652.png 0654.png 0666.png 0671.png 0676.png 0681.png 0688.png
        0689.png 0690.png 0692.png 0700.png 0701.png 0707.png 0719.png 0725.png 0736.png 0744.png 0746.png 0747.png
        0754.png 0756.png 0766.png 0773.png 0779.png 0784.png 0785.png 0789.png 0791.png 0793.png 0801.png 0805.png
        0806.png 0807.png 0827.png 0828.png 0843.png 0845.png 0847.png 0848.png 0849.png 0857.png 0866.png 0873.png
        0890.png 0892.png 0895.png 0901.png 0914.png 0919.png 0921.png 0924.png 0926.png 0930.png 0932.png 0939.png
        0941.png 0944.png 0951.png 0963.png 0966.png 0972.png 0978.png 0982.png 0986.png 0994.png 1016.png 1018.png
        1019.png 1022.png 1025.png 1028.png 1034.png 1036.png 1041.png 1042.png 1045.png 1056.png 1064.png 1070.png
        1075.png 1077.png 1078.png 1082.png 1083.png 1087.png 1095.png 1096.png 1098.png 1113.png 1123.png 1127.png
        1128.png 1132.png 1134.png 1141.png 1155.png 1156.png 1167.png 1181.png 1186.png 1190.png 1191.png 1193.png
        1194.png 1195.png 1196.png 1197.png 1200.png 1206.png 1213.png 1218.png 1235.png 1239.png 1241.png 1243.png
        1251.png 1252.png 1254.png 1255.png 1258.png 1259.png 1267.png 1268.png 1282.png 1295.png 1305.png 1307.png
        1312.png 1316.png 1321.png 1322.png 1332.png 1341.png 1350.png 1352.png 1361.png 1372.png 1383.png 1384.png
        1391.png 1398.png 1400.png 1402.png 1403.png 1408.png 1425.png 1431.png 1433.png 1434.png 1438.png 1444.png
        1445.png 1446.png 1447.png 1451.png 1462.png 1464.png 1469.png 1476.png 1487.png 1497.png 1501.png 1504.png
        1505.png 1509.png 1510.png 1516.png 1525.png 1527.png 1528.png 1539.png 1545.png 1552.png 1561.png 1567.png
        1587.png 1597.png 1599.png 1600.png 1605.png 1607.png 1610.png 1615.png 1625.png 1626.png 1627.png 1628.png
        1632.png 1633.png 1634.png 1639.png 1644.png 1650.png 1658.png 1675.png 1678.png 1683.png 1684.png 1686.png
        1691.png 1701.png 1703.png 1713.png 1718.png 1721.png 1725.png 1728.png 1732.png 1735.png 1736.png 1737.png
        1740.png 1765.png 1770.png 1775.png 1776.png 1777.png 1781.png 1784.png 1786.png 1793.png 1801.png 1802.png
        1804.png 1811.png 1814.png 1818.png 1822.png 1823.png 1824.png 1828.png 1843.png 1846.png 1851.png 1861.png
        1865.png 1867.png 1869.png 1871.png 1877.png 1880.png 1881.png 1882.png 1884.png 1886.png 1890.png 1893.png
        1896.png 1899.png 1905.png 1907.png 1913.png 1916.png 1917.png 1921.png 1922.png 1932.png 1936.png 1938.png
        1940.png 1943.png 1945.png 1951.png 1953.png 1956.png 1961.png 1962.png 1967.png 1973.png 1974.png 1989.png
        1995.png 1996.png 1998.png 2003.png 2013.png 2022.png 2023.png 2029.png 2031.png 2036.png 2046.png 2049.png
        2051.png 2054.png 2057.png 2060.png 2061.png 2079.png 2082.png 2086.png 2088.png 2090.png 2110.png 2111.png
        2113.png 2115.png 2116.png 2123.png 2131.png 2141.png 2145.png 2150.png 2154.png 2156.png 2164.png 2168.png
        2179.png 2182.png 2186.png 2187.png 2192.png 2194.png 2195.png 2198.png 2206.png 2208.png 2209.png 2215.png
        2216.png 2230.png 2231.png 2238.png 2240.png 2241.png 2244.png 2251.png 2252.png 2254.png 2258.png 2276.png
        2281.png 2284.png 2288.png 2292.png 2294.png 2295.png 2302.png 2303.png 2304.png 2306.png 2308.png 2322.png
        2339.png 2345.png 2347.png 2349.png 2357.png 2359.png 2361.png 2366.png 2373.png 2384.png 2388.png 2396.png
        2403.png 2405.png 2411.png 2414.png 2419.png 2420.png 2424.png 2429.png 2430.png 2434.png 2438.png 2448.png
        2449.png 2450.png 2451.png 2454.png 2455.png 2460.png 2462.png 2465.png 2466.png 2468.png 2477.png 2483.png
        2493.png 2495.png 2496.png 2501.png 2516.png 2519.png 2522.png 2524.png 2525.png 2537.png 2540.png 2542.png
        2548.png 2549.png 2551.png 2554.png 2557.png 2559.png 2570.png 2573.png 2587.png 2594.png 2596.png 2603.png
        2606.png 2615.png 2616.png 2645.png 2652.png 2658.png 2666.png 2678.png 2679.png 2683.png 2689.png 2690.png
        2691.png 2696.png 2697.png 2701.png 2715.png 2727.png 2729.png 2736.png 2739.png 2743.png 2751.png 2752.png
        2755.png 2761.png 2764.png 2776.png 2777.png 2781.png 2788.png 2791.png 2792.png 2798.png 2801.png 2804.png
        2809.png 2811.png 2820.png 2821.png 2824.png 2825.png 2830.png 2833.png 2837.png 2843.png 2851.png 2852.png
        2853.png 2856.png 2857.png 2874.png 2892.png 2898.png 2901.png 2904.png 2905.png 2914.png 2922.png 2927.png
        2931.png 2932.png 2936.png 2939.png 2944.png 2949.png 2959.png 2965.png 2974.png 2981.png 2990.png 3000.png
        3001.png 3008.png 3013.png 3015.png 3024.png 3031.png 3034.png 3042.png 3052.png 3053.png 3066.png 3067.png
        3074.png 3077.png 3089.png 3093.png 3094.png 3098.png 3100.png 3104.png 3107.png 3110.png 3116.png 3119.png
        3127.png 3131.png 3138.png 3141.png 3145.png 3147.png 3148.png 3155.png 3170.png 3179.png 3187.png 3190.png
        3191.png 3201.png 3207.png 3211.png 3212.png 3214.png 3217.png 3219.png 3223.png 3229.png 3230.png 3231.png
        3233.png 3234.png 3253.png 3257.png 3263.png 3271.png 3275.png 3278.png 3286.png 3287.png 3289.png 3291.png
        3292.png 3298.png 3301.png 3304.png 3310.png 3311.png 3314.png 3327.png 3331.png 3341.png 3344.png 3347.png
        3348.png 3357.png 3369.png 3370.png 3372.png 3373.png 3375.png 3376.png 3379.png 3384.png 3391.png 3392.png
        3401.png 3403.png 3411.png 3426.png 3431.png 3434.png 3445.png 3457.png 3465.png 3482.png 3483.png 3484.png
        3487.png 3492.png 3495.png 3506.png 3509.png 3511.png 3512.png 3523.png 3527.png 3530.png 3536.png 3537.png
        3540.png 3548.png 3555.png 3561.png 3568.png 3571.png 3574.png 3577.png 3579.png 3587.png 3591.png 3597.png
        3619.png 3639.png 3647.png 3648.png 3657.png 3660.png 3663.png 3669.png 3670.png 3672.png 3681.png 3693.png
        3694.png 3698.png 3703.png 3711.png 3712.png 3713.png 3714.png 3724.png 3730.png 3739.png 3744.png 3747.png
        3748.png 3760.png 3761.png 3771.png 3772.png 3775.png 3777.png 3785.png 3787.png 3796.png 3812.png 3831.png
        3834.png 3835.png 3839.png 3846.png 3851.png 3854.png 3856.png 3865.png 3871.png 3889.png 3892.png 3894.png
        3897.png 3912.png 3914.png 3916.png 3918.png 3919.png 3921.png 3922.png 3926.png 3927.png 3946.png 3954.png
        3956.png 3958.png 3962.png 3966.png 3973.png 3978.png 3985.png 3987.png 3990.png 4000.png 4018.png 4019.png
        4032.png 4038.png 4061.png 4073.png 4082.png 4094.png 4096.png 4103.png 4109.png 4113.png 4137.png 4140.png
        4144.png 4145.png 4148.png 4150.png 4154.png 4158.png 4168.png 4171.png 4175.png 4185.png 4196.png 4203.png
        4222.png 4223.png 4230.png 4235.png 4239.png 4241.png 4243.png 4248.png 4253.png 4258.png 4264.png 4269.png
        4271.png 4276.png 4289.png 4308.png 4311.png 4317.png 4318.png 4319.png 4325.png 4327.png 4338.png 4339.png
        4349.png 4373.png 4380.png 4389.png 4391.png 4392.png 4394.png 4395.png 4399.png 4400.png 4401.png 4405.png
        4407.png 4410.png 4414.png 4419.png 4423.png 4424.png 4425.png 4426.png 4428.png 4434.png 4449.png 4476.png
        4483.png 4486.png 4493.png 4508.png 4511.png 4515.png 4517.png 4523.png 4525.png 4527.png 4530.png 4531.png
        4532.png 4533.png 4547.png 4558.png 4561.png 4562.png 4564.png 4565.png 4572.png 4574.png 4580.png 4581.png
        4587.png 4603.png 4604.png 4607.png 4610.png 4612.png 4619.png 4621.png 4635.png 4636.png 4637.png 4638.png
        4643.png 4662.png 4666.png 4673.png 4681.png 4682.png 4684.png 4686.png 4690.png 4700.png 4708.png 4718.png
        4719.png 4725.png 4726.png 4733.png 4735.png 4745.png 4747.png 4749.png 4755.png 4757.png 4760.png 4767.png
        4770.png 4784.png 4792.png 4821.png 4824.png 4831.png 4832.png 4835.png 4837.png 4845.png 4849.png 4857.png
        4858.png 4862.png 4869.png 4871.png 4875.png 4881.png 4882.png 4887.png 4890.png 4903.png 4909.png 4918.png
        4938.png 4939.png 4945.png 4946.png 4948.png 4961.png 4962.png 4963.png 4964.png 4965.png 4972.png 4978.png
        4980.png 4981.png 4986.png 4991.png 4995.png 5000.png 5007.png 5010.png 5011.png 5012.png 5013.png 5014.png
        5017.png 5018.png 5024.png 5030.png 5032.png 5037.png 5039.png 5042.png 5043.png 5047.png 5057.png 5060.png
        5065.png 5066.png 5072.png 5078.png 5080.png 5087.png 5088.png 5090.png 5092.png 5096.png 5105.png 5108.png
        5116.png 5120.png 5129.png 5143.png 5148.png 5161.png 5179.png 5184.png 5185.png 5190.png 5191.png 5201.png
        5216.png 5221.png 5224.png 5226.png 5227.png 5229.png 5234.png 5236.png 5242.png 5244.png 5247.png 5258.png
        5260.png 5268.png 5273.png 5274.png 5276.png 5296.png 5300.png 5301.png 5313.png 5314.png 5320.png 5322.png
        5332.png 5337.png 5345.png 5346.png 5348.png 5349.png 5359.png 5366.png 5367.png 5378.png 5382.png 5386.png
        5387.png 5393.png 5399.png 5404.png 5408.png 5409.png 5411.png 5414.png 5418.png 5420.png 5423.png 5431.png
        5439.png 5444.png 5445.png 5447.png 5448.png 5450.png 5475.png 5479.png 5484.png 5488.png 5490.png 5494.png
        5495.png 5497.png 5506.png 5509.png 5515.png 5525.png 5526.png 5534.png 5535.png 5536.png 5538.png 5542.png
        5544.png 5545.png 5559.png 5570.png 5575.png 5576.png 5578.png 5583.png 5584.png 5593.png 5595.png 5597.png
        5601.png 5612.png 5613.png 5617.png 5618.png 5621.png 5622.png 5623.png 5625.png 5630.png 5640.png 5644.png
        5651.png 5654.png 5661.png 5665.png 5668.png 5673.png 5681.png 5683.png 5702.png 5709.png 5713.png 5718.png
        5719.png 5728.png 5732.png 5733.png 5734.png 5740.png 5746.png 5751.png 5757.png 5758.png 5759.png 5763.png
        5767.png 5769.png 5771.png 5776.png 5785.png 5789.png 5796.png 5797.png 5802.png 5805.png 5808.png 5812.png
        5817.png 5822.png 5829.png 5831.png 5836.png 5850.png 5851.png 5852.png 5853.png 5862.png 5864.png 5870.png
        5874.png 5881.png 5883.png 5893.png 5899.png 5904.png 5907.png 5919.png 5920.png 5921.png 5930.png 5933.png
        5934.png 5935.png 5941.png 5959.png 5962.png 5968.png 5969.png 5973.png 5974.png 5981.png 5983.png 5999.png
        6001.png 6003.png 6011.png 6012.png 6017.png 6022.png 6029.png 6030.png 6042.png 6045.png 6055.png 6058.png
        6059.png 6068.png 6069.png 6072.png 6075.png 6088.png 6089.png 6095.png 6103.png 6104.png 6107.png 6112.png
        6113.png 6119.png 6122.png 6123.png 6134.png 6147.png 6149.png 6155.png 6169.png 6183.png 6189.png 6211.png
        6213.png 6219.png 6223.png 6225.png 6226.png 6229.png 6235.png 6240.png 6250.png 6258.png 6268.png 6274.png
        6286.png 6292.png 6301.png 6304.png 6316.png 6334.png 6336.png 6345.png 6346.png 6358.png 6360.png 6362.png
        6367.png 6373.png 6374.png 6379.png 6381.png 6384.png 6385.png 6399.png 6403.png 6405.png 6414.png 6416.png
        6420.png 6426.png 6438.png 6439.png 6440.png 6441.png 6446.png 6451.png 6457.png 6458.png 6460.png 6468.png
        6476.png 6478.png 6479.png 6492.png 6496.png 6502.png 6508.png 6509.png 6510.png 6512.png 6515.png 6516.png
        6527.png 6532.png 6533.png 6546.png 6563.png 6576.png 6582.png 6584.png 6587.png 6589.png 6590.png 6594.png
        6617.png 6625.png 6629.png 6632.png 6636.png 6639.png 6640.png 6646.png 6648.png 6668.png 6670.png 6675.png
        6676.png 6684.png 6688.png 6690.png 6692.png 6695.png 6713.png 6719.png 6721.png 6724.png 6733.png 6736.png
        6738.png 6742.png 6743.png 6752.png 6754.png 6763.png 6778.png 6781.png 6783.png 6786.png 6798.png 6805.png
        6809.png 6811.png 6814.png 6819.png 6822.png 6828.png 6833.png 6834.png 6849.png 6854.png 6857.png 6863.png
        6866.png 6867.png 6869.png 6885.png 6888.png 6891.png 6899.png 6905.png 6907.png 6911.png 6917.png 6925.png
        6927.png 6929.png 6933.png 6951.png 6960.png 6962.png 6965.png 6968.png 6974.png 6978.png 6982.png 6993.png
    """.split()
    )
    + "\n",
    "hard_list": "\n".join(
        """
        0001.png 0003.png 0004.png 0006.png 0007.png 0013.png 0017.png 0023.png 0027.png 0033.png 0037.png 0040.png
        0053.png 0057.png 0069.png 0070.png 0074.png 0076.png 0077.png 0081.png 0082.png 0084.png 0098.png 0117.png
        0121.png 0127.png 0129.png 0150.png 0156.png 0157.png 0170.png 0174.png 0180.png 0181.png 0188.png 0193.png
        0194.png 0200.png 0202.png 0203.png 0208.png 0212.png 0214.png 0220.png 0242.png 0245.png 0247.png 0253.png
        0254.png 0256.png 0259.png 0261.png 0271.png 0280.png 0281.png 0285.png 0300.png 0302.png 0304.png 0307.png
        0310.png 0316.png 0328.png 0329.png 0332.png 0335.png 0338.png 0340.png 0342.png 0352.png 0363.png 0368.png
        0371.png 0376.png 0379.png 0393.png 0402.png 0409.png 0417.png 0422.png 0428.png 0437.png 0441.png 0445.png
        0504.png 0505.png 0506.png 0516.png 0520.png 0524.png 0553.png 0555.png 0557.png 0558.png 0570.png 0584.png
        0588.png 0600.png 0605.png 0613.png 0623.png 0625.png 0626.png 0628.png 0653.png 0655.png 0657.png 0668.png
        0686.png 0698.png 0705.png 0710.png 0711.png 0716.png 0734.png 0737.png 0751.png 0764.png 0770.png 0781.png
        0794.png 0812.png 0820.png 0822.png 0824.png 0826.png 0832.png 0841.png 0856.png 0863.png 0878.png 0884.png
        0885.png 0896.png 0897.png 0899.png 0900.png 0905.png 0908.png 0918.png 0937.png 0943.png 0947.png 0955.png
        0958.png 0961.png 0970.png 0975.png 0980.png 0989.png 0996.png 1002.png 1003.png 1005.png 1011.png 1012.png
        1020.png 1023.png 1043.png 1048.png 1051.png 1053.png 1060.png 1062.png 1063.png 1066.png 1085.png 1089.png
        1102.png 1103.png 1112.png 1117.png 1119.png 1124.png 1125.png 1126.png 1135.png 1136.png 1148.png 1159.png
        1164.png 1170.png 1173.png 1178.png 1182.png 1183.png 1189.png 1207.png 1212.png 1216.png 1217.png 1242.png
        1274.png 1276.png 1278.png 1279.png 1301.png 1308.png 1315.png 1317.png 1329.png 1333.png 1334.png 1335.png
        1339.png 1342.png 1354.png 1378.png 1386.png 1387.png 1397.png 1407.png 1414.png 1420.png 1423.png 1441.png
        1449.png 1468.png 1471.png 1480.png 1483.png 1484.png 1489.png 1503.png 1520.png 1532.png 1555.png 1559.png
        1564.png 1572.png 1576.png 1579.png 1584.png 1595.png 1609.png 1612.png 1616.png 1621.png 1623.png 1624.png
        1641.png 1642.png 1648.png 1657.png 1659.png 1665.png 1666.png 1670.png 1672.png 1679.png 1680.png 1687.png
        1697.png 1698.png 1700.png 1709.png 1719.png 1724.png 1757.png 1760.png 1762.png 1773.png 1783.png 1794.png
        1800.png 1803.png 1806.png 1807.png 1812.png 1829.png 1832.png 1834.png 1842.png 1844.png 1845.png 1847.png
        1856.png 1858.png 1859.png 1862.png 1885.png 1888.png 1891.png 1906.png 1923.png 1927.png 1939.png 1963.png
        1980.png 1986.png 1991.png 1999.png 2004.png 2005.png 2012.png 2019.png 2020.png 2021.png 2025.png 2028.png
        2030.png 2032.png 2041.png 2067.png 2069.png 2072.png 2080.png 2096.png 2120.png 2121.png 2122.png 2129.png
        2130.png 2144.png 2147.png 2162.png 2174.png 2181.png 2183.png 2203.png 2207.png 2220.png 2227.png 2229.png
        2256.png 2259.png 2260.png 2261.png 2266.png 2267.png 2272.png 2273.png 2285.png 2286.png 2289.png 2299.png
        2300.png 2311.png 2313.png 2319.png 2323.png 2324.png 2330.png 2335.png 2337.png 2342.png 2351.png 2355.png
        2364.png 2367.png 2375.png 2383.png 2391.png 2394.png 2400.png 2401.png 2408.png 2416.png 2417.png 2439.png
        2442.png 2443.png 2447.png 2458.png 2469.png 2474.png 2478.png 2480.png 2502.png 2511.png 2515.png 2517.png
        2529.png 2530.png 2539.png 2556.png 2558.png 2572.png 2578.png 2579.png 2580.png 2584.png 2621.png 2633.png
        2638.png 2642.png 2648.png 2657.png 2681.png 2682.png 2717.png 2720.png 2724.png 2730.png 2733.png 2746.png
        2747.png 2749.png 2750.png 2753.png 2767.png 2775.png 2787.png 2797.png 2808.png 2815.png 2835.png 2836.png
        2838.png 2854.png 2858.png 2866.png 2867.png 2879.png 2880.png 2888.png 2893.png 2895.png 2909.png 2910.png
        2915.png 2917.png 2920.png 2921.png 2928.png 2934.png 2938.png 2955.png 2977.png 2991.png 3002.png 3005.png
        3010.png 3021.png 3022.png 3027.png 3028.png 3040.png 3065.png 3072.png 3075.png 3082.png 3101.png 3109.png
        3121.png 3122.png 3123.png 3130.png 3132.png 3139.png 3151.png 3158.png 3159.png 3162.png 3166.png 3184.png
        3193.png 3195.png 3203.png 3205.png 3206.png 3209.png 3221.png 3222.png 3224.png 3228.png 3240.png 3243.png
        3247.png 3248.png 3255.png 3258.png 3261.png 3273.png 3280.png 3305.png 3308.png 3309.png 3312.png 3316.png
        3326.png 3334.png 3339.png 3342.png 3351.png 3361.png 3362.png 3367.png 3382.png 3389.png 3393.png 3396.png
        3413.png 3416.png 3418.png 3423.png 3425.png 3433.png 3436.png 3437.png 3439.png 3442.png 3451.png 3455.png
        3458.png 3459.png 3460.png 3461.png 3466.png 3467.png 3470.png 3475.png 3476.png 3479.png 3486.png 3489.png
        3499.png 3519.png 3545.png 3546.png 3556.png 3589.png 3594.png 3614.png 3621.png 3632.png 3651.png 3653.png
        3654.png 3659.png 3674.png 3678.png 3685.png 3686.png 3687.png 3688.png 3695.png 3697.png 3704.png 3716.png
        3722.png 3723.png 3728.png 3732.png 3733.png 3734.png 3749.png 3756.png 3759.png 3765.png 3774.png 3788.png
        3792.png 3803.png 3807.png 3822.png 3825.png 3826.png 3829.png 3843.png 3844.png 3845.png 3852.png 3853.png
        3862.png 3869.png 3878.png 3881.png 3882.png 3883.png 3891.png 3895.png 3901.png 3931.png 3935.png 3945.png
        3952.png 3961.png 3969.png 3972.png 3979.png 3981.png 3986.png 3993.png 3996.png 4003.png 4004.png 4005.png
        4009.png 4017.png 4023.png 4030.png 4031.png 4040.png 4047.png 4048.png 4053.png 4056.png 4060.png 4083.png
        4088.png 4090.png 4093.png 4097.png 4112.png 4123.png 4126.png 4127.png 4130.png 4135.png 4149.png 4155.png
        4167.png 4169.png 4173.png 4174.png 4180.png 4182.png 4186.png 4191.png 4192.png 4194.png 4195.png 4198.png
        4199.png 4201.png 4207.png 4208.png 4211.png 4212.png 4216.png 4217.png 4220.png 4224.png 4231.png 4244.png
        4247.png 4255.png 4259.png 4260.png 4265.png 4270.png 4278.png 4288.png 4292.png 4298.png 4304.png 4305.png
        4307.png 4312.png 4315.png 4316.png 4321.png 4324.png 4326.png 4337.png 4342.png 4367.png 4370.png 4371.png
        4377.png 4384.png 4385.png 4388.png 4403.png 4408.png 4418.png 4420.png 4422.png 4439.png 4440.png 4441.png
        4442.png 4443.png 4448.png 4459.png 4463.png 4464.png 4472.png 4473.png 4474.png 4482.png 4492.png 4500.png
        4501.png 4502.png 4503.png 4506.png 4514.png 4516.png 4534.png 4543.png 4546.png 4559.png 4560.png 4566.png
        4571.png 4573.png 4578.png 4579.png 4588.png 4617.png 4618.png 4622.png 4624.png 4625.png 4640.png 4644.png
        4647.png 4655.png 4658.png 4663.png 4671.png 4699.png 4705.png 4707.png 4711.png 4716.png 4717.png 4721.png
        4724.png 4728.png 4758.png 4774.png 4776.png 4786.png 4787.png 4798.png 4802.png 4806.png 4807.png 4808.png
        4811.png 4838.png 4846.png 4847.png 4854.png 4860.png 4877.png 4883.png 4886.png 4894.png 4897.png 4907.png
        4910.png 4913.png 4930.png 4936.png 4951.png 4959.png 4982.png 4985.png 4989.png 4990.png 4994.png 5001.png
        5009.png 5015.png 5028.png 5029.png 5038.png 5041.png 5056.png 5062.png 5069.png 5076.png 5079.png 5085.png
        5098.png 5106.png 5126.png 5128.png 5154.png 5157.png 5158.png 5169.png 5182.png 5183.png 5194.png 5211.png
        5213.png 5232.png 5233.png 5248.png 5253.png 5257.png 5282.png 5283.png 5286.png 5288.png 5302.png 5304.png
        5305.png 5317.png 5333.png 5336.png 5354.png 5358.png 5361.png 5365.png 5391.png 5400.png 5401.png 5405.png
        5406.png 5417.png 5419.png 5424.png 5428.png 5438.png 5446.png 5449.png 5455.png 5457.png 5464.png 5471.png
        5472.png 5473.png 5483.png 5496.png 5516.png 5519.png 5520.png 5528.png 5551.png 5553.png 5574.png 5580.png
        5587.png 5589.png 5590.png 5603.png 5609.png 5619.png 5629.png 5631.png 5634.png 5647.png 5648.png 5656.png
        5657.png 5671.png 5679.png 5689.png 5697.png 5704.png 5707.png 5711.png 5721.png 5730.png 5739.png 5742.png
        5761.png 5762.png 5775.png 5787.png 5790.png 5804.png 5843.png 5844.png 5846.png 5848.png 5849.png 5856.png
        5859.png 5863.png 5872.png 5875.png 5880.png 5886.png 5900.png 5911.png 5914.png 5923.png 5931.png 5971.png
        5972.png 5978.png 5979.png 5984.png 5987.png 5988.png 5989.png 5993.png 6000.png 6005.png 6009.png 6019.png
        6023.png 6026.png 6049.png 6056.png 6077.png 6078.png 6082.png 6093.png 6097.png 6115.png 6118.png 6120.png
        6128.png 6130.png 6131.png 6132.png 6140.png 6142.png 6143.png 6148.png 6158.png 6162.png 6168.png 6175.png
        6177.png 6185.png 6196.png 6197.png 6202.png 6205.png 6207.png 6214.png 6241.png 6244.png 6248.png 6255.png
        6256.png 6261.png 6280.png 6284.png 6328.png 6329.png 6331.png 6344.png 6389.png 6390.png 6395.png 6409.png
        6424.png 6430.png 6444.png 6452.png 6455.png 6461.png 6469.png 6475.png 6480.png 6491.png 6494.png 6498.png
        6499.png 6503.png 6504.png 6507.png 6520.png 6524.png 6537.png 6538.png 6542.png 6544.png 6545.png 6549.png
        6551.png 6560.png 6569.png 6574.png 6580.png 6581.png 6603.png 6607.png 6611.png 6613.png 6614.png 6619.png
        6621.png 6630.png 6649.png 6655.png 6658.png 6659.png 6672.png 6673.png 6681.png 6693.png 6700.png 6709.png
        6710.png 6717.png 6725.png 6726.png 6732.png 6737.png 6744.png 6747.png 6749.png 6757.png 6762.png 6770.png
        6779.png 6784.png 6789.png 6791.png 6794.png 6825.png 6832.png 6839.png 6848.png 6876.png 6895.png 6896.png
        6897.png 6902.png 6908.png 6920.png 6921.png 6928.png 6937.png 6942.png 6945.png 6947.png 6948.png 6957.png
        6959.png 6970.png 6972.png 6976.png 6977.png 6979.png 6994.png
    """.split()
    )
    + "\n",
}


# ==============================================================================
# 附录 B. DINOv3 源码许可
# ==============================================================================

# LICENSE.md
# # DINOv3 License
#
# *Last Updated: August 19, 2025*
#
# **“Agreement”** means the terms and conditions for use, reproduction, distribution and modification of the DINO Materials set forth herein.
#
# **“DINO Materials”** means, collectively, Documentation and the models, software and algorithms, including machine-learning model code, trained model weights, inference-enabling code, training-enabling code, fine-tuning enabling code, and other elements of the foregoing distributed by Meta and made available under this Agreement.
#
# **“Documentation”** means the specifications, manuals and documentation accompanying
# DINO Materials distributed by Meta.
#
# **“Licensee”** or **“you”** means you, or your employer or any other person or entity (if you are entering into this Agreement on such person or entity’s behalf), of the age required under applicable laws, rules or regulations to provide legal consent and that has legal authority to bind your employer or such other person or entity if you are entering in this Agreement on their behalf.
#
# **“Meta”** or **“we”** means Meta Platforms Ireland Limited (if you are located in or, if you are an entity, your principal place of business is in the EEA or Switzerland) or Meta Platforms, Inc. (if you are located outside of the EEA or Switzerland).
#
# **“Sanctions”** means any economic or trade sanctions or restrictions administered or enforced by the United States (including the Office of Foreign Assets Control of the U.S. Department of the Treasury (“OFAC”), the U.S. Department of State and the U.S. Department of Commerce), the United Nations, the European Union, or the United Kingdom.
#
# **“Trade Controls”** means any of the following: Sanctions and applicable export and import controls.
#
# By clicking “I Accept” below or by using or distributing any portion or element of the DINO Materials, you agree to be bound by this Agreement.
#
# ## 1. License Rights and Redistribution.
#
# a. <ins>Grant of Rights</ins>. You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license under Meta’s intellectual property or other rights owned by Meta embodied in the DINO Materials to use, reproduce, distribute, copy, create derivative works of, and make modifications to the DINO Materials.
#
# b. <ins>Redistribution and Use</ins>.
#
# i. Distribution of DINO Materials, and any derivative works thereof, are subject to the terms of this Agreement. If you distribute or make the DINO Materials, or any derivative works thereof, available to a third party, you may only do so under the terms of this Agreement and you shall provide a copy of this Agreement with any such DINO Materials.
#
# ii.  If you submit for publication the results of research you perform on, using, or otherwise in connection with DINO Materials, you must acknowledge the use of DINO Materials in your publication.
#
# iii. Your use of the DINO Materials must comply with applicable laws and regulations, including Trade Control Laws and applicable privacy and data protection laws.
#
# iv. Your use of the DINO Materials will not involve or encourage others to reverse engineer, decompile or discover the underlying components of the DINO Materials.
#
# v. You are not the target of Trade Controls and your use of DINO Materials must comply with Trade Controls. You agree not to use, or permit others to use, DINO Materials for any activities subject to the International Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls, including those related to military or warfare purposes, nuclear industries or applications, espionage, or the development or use of guns or illegal weapons.
#
# ## 2. User Support.
#
# Your use of the DINO Materials is done at your own discretion; Meta does not process any information nor provide any service in relation to such use.  Meta is under no obligation to provide any support services for the DINO Materials. Any support provided is “as is”, “with all faults”, and without warranty of any kind.
#
# ## 3. Disclaimer of Warranty.
#
# UNLESS REQUIRED BY APPLICABLE LAW, THE DINO MATERIALS AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN “AS IS” BASIS, WITHOUT WARRANTIES OF ANY KIND, AND META DISCLAIMS ALL WARRANTIES OF ANY KIND, BOTH EXPRESS AND IMPLIED, INCLUDING, WITHOUT LIMITATION, ANY WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. YOU ARE SOLELY RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING OR REDISTRIBUTING THE DINO MATERIALS AND ASSUME ANY RISKS ASSOCIATED WITH YOUR USE OF THE DINO MATERIALS AND ANY OUTPUT AND RESULTS.
#
# ## 4. Limitation of Liability.
#
# IN NO EVENT WILL META OR ITS AFFILIATES BE LIABLE UNDER ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, TORT, NEGLIGENCE, PRODUCTS LIABILITY, OR OTHERWISE, ARISING OUT OF THIS AGREEMENT, FOR ANY LOST PROFITS OR ANY DIRECT OR INDIRECT, SPECIAL, CONSEQUENTIAL, INCIDENTAL, EXEMPLARY OR PUNITIVE DAMAGES, EVEN IF META OR ITS AFFILIATES HAVE BEEN ADVISED OF THE POSSIBILITY OF ANY OF THE FOREGOING.
#
# ## 5. Intellectual Property.
#
# a. Subject to Meta’s ownership of DINO Materials and derivatives made by or for Meta, with respect to any derivative works and modifications of the DINO Materials that are made by you, as between you and Meta, you are and will be the owner of such derivative works and modifications.
#
# b. If you institute litigation or other proceedings against Meta or any entity (including a cross-claim or counterclaim in a lawsuit) alleging that the DINO Materials, outputs or results, or any portion of any of the foregoing, constitutes infringement of intellectual property or other rights owned or licensable by you, then any licenses granted to you under this Agreement shall terminate as of the date such litigation or claim is filed or instituted. You will indemnify and hold harmless Meta from and against any claim by any third party arising out of or related to your use or distribution of the DINO Materials.
#
# ## 6. Term and Termination.
#
# The term of this Agreement will commence upon your acceptance of this Agreement or access to the DINO Materials and will continue in full force and effect until terminated in accordance with the terms and conditions herein. Meta may terminate this Agreement if you are in breach of any term or condition of this Agreement. Upon termination of this Agreement, you shall delete and cease use of the DINO Materials. Sections 3, 4 and 7 shall survive the termination of this Agreement.
#
# ## 7. Governing Law and Jurisdiction.
#
# This Agreement will be governed and construed under the laws of the State of California without regard to choice of law principles, and the UN Convention on Contracts for the International Sale of Goods does not apply to this Agreement. The courts of California shall have exclusive jurisdiction of any dispute arising out of this Agreement.
#
# ## 8. Modifications and Amendments.
#
# Meta may modify this Agreement from time to time; provided that they are similar in spirit to the current version of the Agreement, but may differ in detail to address new problems or concerns. All such changes will be effective immediately. Your continued use of the DINO Materials after any modification to this Agreement constitutes your agreement to such modification. Except as provided in this Agreement, no modification or addition to any provision of this Agreement will be binding unless it is in writing and signed by an authorized representative of both you and Meta.


if __name__ == "__main__":
    main()
