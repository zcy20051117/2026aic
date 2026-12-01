from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def conv_norm_relu(in_channels: int, out_channels: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(32, out_channels),
        nn.ReLU(inplace=True),
    )


class UPerNetHead(nn.Module):
    """Four-scale 256-channel PPM + top-down FPN, with an eight-class pixel head."""

    def __init__(self, in_channels: int = 1024, channels: int = 256, num_classes: int = 8):
        super().__init__()
        self.lateral = nn.ModuleList([conv_norm_relu(in_channels, channels, 1) for _ in range(3)])
        self.ppm = nn.ModuleList([conv_norm_relu(in_channels, channels, 1) for _ in (1, 2, 3, 6)])
        self.ppm_bins = (1, 2, 3, 6)
        self.ppm_bottleneck = conv_norm_relu(in_channels + 4 * channels, channels, 3)
        self.fpn = nn.ModuleList([conv_norm_relu(channels, channels, 3) for _ in range(3)])
        self.fpn_bottleneck = conv_norm_relu(4 * channels, channels, 3)
        self.dropout = nn.Dropout2d(0.1)
        self.classifier = nn.Conv2d(channels, num_classes, 1)

    def forward(self, features: dict[str, Tensor]) -> Tensor:
        levels = [features[str(index)] for index in (1, 2, 3, 4)]
        deepest = levels[-1]
        context = [deepest]
        for size, block in zip(self.ppm_bins, self.ppm, strict=True):
            pooled = F.adaptive_avg_pool2d(deepest, size)
            context.append(F.interpolate(block(pooled), size=deepest.shape[-2:], mode="bilinear", align_corners=False))
        pyramid = [None, None, None, self.ppm_bottleneck(torch.cat(context, dim=1))]
        for index in (2, 1, 0):
            lateral = self.lateral[index](levels[index])
            top = F.interpolate(pyramid[index + 1], size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            pyramid[index] = lateral + top
        pyramid[:3] = [block(pyramid[index]) for index, block in enumerate(self.fpn)]
        size = pyramid[0].shape[-2:]
        merged = torch.cat([F.interpolate(level, size=size, mode="bilinear", align_corners=False) if level.shape[-2:] != size else level for level in pyramid], dim=1)
        return self.classifier(self.dropout(self.fpn_bottleneck(merged)))


class DINOv3UPerNet(nn.Module):
    def __init__(self, adapter: nn.Module, head: UPerNetHead):
        super().__init__()
        self.adapter = adapter
        self.head = head

    def train(self, mode: bool = True):
        super().train(mode)
        self.adapter.backbone.eval()
        return self

    def forward(self, images: Tensor) -> Tensor:
        if images.shape[-2:] != (1024, 1024):
            raise ValueError(f"DINOv3 Adapter expects 1024x1024, got {images.shape[-2:]}")
        return self.head(self.adapter(images))
