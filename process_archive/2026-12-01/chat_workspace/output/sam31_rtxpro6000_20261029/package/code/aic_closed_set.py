#!/usr/bin/env python3
"""Closed-set calibration head and losses for AIC semantic segmentation."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


FOREGROUND_CLASS_IDS = (2, 3, 4, 5, 6, 7, 8)
NUM_CLASSES = 8

# The weights are the plan's sqrt inverse-frequency weights for IDs 1..8.
CLASS_WEIGHTS = (
    0.535,
    0.662,
    0.948,
    1.129,
    2.090,
    0.528,
    1.062,
    3.000,
)
MILD_CLASS_WEIGHTS = tuple(weight**0.5 for weight in CLASS_WEIGHTS)
UNIFORM_CLASS_WEIGHTS = (1.0,) * NUM_CLASSES


def _logit(probability: torch.Tensor) -> torch.Tensor:
    # bfloat16 rounds 1-1e-4 to 1.0; calculate the calibration logit in
    # float32 so a confident mask cannot turn into +/-inf under AMP.
    probability = probability.float().clamp(1.0e-4, 1.0 - 1.0e-4)
    return torch.log(probability) - torch.log1p(-probability)


def _lovasz_grad(sorted_target: torch.Tensor) -> torch.Tensor:
    target_sum = sorted_target.sum()
    intersection = target_sum - sorted_target.cumsum(0)
    union = target_sum + (1.0 - sorted_target).cumsum(0)
    gradient = 1.0 - intersection / union.clamp_min(1.0)
    if sorted_target.numel() > 1:
        gradient[1:] = gradient[1:] - gradient[:-1]
    return gradient


def lovasz_softmax_loss(
    probabilities: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Multiclass Lovasz-Softmax over valid pixels and present classes."""
    flat_probabilities = probabilities.permute(0, 2, 3, 1)[valid]
    flat_target = target[valid]
    if flat_target.numel() == 0:
        return probabilities.sum() * 0.0

    losses = []
    for class_index in range(probabilities.shape[1]):
        foreground = (flat_target == class_index).float()
        if foreground.sum() == 0:
            continue
        errors = (foreground - flat_probabilities[:, class_index]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(foreground_sorted)))
    if not losses:
        return probabilities.sum() * 0.0
    return torch.stack(losses).mean()


def boundary_dice_loss(
    probabilities: torch.Tensor,
    one_hot: torch.Tensor,
    valid: torch.Tensor,
    class_available: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable boundary Dice on a three-pixel neighborhood."""
    valid_float = valid[:, None].float()
    boundary_valid = -F.max_pool2d(-valid_float, kernel_size=3, stride=1, padding=1)

    def gradient(values: torch.Tensor) -> torch.Tensor:
        dilation = F.max_pool2d(values, kernel_size=3, stride=1, padding=1)
        erosion = -F.max_pool2d(-values, kernel_size=3, stride=1, padding=1)
        return (dilation - erosion) * boundary_valid

    pred_boundary = gradient(probabilities)
    target_boundary = gradient(one_hot)
    intersection = (pred_boundary * target_boundary).sum(dim=(0, 2, 3))
    denominator = pred_boundary.sum(dim=(0, 2, 3)) + target_boundary.sum(
        dim=(0, 2, 3)
    )
    losses = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    if class_available is not None:
        losses = losses[class_available]
    return losses.mean()


class AICCalibrationHead(nn.Module):
    """Calibrate seven binary evidences into eight mutually exclusive classes.

    Channel zero is the residual background class (AIC ID 1). The foreground
    channels start at channel one and correspond to AIC IDs 2..8.
    """

    def __init__(
        self,
        num_foreground: int = 7,
        hidden_dim: int = 64,
        use_fpn_context: bool = False,
        context_channels: int = 256,
        context_levels: int = 3,
    ) -> None:
        super().__init__()
        self.num_foreground = num_foreground
        self.use_fpn_context = use_fpn_context
        self.context_levels = context_levels
        input_dim = num_foreground * 2 + 2
        self.delta = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, NUM_CLASSES, kernel_size=1),
        )
        # Start close to an evidence-based closed-set classifier. The final
        # convolution is zero so its residual cannot disrupt the first step.
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.foreground_scale = nn.Parameter(torch.ones(num_foreground))
        self.foreground_bias = nn.Parameter(torch.zeros(num_foreground))
        self.background_bias = nn.Parameter(torch.zeros(1))
        if use_fpn_context:
            context_hidden = hidden_dim // 2
            self.context_projections = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            context_channels,
                            context_hidden,
                            kernel_size=1,
                            bias=False,
                        ),
                        nn.GroupNorm(8, context_hidden),
                        nn.GELU(),
                    )
                    for _ in range(context_levels)
                ]
            )
            self.context_delta = nn.Sequential(
                nn.Conv2d(
                    context_hidden * context_levels,
                    hidden_dim,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.GroupNorm(8, hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, NUM_CLASSES, kernel_size=1),
            )
            nn.init.zeros_(self.context_delta[-1].weight)
            nn.init.zeros_(self.context_delta[-1].bias)

    def forward(
        self,
        mask_logits: torch.Tensor,
        presence_logits: torch.Tensor,
        fpn_features: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if mask_logits.ndim != 4:
            raise ValueError(f"Expected [B,7,H,W] mask logits, got {mask_logits.shape}")
        if presence_logits.shape != mask_logits.shape[:2]:
            raise ValueError(
                f"Presence shape {presence_logits.shape} does not match "
                f"mask shape {mask_logits.shape[:2]}"
            )

        mask_probability = mask_logits.sigmoid()
        presence_probability = presence_logits.sigmoid()[:, :, None, None]
        evidence = mask_probability * presence_probability
        evidence_logits = _logit(evidence)
        residual_background = (1.0 - evidence.max(dim=1, keepdim=True).values).clamp(
            1.0e-4, 1.0 - 1.0e-4
        )
        shared_context = mask_logits.mean(dim=1, keepdim=True)

        correction_input = torch.cat(
            [
                evidence_logits,
                presence_logits[:, :, None, None].expand_as(evidence_logits),
                residual_background,
                shared_context,
            ],
            dim=1,
        )
        residual = self.delta(correction_input)
        if self.use_fpn_context:
            if fpn_features is None or len(fpn_features) < self.context_levels:
                raise ValueError(
                    f"Expected at least {self.context_levels} FPN features, "
                    f"got {0 if fpn_features is None else len(fpn_features)}"
                )
            target_size = mask_logits.shape[-2:]
            projected = []
            for projection, feature in zip(
                self.context_projections,
                fpn_features[: self.context_levels],
            ):
                feature = getattr(feature, "tensors", feature)
                value = projection(feature)
                if value.shape[-2:] != target_size:
                    value = F.interpolate(
                        value,
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                projected.append(value)
            residual = residual + self.context_delta(torch.cat(projected, dim=1))
        foreground = (
            evidence_logits * self.foreground_scale.view(1, -1, 1, 1)
            + self.foreground_bias.view(1, -1, 1, 1)
            + residual[:, 1:]
        )
        background = (
            _logit(residual_background)
            + self.background_bias.view(1, 1, 1, 1)
            + residual[:, :1]
        )
        return torch.cat([background, foreground], dim=1)


class AICHighResolutionRefiner(nn.Module):
    """Refine SAM3.1 logits at input resolution using image boundary cues."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, hidden_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, hidden_dim // 2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(
                NUM_CLASSES + hidden_dim // 2,
                hidden_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, NUM_CLASSES, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(
        self,
        logits: torch.Tensor,
        normalized_image: torch.Tensor,
    ) -> torch.Tensor:
        logits = F.interpolate(
            logits,
            size=normalized_image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        image_features = self.image_encoder(normalized_image)
        return logits + self.refine(torch.cat([logits, image_features], dim=1))


class AICDeepFPNRefiner(nn.Module):
    """Top-down semantic refinement over SAM3.1's three trained FPN levels."""

    def __init__(
        self,
        context_channels: int = 256,
        hidden_dim: int = 64,
        context_levels: int = 3,
    ) -> None:
        super().__init__()
        self.context_levels = context_levels
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        context_channels,
                        hidden_dim,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(context_levels)
            ]
        )
        self.top_down = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(8, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(context_levels - 1)
            ]
        )
        self.output = nn.Sequential(
            nn.Conv2d(
                hidden_dim + NUM_CLASSES,
                hidden_dim * 2,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, hidden_dim * 2),
            nn.GELU(),
            nn.Conv2d(hidden_dim * 2, NUM_CLASSES, kernel_size=1),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(
        self,
        logits: torch.Tensor,
        fpn_features: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(fpn_features) < self.context_levels:
            raise ValueError(
                f"Expected at least {self.context_levels} FPN features, "
                f"got {len(fpn_features)}"
            )
        projected = [
            projection(getattr(feature, "tensors", feature))
            for projection, feature in zip(
                self.projections,
                fpn_features[: self.context_levels],
            )
        ]
        value = projected[-1]
        for block, skip in zip(
            self.top_down,
            reversed(projected[:-1]),
        ):
            value = F.interpolate(
                value,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            value = block(value + skip)
        resized_logits = F.interpolate(
            logits,
            size=value.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return resized_logits + self.output(
            torch.cat([resized_logits, value], dim=1)
        )


class AICDirectSemanticHead(nn.Module):
    """Predict an eight-class residual from SAM3.1's three FPN features."""

    def __init__(
        self,
        context_channels: int = 256,
        hidden_dim: int = 128,
        context_levels: int = 3,
    ) -> None:
        super().__init__()
        self.context_levels = context_levels
        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        context_channels,
                        hidden_dim,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.GroupNorm(16, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(context_levels)
            ]
        )
        self.top_down = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        hidden_dim,
                        hidden_dim,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(16, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(context_levels - 1)
            ]
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(
                hidden_dim * context_levels,
                hidden_dim * 2,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(16, hidden_dim * 2),
            nn.GELU(),
            nn.Conv2d(
                hidden_dim * 2,
                hidden_dim,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(16, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, NUM_CLASSES, kernel_size=1),
        )
        # Preserve the complete Prompt path at initialization while allowing
        # the direct multiclass residual to learn immediately.
        nn.init.zeros_(self.classifier[-1].weight)
        nn.init.zeros_(self.classifier[-1].bias)

    def forward(
        self,
        prompt_logits: torch.Tensor,
        fpn_features: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(fpn_features) < self.context_levels:
            raise ValueError(
                f"Expected at least {self.context_levels} FPN features, "
                f"got {len(fpn_features)}"
            )
        values = [
            projection(getattr(feature, "tensors", feature))
            for projection, feature in zip(
                self.projections,
                fpn_features[: self.context_levels],
            )
        ]
        for level in range(self.context_levels - 1, 0, -1):
            upsampled = F.interpolate(
                values[level],
                size=values[level - 1].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            values[level - 1] = self.top_down[level - 1](
                values[level - 1] + upsampled
            )
        target_size = values[0].shape[-2:]
        fused_features = torch.cat(
            [
                value
                if value.shape[-2:] == target_size
                else F.interpolate(
                    value,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
                for value in values
            ],
            dim=1,
        )
        prompt_logits = F.interpolate(
            prompt_logits,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        return prompt_logits + self.classifier(fused_features)


class AICClosedSetLoss(nn.Module):
    """Stage-1 closed-set objective with explicit Ignore and negative presence."""

    def __init__(
        self,
        stage: str = "stage1",
        ce_weight: float | None = None,
        dice_weight: float | None = None,
        binary_weight: float | None = None,
        presence_weight: float | None = None,
        lovasz_weight: float | None = None,
        boundary_weight: float | None = None,
        class_weight_profile: str = "sqrt_inv",
        class_weights: Sequence[float] | None = None,
        hard_pixel_fraction: float = 1.0,
    ) -> None:
        super().__init__()
        if stage not in {"stage1", "lovasz", "boundary", "stage2"}:
            raise ValueError(f"Unknown loss stage: {stage}")
        profiles = {
            "sqrt_inv": CLASS_WEIGHTS,
            "mild": MILD_CLASS_WEIGHTS,
            "uniform": UNIFORM_CLASS_WEIGHTS,
        }
        if class_weight_profile not in profiles:
            raise ValueError(
                f"Unknown class weight profile: {class_weight_profile}"
            )
        selected_class_weights = (
            tuple(float(weight) for weight in class_weights)
            if class_weights is not None
            else profiles[class_weight_profile]
        )
        if (
            len(selected_class_weights) != NUM_CLASSES
            or not all(
                math.isfinite(weight) and weight > 0.0
                for weight in selected_class_weights
            )
        ):
            raise ValueError(
                f"class_weights must contain {NUM_CLASSES} positive finite values"
            )
        if not 0.0 < hard_pixel_fraction <= 1.0:
            raise ValueError("hard_pixel_fraction must be in (0, 1]")
        self.stage = stage
        self.class_weight_profile = (
            "custom" if class_weights is not None else class_weight_profile
        )
        self.hard_pixel_fraction = hard_pixel_fraction
        default_ce_weight = (
            0.40
            if stage == "stage2"
            else 0.45
            if stage == "lovasz"
            else 0.50
            if stage == "boundary"
            else 0.55
        )
        default_binary_weight = (
            0.10 if stage in {"lovasz", "stage2"} else 0.15
        )
        default_lovasz_weight = (
            0.15
            if stage in {"lovasz", "stage2"}
            else 0.0
        )
        default_boundary_weight = (
            0.05
            if stage in {"boundary", "stage2"}
            else 0.0
        )
        self.ce_weight = (
            default_ce_weight if ce_weight is None else float(ce_weight)
        )
        self.dice_weight = 0.25 if dice_weight is None else float(dice_weight)
        self.binary_weight = (
            default_binary_weight
            if binary_weight is None
            else float(binary_weight)
        )
        self.presence_weight = (
            0.05 if presence_weight is None else float(presence_weight)
        )
        self.lovasz_weight = (
            default_lovasz_weight
            if lovasz_weight is None
            else float(lovasz_weight)
        )
        self.boundary_weight = (
            default_boundary_weight
            if boundary_weight is None
            else float(boundary_weight)
        )
        objective_weights = (
            self.ce_weight,
            self.dice_weight,
            self.binary_weight,
            self.presence_weight,
            self.lovasz_weight,
            self.boundary_weight,
        )
        if (
            not all(
                math.isfinite(weight) and weight >= 0.0
                for weight in objective_weights
            )
            or sum(objective_weights) <= 0.0
        ):
            raise ValueError(
                "Loss weights must be finite, non-negative, and nonzero"
            )
        self.register_buffer(
            "class_weights",
            torch.tensor(selected_class_weights, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "foreground_class_ids",
            torch.tensor(FOREGROUND_CLASS_IDS, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        closed_logits: torch.Tensor,
        mask_logits: torch.Tensor,
        presence_logits: torch.Tensor,
        labels: torch.Tensor,
        supervised_classes: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if closed_logits.ndim != 4 or mask_logits.ndim != 4:
            raise ValueError("Closed and binary logits must be [B,C,H,W]")
        if supervised_classes is None:
            supervised_classes = torch.ones(
                closed_logits.shape[0],
                NUM_CLASSES,
                dtype=torch.bool,
                device=closed_logits.device,
            )
        else:
            supervised_classes = supervised_classes.to(
                device=closed_logits.device,
                dtype=torch.bool,
            )
        if supervised_classes.shape != closed_logits.shape[:2]:
            raise ValueError(
                "supervised_classes must be [B,8], got "
                f"{supervised_classes.shape}"
            )
        target = F.interpolate(
            labels[:, None].float(),
            size=closed_logits.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()
        valid = target != 0
        if not bool(valid.any()):
            zero = (
                closed_logits.sum()
                + mask_logits.sum()
                + presence_logits.sum()
            ) * 0.0
            return {
                "loss": zero,
                "loss_ce": zero.detach(),
                "loss_dice": zero.detach(),
                "loss_binary": zero.detach(),
                "loss_presence": zero.detach(),
                "loss_lovasz": zero.detach(),
                "loss_boundary": zero.detach(),
                "valid_fraction": zero.detach(),
            }
        target_index = (target - 1).masked_fill(~valid, -100)
        flat_target = target_index.clamp_min(0).flatten(1)
        target_available = supervised_classes.gather(1, flat_target).reshape_as(
            target_index
        )
        if bool((valid & ~target_available).any()):
            raise ValueError("Labels contain a class unavailable for supervision")
        class_weights = self.class_weights.to(
            device=closed_logits.device,
            dtype=closed_logits.dtype,
        )
        class_mask = supervised_classes[:, :, None, None]
        classification_logits = closed_logits.float().masked_fill(
            ~class_mask,
            -1.0e4,
        )
        if self.hard_pixel_fraction < 1.0:
            loss_ce_map = F.cross_entropy(
                classification_logits,
                target_index,
                weight=class_weights.float(),
                ignore_index=-100,
                reduction="none",
            )
            valid_losses = loss_ce_map[valid]
            valid_targets = target_index[valid]
            hard_count = max(
                1,
                int(round(valid_losses.numel() * self.hard_pixel_fraction)),
            )
            hard_losses, hard_indices = torch.topk(
                valid_losses,
                k=min(hard_count, valid_losses.numel()),
                sorted=False,
            )
            hard_weights = class_weights.float()[valid_targets[hard_indices]]
            loss_ce = hard_losses.sum() / hard_weights.sum().clamp_min(1.0e-6)
        else:
            loss_ce = F.cross_entropy(
                classification_logits,
                target_index,
                weight=class_weights.float(),
                ignore_index=-100,
            )
        probabilities = classification_logits.softmax(dim=1)
        one_hot = F.one_hot(
            target.clamp(min=1, max=NUM_CLASSES) - 1,
            num_classes=NUM_CLASSES,
        ).permute(0, 3, 1, 2).float()
        valid_float = valid[:, None].float() * class_mask.float()
        probabilities = probabilities * valid_float
        one_hot = one_hot * valid_float
        intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
        denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
        class_available = supervised_classes.any(dim=0)
        loss_dice = (
            1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
        )[class_available].mean()

        binary_label = F.interpolate(
            labels[:, None].float(),
            size=mask_logits.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()
        binary_valid = binary_label != 0
        binary_target = (
            binary_label[:, None]
            == self.foreground_class_ids.to(binary_label.device)[
                None,
                :,
                None,
                None,
            ]
        ).float()
        binary_valid = binary_valid[:, None].expand_as(binary_target)
        binary_valid = (
            binary_valid
            & supervised_classes[:, 1:, None, None]
        )
        if bool(binary_valid.any()):
            binary_loss_map = F.binary_cross_entropy_with_logits(
                mask_logits.float(),
                binary_target,
                reduction="none",
            )
            loss_binary = binary_loss_map.masked_select(binary_valid).mean()
        else:
            loss_binary = closed_logits.sum() * 0.0

        presence_target = (
            labels[:, None] == self.foreground_class_ids.to(labels.device)[None, :, None, None]
        ).any(dim=(-1, -2)).float()
        presence_loss_map = F.binary_cross_entropy_with_logits(
            presence_logits.float(),
            presence_target,
            reduction="none",
        )
        foreground_supervised = supervised_classes[:, 1:]
        loss_presence = presence_loss_map.masked_select(
            foreground_supervised
        ).mean()
        zero = probabilities.sum() * 0.0
        if self.lovasz_weight > 0:
            lovasz_losses = [
                lovasz_softmax_loss(
                    probabilities[index : index + 1],
                    target_index[index : index + 1].clamp_min(0),
                    valid[index : index + 1],
                )
                for index in range(probabilities.shape[0])
            ]
            loss_lovasz = torch.stack(lovasz_losses).mean()
        else:
            loss_lovasz = zero
        loss_boundary = (
            boundary_dice_loss(
                probabilities,
                one_hot,
                valid,
                class_available=class_available,
            )
            if self.boundary_weight > 0
            else zero
        )

        total = (
            self.ce_weight * loss_ce
            + self.dice_weight * loss_dice
            + self.binary_weight * loss_binary
            + self.presence_weight * loss_presence
            + self.lovasz_weight * loss_lovasz
            + self.boundary_weight * loss_boundary
        )
        return {
            "loss": total,
            "loss_ce": loss_ce.detach(),
            "loss_dice": loss_dice.detach(),
            "loss_binary": loss_binary.detach(),
            "loss_presence": loss_presence.detach(),
            "loss_lovasz": loss_lovasz.detach(),
            "loss_boundary": loss_boundary.detach(),
            "valid_fraction": valid.float().mean().detach(),
        }


def new_metric_state(device: torch.device | str = "cpu") -> dict[str, Any]:
    return {
        "confusion": torch.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=torch.float64,
            device=device,
        ),
        "valid_pixels": torch.zeros(1, dtype=torch.float64, device=device),
    }


@torch.no_grad()
def update_metrics(
    state: dict[str, Any],
    closed_logits: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    logits = F.interpolate(
        closed_logits.float(),
        size=labels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    prediction = logits.argmax(dim=1) + 1
    valid = labels != 0
    encoded = (labels[valid] - 1) * NUM_CLASSES + (prediction[valid] - 1)
    state["confusion"] += torch.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES,
    ).reshape(NUM_CLASSES, NUM_CLASSES).to(dtype=torch.float64)
    state["valid_pixels"] += valid.sum()


def finalize_metrics(state: dict[str, Any]) -> dict[str, Any]:
    confusion = state["confusion"].cpu()
    true_positive = confusion.diag()
    gt_pixels = confusion.sum(dim=1)
    pred_pixels = confusion.sum(dim=0)
    union = gt_pixels + pred_pixels - true_positive
    iou = torch.where(union > 0, true_positive / union, torch.zeros_like(union))
    precision = torch.where(
        pred_pixels > 0,
        true_positive / pred_pixels,
        torch.zeros_like(pred_pixels),
    )
    recall = torch.where(
        gt_pixels > 0,
        true_positive / gt_pixels,
        torch.zeros_like(gt_pixels),
    )
    f1 = torch.where(
        precision + recall > 0,
        2.0 * precision * recall / (precision + recall),
        torch.zeros_like(precision),
    )
    micro = true_positive.sum() / gt_pixels.sum().clamp_min(1.0)
    present_classes = gt_pixels > 0
    miou_present = (
        iou[present_classes].mean()
        if bool(present_classes.any())
        else torch.zeros((), dtype=iou.dtype)
    )
    mean_f1_present = (
        f1[present_classes].mean()
        if bool(present_classes.any())
        else torch.zeros((), dtype=f1.dtype)
    )
    return {
        "miou": float(iou.mean().item()),
        "miou_present": float(miou_present.item()),
        "mean_f1": float(f1.mean().item()),
        "mean_f1_present": float(mean_f1_present.item()),
        "evaluated_class_ids": [
            class_id
            for class_id, is_present in enumerate(
                present_classes.tolist(),
                start=1,
            )
            if is_present
        ],
        "micro_precision": float(micro.item()),
        "micro_recall": float(micro.item()),
        "micro_f1": float(micro.item()),
        "per_class_iou": {
            str(class_id): float(iou[index].item())
            for index, class_id in enumerate(range(1, NUM_CLASSES + 1))
        },
        "per_class_precision": {
            str(class_id): float(precision[index].item())
            for index, class_id in enumerate(range(1, NUM_CLASSES + 1))
        },
        "per_class_recall": {
            str(class_id): float(recall[index].item())
            for index, class_id in enumerate(range(1, NUM_CLASSES + 1))
        },
        "per_class_f1": {
            str(class_id): float(f1[index].item())
            for index, class_id in enumerate(range(1, NUM_CLASSES + 1))
        },
        "pred_gt_ratio": {
            str(class_id): float(
                (pred_pixels[index] / gt_pixels[index].clamp_min(1.0)).item()
            )
            for index, class_id in enumerate(range(1, NUM_CLASSES + 1))
        },
        "valid_pixels": int(state["valid_pixels"].item()),
        "confusion_matrix": confusion.to(dtype=torch.int64).tolist(),
    }
