"""Shared-parameter gradient utilities for conflict-aware AIC training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


GradientGroup = list[torch.Tensor]


def parse_class_buckets(value: str, num_classes: int) -> list[tuple[int, ...]]:
    """Parse `1;2,3;4` and require an exact, disjoint class partition."""
    buckets = []
    for group in value.split(";"):
        ids = tuple(
            sorted(
                {
                    int(class_id.strip())
                    for class_id in group.split(",")
                    if class_id.strip()
                }
            )
        )
        if not ids:
            raise ValueError("Each PCGrad bucket must include at least one class")
        buckets.append(ids)
    if len(buckets) < 2:
        raise ValueError("PCGrad requires at least two class buckets")
    flattened = [class_id for bucket in buckets for class_id in bucket]
    if (
        len(flattened) != len(set(flattened))
        or set(flattened) != set(range(1, num_classes + 1))
    ):
        raise ValueError(
            "PCGrad buckets must partition every class ID exactly once"
        )
    return buckets


def select_shared_probe_parameters(
    model: torch.nn.Module,
    probe_block_count: int,
) -> list[tuple[str, torch.nn.Parameter]]:
    """Select the audited shared semantic parameters for gradient surgery."""
    if probe_block_count < 1:
        raise ValueError("probe_block_count must be positive")
    trained = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    block_ids = [
        int(name.split(".")[5])
        for name, _ in trained
        if name.startswith("sam3.backbone.vision_backbone.trunk.blocks.")
    ]
    first_probe_block = max(block_ids) - probe_block_count + 1 if block_ids else 0
    prefixes = (
        "calibration_head.",
        "refinement_head.",
        "output_bias",
        "sam3.segmentation_head.",
        "sam3.transformer.",
    )
    probes = []
    for name, parameter in trained:
        is_final_block = (
            name.startswith("sam3.backbone.vision_backbone.trunk.blocks.")
            and int(name.split(".")[5]) >= first_probe_block
        )
        if is_final_block or name.startswith(prefixes):
            probes.append((name, parameter))
    if not probes:
        raise RuntimeError("No shared trainable parameters selected for PCGrad")
    return probes


def bucketed_weighted_cross_entropy(
    closed_logits: torch.Tensor,
    labels: torch.Tensor,
    supervised_classes: torch.Tensor,
    class_weights: torch.Tensor,
    buckets: Sequence[Sequence[int]],
) -> list[torch.Tensor]:
    """Return CE components whose sum exactly equals weighted multiclass CE."""
    target = F.interpolate(
        labels[:, None].float(),
        size=closed_logits.shape[-2:],
        mode="nearest",
    ).squeeze(1).long()
    valid = target != 0
    target_index = (target - 1).masked_fill(~valid, -100)
    available = supervised_classes.gather(
        1,
        target_index.clamp_min(0).flatten(1),
    ).reshape_as(target_index)
    if bool((valid & ~available).any()):
        raise ValueError("Labels contain a class unavailable for supervision")

    class_mask = supervised_classes[:, :, None, None].to(dtype=torch.bool)
    classification_logits = closed_logits.float().masked_fill(
        ~class_mask,
        -1.0e4,
    )
    per_pixel = F.cross_entropy(
        classification_logits,
        target_index,
        ignore_index=-100,
        reduction="none",
    )
    weights = class_weights.to(
        device=closed_logits.device,
        dtype=per_pixel.dtype,
    )
    valid_target = target_index.clamp_min(0)
    pixel_weights = weights[valid_target]
    denominator = pixel_weights[valid].sum().clamp_min(1.0e-6)
    zero = closed_logits.sum() * 0.0
    losses = []
    for bucket in buckets:
        bucket_ids = torch.tensor(
            [class_id - 1 for class_id in bucket],
            device=closed_logits.device,
            dtype=target_index.dtype,
        )
        bucket_mask = valid & torch.isin(target_index, bucket_ids)
        if bool(bucket_mask.any()):
            losses.append(
                (per_pixel[bucket_mask] * pixel_weights[bucket_mask]).sum()
                / denominator
            )
        else:
            losses.append(zero)
    return losses


def new_gradient_accumulators(
    bucket_count: int,
    parameters: Sequence[torch.nn.Parameter],
) -> list[GradientGroup]:
    return [
        [torch.zeros_like(parameter, memory_format=torch.preserve_format) for parameter in parameters]
        for _ in range(bucket_count)
    ]


def add_gradients(
    accumulator: GradientGroup,
    gradients: Sequence[torch.Tensor | None],
) -> None:
    if len(accumulator) != len(gradients):
        raise ValueError("Gradient accumulator and gradients must align")
    for destination, gradient in zip(accumulator, gradients):
        if gradient is not None:
            destination.add_(gradient.detach())


def average_gradients_across_ranks(
    gradient_groups: list[GradientGroup],
) -> None:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    world_size = torch.distributed.get_world_size()
    for group in gradient_groups:
        for gradient in group:
            torch.distributed.all_reduce(gradient, op=torch.distributed.ReduceOp.SUM)
            gradient.div_(world_size)


def group_dot(left: GradientGroup, right: GradientGroup) -> torch.Tensor:
    if len(left) != len(right):
        raise ValueError("Gradient groups must align")
    total = left[0].new_zeros(())
    for left_value, right_value in zip(left, right):
        total = total + torch.sum(left_value.float() * right_value.float())
    return total


def group_norm_square(group: GradientGroup) -> torch.Tensor:
    return group_dot(group, group)


def project_conflicting_gradients(
    gradient_groups: list[GradientGroup],
    conflict_cosine_threshold: float = 0.0,
    anchor_index: int | None = None,
) -> tuple[list[GradientGroup], list[tuple[int, int, float]]]:
    """Project conflicts, optionally preserving one bucket as an anchor."""
    if not -1.0 <= conflict_cosine_threshold <= 0.0:
        raise ValueError("conflict_cosine_threshold must be in [-1, 0]")
    if anchor_index is not None and not 0 <= anchor_index < len(gradient_groups):
        raise ValueError("anchor_index is outside the gradient groups")
    projected = [
        [gradient.detach().clone() for gradient in group]
        for group in gradient_groups
    ]
    conflicts = []
    pairs = (
        [
            (left_index, anchor_index)
            for left_index in range(len(gradient_groups))
            if left_index != anchor_index
        ]
        if anchor_index is not None
        else [
            (left_index, right_index)
            for left_index in range(len(gradient_groups))
            for right_index in range(len(gradient_groups))
            if left_index != right_index
        ]
    )
    for left_index, right_index in pairs:
        left = projected[left_index]
        reference = gradient_groups[right_index]
        left_norm_square = group_norm_square(left)
        reference_norm_square = group_norm_square(reference)
        if (
            float(left_norm_square.item()) <= 1.0e-12
            or float(reference_norm_square.item()) <= 1.0e-12
        ):
            continue
        dot = group_dot(left, reference)
        cosine = dot / (
            left_norm_square.sqrt() * reference_norm_square.sqrt()
        ).clamp_min(1.0e-12)
        if float(cosine.item()) >= conflict_cosine_threshold:
            continue
        coefficient = dot / reference_norm_square.clamp_min(1.0e-12)
        for value, reference_value in zip(left, reference):
            value.sub_(reference_value, alpha=float(coefficient.item()))
        conflicts.append((left_index, right_index, float(dot.item())))
    return projected, conflicts


def summed_gradients(gradient_groups: list[GradientGroup]) -> GradientGroup:
    if not gradient_groups:
        raise ValueError("At least one gradient group is required")
    return [
        torch.stack(values, dim=0).sum(dim=0)
        for values in zip(*gradient_groups)
    ]


def apply_gradient_correction(
    parameters: Sequence[torch.nn.Parameter],
    original: list[GradientGroup],
    projected: list[GradientGroup],
) -> float:
    """Replace the selected original contribution with its PCGrad projection."""
    original_sum = summed_gradients(original)
    projected_sum = summed_gradients(projected)
    squared_norm = original_sum[0].new_zeros(())
    for parameter, old_value, new_value in zip(
        parameters,
        original_sum,
        projected_sum,
    ):
        correction = new_value - old_value
        squared_norm += correction.float().square().sum()
        if parameter.grad is None:
            parameter.grad = correction
        else:
            parameter.grad.add_(correction.to(dtype=parameter.grad.dtype))
    return float(squared_norm.sqrt().item())
