"""Soft-target losses for AIC semantic self-distillation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def confidence_weighted_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """KL on valid pixels, weighted by the teacher's normalized confidence."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    teacher_logits = F.interpolate(
        teacher_logits.float(),
        size=student_logits.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    target = F.interpolate(
        labels[:, None].float(),
        size=student_logits.shape[-2:],
        mode="nearest",
    ).squeeze(1)
    valid = target != 0
    if not bool(valid.any()):
        return student_logits.sum() * 0.0

    confidence_probabilities = teacher_logits.softmax(dim=1)
    confidence_entropy = -(
        confidence_probabilities
        * confidence_probabilities.clamp_min(1.0e-6).log()
    ).sum(dim=1)
    reliability = (
        1.0
        - confidence_entropy / math.log(float(student_logits.shape[1]))
    ).clamp(0.0, 1.0).square()
    reliability = reliability * valid.to(dtype=reliability.dtype)

    teacher_probability = (teacher_logits / temperature).softmax(dim=1)
    teacher_log_probability = teacher_probability.clamp_min(1.0e-6).log()
    student_log_probability = F.log_softmax(
        student_logits.float() / temperature,
        dim=1,
    )
    pixel_kl = (
        teacher_probability
        * (teacher_log_probability - student_log_probability)
    ).sum(dim=1)
    return (
        (pixel_kl * reliability).sum()
        / reliability.sum().clamp_min(1.0)
        * temperature**2
    )
