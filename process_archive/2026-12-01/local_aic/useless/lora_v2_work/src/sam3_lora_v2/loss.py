"""Official semantic BCE/Dice reduction with AIC Ignore validity masking."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def presence_targets(target: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return class-present targets and the queries that contain valid pixels."""
    if target.shape != valid.shape or target.ndim < 2:
        raise ValueError("semantic target and valid mask must have identical query-first shapes")
    target = target.bool()
    valid = valid.bool()
    return (target & valid).flatten(1).any(1), valid.flatten(1).any(1)


def select_decoder_presence_logits(out_dict: dict, expected_count: int) -> torch.Tensor:
    """Select final decoder presence logits and enforce exact query alignment."""
    if "presence_logit_dec" not in out_dict or out_dict["presence_logit_dec"] is None:
        raise RuntimeError("decoder presence output is missing")
    logits = out_dict["presence_logit_dec"]
    if isinstance(logits, (list, tuple)):
        if not logits:
            raise RuntimeError("decoder presence output is empty")
        logits = logits[-1]
    if not isinstance(logits, torch.Tensor):
        raise TypeError("decoder presence output must be a tensor")
    if logits.numel() != expected_count:
        raise RuntimeError(
            f"decoder presence output expected {expected_count} query logits, got shape {tuple(logits.shape)}"
        )
    return logits.reshape(expected_count)


class OfficialMaskedSemanticCriterion(torch.nn.Module):
    def __init__(
        self,
        weight_dict,
        focal: bool = True,
        focal_alpha: float = 0.6,
        focal_gamma: float = 2.0,
        downsample: bool = False,
        presence_head: bool = True,
        presence_loss: bool = True,
    ) -> None:
        super().__init__()
        self.weight_dict = dict(weight_dict)
        self.focal = focal
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.downsample = downsample
        self.presence_head = presence_head
        self.presence_loss = presence_loss

    def forward(self, out_dict, targets, is_aux: bool = False):
        if is_aux:
            return {"core_loss": out_dict["semantic_seg"].sum() * 0}
        outputs = out_dict["semantic_seg"]
        target = targets["semantic_masks"].bool()
        valid = targets["valid_pixel_masks"].bool()
        if self.downsample:
            target = F.interpolate(
                target.float()[:, None], size=outputs.shape[-2:], mode="bilinear", align_corners=False
            )[:, 0].bool()
            valid = F.interpolate(valid.float()[:, None], size=outputs.shape[-2:], mode="nearest")[:, 0].bool()
        else:
            outputs = F.interpolate(outputs.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)

        logits = outputs[:, 0]
        zero = logits.sum() * 0
        present, supervised = presence_targets(target, valid)
        bce = []
        dice = []
        for index in range(len(logits)):
            if not valid[index].any():
                bce.append(zero)
                dice.append(zero)
                continue
            truth = target[index][valid[index]].float()
            prediction = logits[index][valid[index]]
            if self.focal:
                probability = prediction.sigmoid()
                cross_entropy = F.binary_cross_entropy_with_logits(prediction, truth, reduction="none")
                pt = probability * truth + (1 - probability) * (1 - truth)
                alpha = self.focal_alpha * truth + (1 - self.focal_alpha) * (1 - truth)
                bce.append((alpha * cross_entropy * (1 - pt).pow(self.focal_gamma)).mean())
            else:
                bce.append(F.binary_cross_entropy_with_logits(prediction, truth))
            probability = prediction.sigmoid()
            dice.append(1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1))

        semantic_loss = torch.stack(bce)[present].mean() if present.any() else zero
        dice_loss = torch.stack(dice)[present].mean() if present.any() else zero
        loss_presence = zero
        presence_accuracy = zero.detach()
        if self.presence_head and self.presence_loss:
            presence_logits = select_decoder_presence_logits(out_dict, len(present))
            if supervised.any():
                loss_presence = F.binary_cross_entropy_with_logits(
                    presence_logits[supervised].float(), present[supervised].float()
                )
                presence_accuracy = (
                    (presence_logits[supervised].sigmoid() > 0.5) == present[supervised]
                ).float().mean().detach()

        losses = {
            "loss_semantic_seg": semantic_loss,
            "loss_semantic_dice": dice_loss,
            "loss_semantic_presence": loss_presence,
            "presence_acc": presence_accuracy,
            "miou_semantic_seg": zero.detach(),
        }
        losses["core_loss"] = sum((losses[key] * weight for key, weight in self.weight_dict.items()), zero)
        return losses
