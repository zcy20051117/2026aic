"""Valid-pixel masking around the official SAM3 semantic BCE/Dice/presence path."""

import torch
import torch.nn.functional as F


class OfficialMaskedSemanticCriterion(torch.nn.Module):
    """Official semantic criterion with AIC's pixel-validity reduction only.

    This has the same input/output contract as ``SemanticSegCriterion`` and is
    therefore accepted by ``Sam3LossWrapper``.  The only extra target field is
    ``valid_pixel_masks``; it is propagated by :mod:`official_adapter` without
    modifying the upstream SAM3 checkout.
    """

    def __init__(
        self,
        weight_dict: dict[str, float],
        focal: bool = False,
        focal_alpha: float = 0.6,
        focal_gamma: float = 1.6,
        downsample: bool = True,
        presence_head: bool = True,
        presence_loss: bool = True,
    ):
        super().__init__()
        self.weight_dict = dict(weight_dict)
        self.focal = focal
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.downsample = downsample
        self.presence_head = presence_head
        self.presence_loss = presence_loss

    def forward(self, out_dict: dict[str, torch.Tensor], targets: dict[str, torch.Tensor], is_aux: bool = False) -> dict[str, torch.Tensor]:
        if is_aux:
            return {"core_loss": out_dict["semantic_seg"].sum() * 0.0}
        outputs = out_dict["semantic_seg"]
        presence_logit = out_dict.get("presence_logit")
        semantic_targets = targets["semantic_masks"].bool()
        valid_masks = targets["valid_pixel_masks"].bool()
        if semantic_targets.shape != valid_masks.shape:
            raise ValueError("semantic_masks and valid_pixel_masks must have identical shapes")
        if outputs.shape[0] != semantic_targets.shape[0] or outputs.shape[1] != 1:
            raise ValueError("one semantic logit channel is required for every query")

        if self.downsample:
            size = outputs.shape[-2:]
            with torch.no_grad():
                semantic_targets = F.interpolate(
                    semantic_targets.float().unsqueeze(1), size=size, mode="bilinear", align_corners=False
                ).squeeze(1).bool()
                # Validity is categorical, so this is intentionally nearest-neighbor.
                valid_masks = F.interpolate(
                    valid_masks.float().unsqueeze(1), size=size, mode="nearest"
                ).squeeze(1).bool()
        else:
            outputs = F.interpolate(outputs.float(), size=semantic_targets.shape[-2:], mode="bilinear", align_corners=False)

        logits = outputs.squeeze(1)
        zeros = logits.sum() * 0.0
        supervised = valid_masks.flatten(1).any(dim=1)
        presence_target = (semantic_targets & valid_masks).flatten(1).any(dim=1)
        per_seg: list[torch.Tensor] = []
        per_dice: list[torch.Tensor] = []
        for index in range(logits.shape[0]):
            valid = valid_masks[index]
            if not valid.any():
                per_seg.append(zeros)
                per_dice.append(zeros)
                continue
            logit = logits[index][valid]
            target = semantic_targets[index][valid].float()
            if self.focal:
                probability = logit.sigmoid()
                ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
                pt = probability * target + (1 - probability) * (1 - target)
                alpha = self.focal_alpha * target + (1 - self.focal_alpha) * (1 - target)
                per_seg.append((alpha * ce * (1 - pt).pow(self.focal_gamma)).mean())
            else:
                per_seg.append(F.binary_cross_entropy_with_logits(logit, target))
            probability = logit.sigmoid()
            numerator = 2 * (probability * target).sum()
            denominator = probability.sum() + target.sum()
            per_dice.append(1 - (numerator + 1) / (denominator + 1))
        per_seg_t = torch.stack(per_seg)
        per_dice_t = torch.stack(per_dice)

        if self.presence_head:
            positive = presence_target
            seg_loss = per_seg_t[positive].mean() if positive.any() else zeros
            dice_loss = per_dice_t[positive].mean() if positive.any() else zeros
            if self.presence_loss and presence_logit is None:
                raise ValueError("presence_loss requires a model presence_logit")
            if self.presence_loss and supervised.any():
                presence_loss = F.binary_cross_entropy_with_logits(
                    presence_logit.flatten()[supervised], presence_target.float()[supervised]
                )
                presence_acc = ((presence_logit.flatten()[supervised].sigmoid() > 0.5) == presence_target[supervised]).float().mean()
            else:
                presence_loss = zeros
                presence_acc = zeros.detach()
        else:
            seg_loss = per_seg_t[supervised].mean() if supervised.any() else zeros
            dice_loss = per_dice_t[supervised].mean() if supervised.any() else zeros
            presence_loss = zeros
            presence_acc = zeros.detach()

        pred = logits.sigmoid() > 0.5
        positive = presence_target
        if positive.any():
            intersection = ((pred & semantic_targets & valid_masks).flatten(1).sum(1)[positive]).float()
            union = (((pred | semantic_targets) & valid_masks).flatten(1).sum(1)[positive]).float()
            miou = (intersection / (union + 1e-8)).mean()
        else:
            miou = torch.ones((), device=logits.device)
        losses = {
            "loss_semantic_seg": seg_loss,
            "loss_semantic_dice": dice_loss,
            "loss_semantic_presence": presence_loss,
            "presence_acc": presence_acc,
            "miou_semantic_seg": miou,
        }
        core_loss = zeros
        for key, weight in self.weight_dict.items():
            if key not in losses:
                raise ValueError(f"unknown semantic loss weight key: {key}")
            core_loss = core_loss + losses[key] * weight
        losses["core_loss"] = core_loss
        return losses


class MaskedSemanticCriterion(torch.nn.Module):
    """SAM3 semantic-loss semantics with only AIC Ignore masking added.

    The caller supplies one binary target and validity mask per query. Empty but
    valid queries contribute only presence BCE, matching the official presence-head
    reduction; all-Ignore samples contribute no supervision.
    """

    def __init__(self, presence_head: bool = True, presence_loss: bool = True):
        super().__init__()
        self.presence_head = presence_head
        self.presence_loss = presence_loss

    def forward(
        self,
        logits: torch.Tensor,
        semantic_targets: torch.Tensor,
        valid_pixel_masks: torch.Tensor,
        presence_logits: torch.Tensor,
    ) -> dict[str, torch.Tensor | int]:
        if logits.ndim != 4 or logits.shape[1] != 1:
            raise ValueError("logits must be shaped (B,1,H,W)")
        if semantic_targets.shape != logits.shape[:1] + logits.shape[2:]:
            raise ValueError("semantic_targets must be shaped (B,H,W)")
        if valid_pixel_masks.shape != semantic_targets.shape:
            raise ValueError("valid_pixel_masks must match semantic_targets")
        if presence_logits.numel() != logits.shape[0]:
            raise ValueError("presence_logits must have one value per query")

        target = semantic_targets.bool()
        valid = valid_pixel_masks.bool()
        present = (target & valid).flatten(1).any(dim=1)
        supervised = valid.flatten(1).any(dim=1)
        zeros = logits.sum() * 0.0

        per_bce = []
        per_dice = []
        for index in range(logits.shape[0]):
            mask = valid[index]
            if not mask.any():
                per_bce.append(zeros)
                per_dice.append(zeros)
                continue
            logit = logits[index, 0][mask]
            tgt = target[index][mask].float()
            per_bce.append(F.binary_cross_entropy_with_logits(logit, tgt))
            probability = logit.sigmoid()
            numerator = 2 * (probability * tgt).sum()
            denominator = probability.sum() + tgt.sum()
            per_dice.append(1 - (numerator + 1.0) / (denominator + 1.0))
        bce = torch.stack(per_bce)
        dice = torch.stack(per_dice)

        if self.presence_head:
            positive = present
            if positive.any():
                semantic_bce = bce[positive].mean()
                semantic_dice = dice[positive].mean()
            else:
                semantic_bce = zeros
                semantic_dice = zeros
            if self.presence_loss and supervised.any():
                presence = F.binary_cross_entropy_with_logits(
                    presence_logits.flatten()[supervised], present[supervised].float()
                )
            else:
                presence = zeros
        else:
            semantic_bce = bce[supervised].mean() if supervised.any() else zeros
            semantic_dice = dice[supervised].mean() if supervised.any() else zeros
            presence = zeros

        return {
            "loss_semantic_seg": semantic_bce,
            "loss_semantic_dice": semantic_dice,
            "loss_semantic_presence": presence,
            "core_loss": semantic_bce + semantic_dice + presence,
            "presence_target": present.detach(),
            "skipped_all_ignore": int((~supervised).sum().item()),
        }
