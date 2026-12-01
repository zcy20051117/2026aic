"""Baseline-equivalent semantic BCE/Dice with GT=0 validity masking."""
import torch
import torch.nn.functional as F


class OfficialMaskedSemanticCriterion(torch.nn.Module):
    def __init__(self, weight_dict, focal=False, focal_alpha=.6, focal_gamma=1.6, downsample=True, presence_head=True, presence_loss=False):
        super().__init__(); self.weight_dict=dict(weight_dict); self.focal=focal; self.focal_alpha=focal_alpha; self.focal_gamma=focal_gamma; self.downsample=downsample; self.presence_head=presence_head; self.presence_loss=presence_loss
    def forward(self, out_dict, targets, is_aux=False):
        if is_aux: return {"core_loss": out_dict["semantic_seg"].sum()*0}
        outputs=out_dict["semantic_seg"]; target=targets["semantic_masks"].bool(); valid=targets["valid_pixel_masks"].bool()
        if self.downsample:
            target=F.interpolate(target.float()[:,None], size=outputs.shape[-2:], mode="bilinear", align_corners=False)[:,0].bool()
            valid=F.interpolate(valid.float()[:,None], size=outputs.shape[-2:], mode="nearest")[:,0].bool()
        else:
            outputs=F.interpolate(outputs.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
        logits=outputs[:,0]; zeros=logits.sum()*0; supervised=valid.flatten(1).any(1); positive=(target&valid).flatten(1).any(1)
        bce=[]; dice=[]
        for i in range(len(logits)):
            if not valid[i].any(): bce.append(zeros); dice.append(zeros); continue
            logit=logits[i][valid[i]]; truth=target[i][valid[i]].float()
            bce.append(F.binary_cross_entropy_with_logits(logit, truth))
            prob=logit.sigmoid(); dice.append(1-(2*(prob*truth).sum()+1)/(prob.sum()+truth.sum()+1))
        bce=torch.stack(bce); dice=torch.stack(dice)
        seg=bce[positive].mean() if positive.any() else zeros; d=dice[positive].mean() if positive.any() else zeros
        loss={"loss_semantic_seg":seg,"loss_semantic_dice":d,"loss_semantic_presence":zeros,"presence_acc":zeros.detach(),"miou_semantic_seg":zeros.detach()}
        loss["core_loss"]=sum((loss[k]*w for k,w in self.weight_dict.items()), zeros)
        return loss
