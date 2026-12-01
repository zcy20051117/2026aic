"""Official semantic BCE/Dice reduction with AIC Ignore validity masking."""
import torch
import torch.nn.functional as F


class OfficialMaskedSemanticCriterion(torch.nn.Module):
    def __init__(self, weight_dict, focal=True, focal_alpha=.6, focal_gamma=2., downsample=False, presence_head=True, presence_loss=False):
        super().__init__(); self.weight_dict=dict(weight_dict); self.focal=focal; self.focal_alpha=focal_alpha; self.focal_gamma=focal_gamma; self.downsample=downsample; self.presence_head=presence_head; self.presence_loss=presence_loss
    def forward(self, out_dict, targets, is_aux=False):
        if is_aux:return {'core_loss':out_dict['semantic_seg'].sum()*0}
        outputs=out_dict['semantic_seg']; target=targets['semantic_masks'].bool(); valid=targets['valid_pixel_masks'].bool()
        if self.downsample:
            target=F.interpolate(target.float()[:,None],size=outputs.shape[-2:],mode='bilinear',align_corners=False)[:,0].bool();valid=F.interpolate(valid.float()[:,None],size=outputs.shape[-2:],mode='nearest')[:,0].bool()
        else: outputs=F.interpolate(outputs.float(),size=target.shape[-2:],mode='bilinear',align_corners=False)
        logits=outputs[:,0]; zero=logits.sum()*0; pos=(target&valid).flatten(1).any(1); bce=[];dice=[]
        for i in range(len(logits)):
            if not valid[i].any():bce.append(zero);dice.append(zero);continue
            y=target[i][valid[i]].float();x=logits[i][valid[i]]
            if self.focal:
                p=x.sigmoid();ce=F.binary_cross_entropy_with_logits(x,y,reduction='none');pt=p*y+(1-p)*(1-y);alpha=self.focal_alpha*y+(1-self.focal_alpha)*(1-y);bce.append((alpha*ce*(1-pt).pow(self.focal_gamma)).mean())
            else:bce.append(F.binary_cross_entropy_with_logits(x,y))
            p=x.sigmoid();dice.append(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))
        seg=torch.stack(bce)[pos].mean() if pos.any() else zero; d=torch.stack(dice)[pos].mean() if pos.any() else zero
        losses={'loss_semantic_seg':seg,'loss_semantic_dice':d,'loss_semantic_presence':zero,'presence_acc':zero.detach(),'miou_semantic_seg':zero.detach()}
        losses['core_loss']=sum((losses[k]*w for k,w in self.weight_dict.items()),zero);return losses
