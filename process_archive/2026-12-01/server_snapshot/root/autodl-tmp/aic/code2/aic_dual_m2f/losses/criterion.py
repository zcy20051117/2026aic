from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn
from .point_sampling import point_sample,sample_valid_point_coords

class SourceWeightedSetCriterion(nn.Module):
    """Per-image Mask2Former loss with a fixed expected source normalizer.

    All main and auxiliary components are weighted before batch reduction.
    This preserves trainadd's 0.5 factor even for homogeneous or B=1 batches.
    """
    def __init__(self,*,num_classes,matcher,class_weight,mask_weight,dice_weight,no_object_weight,
                 num_points,oversample_ratio,importance_sample_ratio,semantic_class_weights,
                 hard_source_weight=.5,expected_source_weight=1.):
        super().__init__()
        self.num_classes=num_classes;self.matcher=matcher
        self.coefficients={'loss_ce':class_weight,'loss_mask':mask_weight,'loss_dice':dice_weight}
        self.num_points=num_points;self.oversample_ratio=oversample_ratio
        self.importance_sample_ratio=importance_sample_ratio
        self.hard_source_weight=float(hard_source_weight);self.expected_source_weight=float(expected_source_weight)
        weights=torch.tensor([*semantic_class_weights,no_object_weight],dtype=torch.float32)
        if len(weights)!=num_classes+1 or not torch.isfinite(weights).all() or (weights<=0).any():
            raise ValueError('Invalid class weights')
        if not 0<self.hard_source_weight or not 0<self.expected_source_weight: raise ValueError('Invalid source weights')
        self.register_buffer('empty_weight',weights)

    def _single_layer(self,outputs,targets,*,generator=None):
        logits,masks=outputs['pred_logits'],outputs['pred_masks']
        assignments=self.matcher(outputs,targets,generator=generator)
        parts={k:[] for k in self.coefficients}
        for b,(source_idx,target_idx) in enumerate(assignments):
            zero=logits[b].sum()*0.+masks[b].sum()*0.
            ce,mask_loss,dice=zero,zero,zero
            target=targets[b]
            if not target['skip_supervision']:
                query_targets=torch.full((logits.shape[1],),self.num_classes,dtype=torch.long,device=logits.device)
                query_targets[source_idx]=target['labels'][target_idx]
                ce=F.cross_entropy(logits[b].float(),query_targets,weight=self.empty_weight.float())
                if source_idx.numel():
                    selected=masks[b,source_idx].float()
                    sample=sample_valid_point_coords(selected,target['valid_mask'],num_points=self.num_points,
                        oversample_ratio=self.oversample_ratio,importance_sample_ratio=self.importance_sample_ratio,generator=generator)
                    if sample.flat_indices.numel():
                        pred=point_sample(selected,sample.coords).float()
                        truth=target['masks'].float().flatten(1)[target_idx][:,sample.flat_indices]
                        mask_loss=F.binary_cross_entropy_with_logits(pred,truth)
                        prob=pred.sigmoid()
                        dice=(1.-(2.*(prob*truth).sum(-1)+1.)/(prob.sum(-1)+truth.sum(-1)+1.)).mean()
            for name,value in zip(parts,(ce,mask_loss,dice)):parts[name].append(value)
        return {k:torch.stack(v) for k,v in parts.items()}

    def forward(self,outputs,targets,sources=None,*,training=True,generator=None):
        if len(targets)!=outputs['pred_logits'].shape[0] or not targets: raise ValueError('Invalid target batch')
        main=self._single_layer(outputs,targets,generator=generator)
        per_image=sum(self.coefficients[k]*v for k,v in main.items())
        aux=torch.zeros_like(per_image)
        for output in outputs.get('aux_outputs',[]):
            values=self._single_layer(output,targets,generator=generator)
            aux=aux+sum(self.coefficients[k]*v for k,v in values.items())
        per_image=per_image+aux
        if sources is None:sources=['original']*len(targets)
        if len(sources)!=len(targets) or any(s not in ('original','trainadd') for s in sources):
            raise ValueError('Invalid source tags')
        if training:
            weights=per_image.new_tensor([self.hard_source_weight if s=='trainadd' else 1. for s in sources])
            total=(per_image*weights).mean()/self.expected_source_weight
        else: total=per_image.mean()
        return {'loss_total':total,**{k:v.mean() for k,v in main.items()},'loss_aux':aux.mean(),
                'per_image_total':per_image.detach()}
