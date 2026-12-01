"""Unchanged ordinary Mask2Former losses, with four per-image source weights."""
import math
import torch
from aic_dual_m2f.losses.criterion import SourceWeightedSetCriterion
from aic_dual_m2f.losses.matcher import HungarianMatcher
from .sampler import SOURCES


class FourSourceCriterion(SourceWeightedSetCriterion):
    def __init__(self, *, source_weights, **kwargs):
        super().__init__(**kwargs)
        self.source_weights = {k: float(v) for k, v in source_weights.items()}
        if set(self.source_weights) != set(SOURCES) or any(not math.isfinite(v) or v <= 0 for v in self.source_weights.values()):
            raise ValueError('Four positive finite source weights are required')

    def forward(self, outputs, targets, sources, *, training=True, generator=None):
        if len(sources) != len(targets) or any(s not in self.source_weights for s in sources):
            raise ValueError('Invalid four-source tags')
        # Parent implementation supplies the identical matching, CE, mask and Dice.
        # LoveDA takes this same path; no class marginalization or pseudo-labels.
        main = self._single_layer(outputs, targets, generator=generator)
        per_image = sum(self.coefficients[k] * value for k, value in main.items())
        aux = torch.zeros_like(per_image)
        for output in outputs.get('aux_outputs', []):
            values = self._single_layer(output, targets, generator=generator)
            aux = aux + sum(self.coefficients[k] * value for k, value in values.items())
        per_image = per_image + aux
        weights = per_image.new_tensor([self.source_weights[s] for s in sources])
        total = (per_image * weights).mean() / self.expected_source_weight if training else per_image.mean()
        return {'loss_total': total, **{k: v.mean() for k, v in main.items()},
                'loss_aux': aux.mean(), 'per_image_total': per_image.detach()}


def make_criterion(config, normalizer):
    loss = config['loss']
    sampling = {k: loss[k] for k in ('num_points', 'oversample_ratio', 'importance_sample_ratio')}
    matcher = HungarianMatcher(class_cost=loss['class_weight'], mask_cost=loss['mask_weight'],
                               dice_cost=loss['dice_weight'], **sampling)
    return FourSourceCriterion(num_classes=8, matcher=matcher,
        source_weights=config['loveda']['source_weights'], expected_source_weight=normalizer, **loss)
