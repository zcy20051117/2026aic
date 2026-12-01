import bootstrap
import torch
from torch import nn
from aic_closed_set import AICClosedSetLoss


class FourSourceSAMLoss(nn.Module):
    """Weight each image's entire SAM objective, using one fixed normalizer."""
    def __init__(self, config, normalizer):
        super().__init__()
        self.base = AICClosedSetLoss(**config['loss'])
        self.source_weights = dict(config['data']['source_weights'])
        self.normalizer = float(normalizer)

    def forward(self, outputs, labels, sources):
        logits, masks, presence = outputs
        # Per-image reduction makes a mixed physical batch of two well-defined.
        values = [self.base(logits[i:i+1].float(), masks[i:i+1].float(),
                            presence[i:i+1].float(), labels[i:i+1])
                  for i in range(len(sources))]
        weights = logits.new_tensor([self.source_weights[s] for s in sources], dtype=torch.float32)
        result = {key: (torch.stack([v[key] for v in values]) * weights).mean() / self.normalizer
                  for key in values[0] if key.startswith('loss')}
        result['per_image_loss'] = torch.stack([v['loss'].detach() for v in values])
        return result
