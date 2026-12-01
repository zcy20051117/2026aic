from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn

class FrozenYOLOBackbone(nn.Module):
    def __init__(self, weights):
        super().__init__()
        from ultralytics.nn.tasks import parse_model
        from ultralytics.utils.torch_utils import initialize_weights
        payload=torch.load(Path(weights),map_location='cpu',weights_only=True)
        if payload.get('format')!='aic_yolo_backbone_v1': raise ValueError('Expected audited YOLO backbone export')
        self.metadata=payload['metadata']
        yaml=deepcopy(self.metadata['model_yaml'])
        if yaml.get('nc')!=8 or yaml.get('scale')!='l': raise ValueError('Expected eight-class YOLO26L-sem')
        # Build the backbone only: no YOLO neck/head allocations or prediction path.
        yaml['head']=[]
        self.layers,_=parse_model(yaml,ch=3,verbose=False)
        if len(self.layers)!=11 or any(m.f!=-1 for m in self.layers):
            raise ValueError('Unexpected YOLO backbone computation graph')
        # SemanticSegmentationModel applies these non-state-dict attributes:
        # BatchNorm eps=1e-3, momentum=.03 and in-place activations.
        initialize_weights(self.layers)
        self.layers.load_state_dict(payload['state_dict'],strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, rgb):
        features={}
        x=rgb
        for index,layer in enumerate(self.layers):
            x=layer(x)
            if index in (4,6,10): features[{4:'2',6:'3',10:'4'}[index]]=x
        for key,stride in (('2',8),('3',16),('4',32)):
            if features[key].shape[1:] != (512,rgb.shape[-2]//stride,rgb.shape[-1]//stride):
                raise RuntimeError(f'Unexpected YOLO feature shape: {features[key].shape}')
        return features
