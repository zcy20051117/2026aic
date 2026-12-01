from __future__ import annotations
import torch
from torch import nn

def projection(in_channels, out_channels, kernel=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(32, out_channels), nn.GELU())

class MultiScaleFusion(nn.Module):
    """DINO-only stride 4; independently fuse strides 8, 16 and 32."""
    def __init__(self, dino_channels=1024, yolo_channels=(512,512,512), channels=256):
        super().__init__()
        self.dino_projection = nn.ModuleDict({str(i):projection(dino_channels,channels) for i in range(1,5)})
        self.yolo_projection = nn.ModuleDict({str(i):projection(c,channels) for i,c in zip(range(2,5),yolo_channels)})
        self.mix = nn.ModuleDict({str(i):projection(2*channels,channels,3) for i in range(2,5)})

    def forward(self, dino, yolo):
        if set(dino) != {'1','2','3','4'} or set(yolo) != {'2','3','4'}:
            raise ValueError('Feature keys do not match the four-scale fusion contract')
        result = {'1':self.dino_projection['1'](dino['1'])}
        for key in ('2','3','4'):
            a,b=dino[key],yolo[key]
            if a.shape[0] != b.shape[0] or a.shape[-2:] != b.shape[-2:]:
                raise ValueError(f'Misaligned features at scale {key}: {a.shape} vs {b.shape}')
            result[key]=self.mix[key](torch.cat((self.dino_projection[key](a),self.yolo_projection[key](b)),dim=1))
        return result
