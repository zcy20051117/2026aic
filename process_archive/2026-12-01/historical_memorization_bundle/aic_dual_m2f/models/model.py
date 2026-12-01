from __future__ import annotations
import torch
from torch import nn
from .fusion import projection


class SingleEncoderMask2Former(nn.Module):
    """Frozen DINO, trainable spatial adapter, projections and full decoder."""

    def __init__(self, dino_adapter, decoder, channels=256, fft=None):
        super().__init__()
        self.dino_adapter=dino_adapter
        self.projection=nn.ModuleDict({str(i):projection(dino_adapter.backbone.embed_dim,channels)
                                      for i in range(1,5)})
        self.decoder=decoder
        self.spectral=None
        if fft and fft.get('enabled',False):
            from .frequency import SpectralResidual
            self.spectral=SpectralResidual(channels=channels,**{k:v for k,v in fft.items() if k!='enabled'})
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.feature_shapes={}

    def train(self,mode=True):
        super().train(mode)
        self.dino_adapter.backbone.train(mode)
        return self

    def forward(self,rgb):
        if rgb.ndim!=4 or rgb.shape[1]!=3 or any(s%32 for s in rgb.shape[-2:]):
            raise ValueError('Expected RGB [B,3,H,W] with H,W divisible by 32')
        features=self.dino_adapter((rgb-self.rgb_mean)/self.rgb_std)
        projected={key:self.projection[key](value) for key,value in features.items()}
        if self.spectral is not None:projected['1']=self.spectral(projected['1'])
        self.feature_shapes={name:{key:list(value.shape) for key,value in group.items()}
                             for name,group in [('dino',features),('projected',projected)]}
        return self.decoder(projected)

    def assert_frozen(self):
        backbone=self.dino_adapter.backbone
        if any(p.requires_grad or p.grad is not None for p in backbone.parameters()):
            raise RuntimeError('DINO backbone is not frozen')
        if any(m.training for m in backbone.modules()):
            raise RuntimeError('DINO backbone is in training mode')

class DualEncoderMask2Former(nn.Module):
    def __init__(self,dino_adapter,yolo_backbone,fusion,decoder):
        super().__init__()
        self.dino_adapter=dino_adapter
        self.yolo_backbone=yolo_backbone
        self.fusion=fusion
        self.decoder=decoder
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
        self.feature_shapes={}

    def train(self,mode=True):
        super().train(mode)
        self.dino_adapter.backbone.train(mode)
        self.yolo_backbone.eval()
        return self

    def forward(self,rgb):
        if rgb.ndim!=4 or rgb.shape[1]!=3 or any(s%32 for s in rgb.shape[-2:]):
            raise ValueError('Expected RGB [B,3,H,W] with H,W divisible by 32')
        dino=self.dino_adapter((rgb-self.rgb_mean)/self.rgb_std)
        yolo=self.yolo_backbone(rgb)
        fused=self.fusion(dino,yolo)
        self.feature_shapes={name:{key:list(value.shape) for key,value in group.items()}
                             for name,group in [('dino',dino),('yolo',yolo),('fused',fused)]}
        return self.decoder(fused)

    def assert_frozen(self):
        for name,module in [('dino',self.dino_adapter.backbone),('yolo',self.yolo_backbone)]:
            if any(p.requires_grad or p.grad is not None for p in module.parameters()):
                raise RuntimeError(f'{name} backbone is not frozen')
            if any(m.training for m in module.modules()): raise RuntimeError(f'{name} backbone is in training mode')
