from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from torch import Tensor,nn


class SpectralResidual(nn.Module):
    """Smooth, phase-preserving radial filtering on the stride-4 feature branch.

    All complex FFT operations run in float32. Positive real gains preserve
    spectral phase; reflection padding reduces (but cannot remove) wraparound.
    """

    def __init__(self,channels=256,bottleneck_channels=64,bands=8,gain_limit=.5,
                 init_gate=.01,padding=8):
        super().__init__()
        if channels<1 or bottleneck_channels<1 or bands<2:
            raise ValueError('Positive channels and at least two frequency bands required')
        if not 0<gain_limit<1 or not 0<init_gate<1 or padding<0:
            raise ValueError('Invalid frequency gain, residual gate or padding')
        self.bands=int(bands);self.gain_limit=float(gain_limit);self.padding=int(padding)
        self.down=nn.Conv2d(channels,bottleneck_channels,1,bias=False)
        self.up=nn.Conv2d(bottleneck_channels,channels,1,bias=False)
        self.band_logits=nn.Parameter(torch.zeros(bottleneck_channels,bands))
        self.gate_logit=nn.Parameter(torch.tensor(math.atanh(init_gate),dtype=torch.float32))

    def frequency_gain(self,height:int,width:int,device:torch.device)->Tensor:
        fy=torch.fft.fftfreq(height,device=device,dtype=torch.float32)
        fx=torch.fft.rfftfreq(width,device=device,dtype=torch.float32)
        radius=torch.sqrt(fy[:,None].square()+fx[None,:].square())/math.sqrt(.5)
        centers=torch.linspace(0.,1.,self.bands,device=device,dtype=torch.float32)
        basis=torch.softmax(-.5*((radius[None]-centers[:,None,None])*(self.bands-1)).square(),dim=0)
        response=torch.einsum('ck,khw->chw',self.band_logits.float(),basis)
        return 1.+self.gain_limit*response.tanh()

    def filter_features(self,features:Tensor)->Tensor:
        with torch.autocast(device_type=features.device.type,enabled=False):
            spatial=features.float();height,width=spatial.shape[-2:]
            padding=self.padding
            if padding:
                if min(height,width)<=padding:raise ValueError('Reflection padding exceeds feature size')
                spatial=F.pad(spatial,(padding,padding,padding,padding),mode='reflect')
            h,w=spatial.shape[-2:]
            spectrum=torch.fft.rfft2(spatial,norm='ortho')
            gain=self.frequency_gain(h,w,spatial.device)
            filtered=torch.fft.irfft2(spectrum*gain[None],s=(h,w),norm='ortho')
            if padding:filtered=filtered[:,:,padding:padding+height,padding:padding+width]
        return filtered

    def forward(self,features:Tensor)->Tensor:
        reduced=F.gelu(self.down(features))
        filtered=self.filter_features(reduced)
        correction=self.up(filtered.to(reduced.dtype))
        return (features.float()+self.gate_logit.tanh()*correction.float()).to(features.dtype)

    @torch.no_grad()
    def diagnostics(self):
        return {'gate':float(self.gate_logit.tanh()),
                'band_logits':self.band_logits.detach().float().cpu().tolist()}
