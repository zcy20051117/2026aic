from copy import deepcopy
import pytest
import torch
from torch import nn
from aic_dual_m2f.models.frequency import SpectralResidual
from aic_dual_m2f.fft_finetune import load_source,make_optimizer,selection
from aic_dual_m2f.engine.checkpoint import sha256
from aic_dual_m2f.engine.optim import PolynomialWarmupScheduler


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection=nn.Conv2d(4,4,1)
        self.spectral=SpectralResidual(channels=4,bottleneck_channels=2,padding=1)
        self.frozen=nn.Linear(2,2).requires_grad_(False)


def fixture(tmp_path):
    source=Toy();backbone=tmp_path/'backbone';backbone.write_bytes(b'fixture')
    old={'model':{'encoder':'dino','dino_weights':str(backbone)},'loss':{},'augmentation':{},
         'data':{'hard_source_weight':.5}}
    state={k:v for k,v in source.state_dict().items() if not k.startswith('spectral.')}
    path=tmp_path/'source.pth'
    torch.save({'format':'aic_dual_m2f_v1','epoch':25,'config':old,'downstream':state,
                'signature':{'file_sha256':{'dino_weights':sha256(backbone)}}},path)
    config=deepcopy(old);config['model']['fft']={'enabled':True}
    config['training']={'initial_checkpoint':str(path),'learning_rate':1e-5,'fft_learning_rate':1e-4,'weight_decay':.05}
    return source,config


def test_warmstart_copies_old_tensors_and_starts_as_identity(tmp_path):
    torch.manual_seed(5);source,config=fixture(tmp_path);target=Toy()
    report=load_source(config,target)
    for k,v in source.state_dict().items():
        if not k.startswith('spectral.'):assert torch.equal(target.state_dict()[k],v)
    x=torch.randn(2,4,8,8)
    assert torch.equal(target.spectral(x),x)
    assert report['source_epoch']==25
    opt=make_optimizer(target,config)
    assert {g['lr'] for g in opt.param_groups}=={1e-5,1e-4}
    grads={}
    for step in range(2):
        opt.zero_grad();target.spectral(x).square().mean().backward()
        grads={k:float(p.grad.abs().sum()) for k,p in target.spectral.named_parameters()}
        assert all(torch.isfinite(p.grad).all() for p in target.spectral.parameters())
        opt.step()
    assert all(v>0 for v in grads.values()),grads
    sched=PolynomialWarmupScheduler(opt,total_steps=20,warmup_steps=2,warmup_start_factor=.1,power=.9,min_learning_rate=1e-7)
    sched.step()
    for group in opt.param_groups:
        assert group['lr']==pytest.approx((1e-4 if group['group_name'].startswith('fft_') else 1e-5)*.55)


def test_warmstart_rejects_unrelated_architecture_change(tmp_path):
    _,config=fixture(tmp_path);config['model']['num_queries']=7
    with pytest.raises(ValueError,match='Only the FFT'):load_source(config,Toy())


def test_patience_counts_ties_and_resets_only_on_improvement():
    best=.83;epoch=0;bad=0
    for current in range(1,7):
        best,epoch,bad,changed=selection(.83,best,epoch,bad,current)
        assert not changed and bad==current and epoch==0
    best,epoch,bad,changed=selection(.831,best,epoch,bad,7)
    assert (best,epoch,bad,changed)==(.831,7,0,True)
    with pytest.raises(FloatingPointError):selection(float('nan'),best,epoch,bad,8)
