import torch
import pytest

from aic_dual_m2f.models.frequency import SpectralResidual
from aic_dual_m2f.data.dataset import build_records
from aic_dual_m2f.engine.checkpoint import run_signature


@pytest.mark.parametrize('shape',[(31,28),(32,33)])
def test_initial_filter_preserves_spatial_features_including_odd_sizes(shape):
    module=SpectralResidual(channels=8,bottleneck_channels=4,bands=8,padding=3)
    x=torch.randn(2,4,*shape)
    result=module.filter_features(x)
    assert result.shape==x.shape and result.dtype==torch.float32
    torch.testing.assert_close(result,x,rtol=1e-5,atol=1e-6)


def test_frequency_filter_has_nontrivial_gain_preserves_phase_and_receives_gradients():
    torch.manual_seed(7)
    module=SpectralResidual(channels=8,bottleneck_channels=4,bands=8,padding=0)
    x=torch.randn(2,4,32,32)
    with torch.no_grad():module.band_logits.copy_(torch.linspace(-2.,2.,8).repeat(4,1))
    gain=module.frequency_gain(32,32,x.device)
    assert gain.min()>.5 and gain.max()<1.5 and gain.std()>.01
    spectrum=torch.fft.rfft2(x,norm='ortho')
    result=module.filter_features(x)
    torch.testing.assert_close(torch.fft.rfft2(result,norm='ortho'),spectrum*gain[None],rtol=1e-4,atol=2e-6)
    assert not torch.allclose(result,x)
    module.band_logits.data.zero_()
    features=torch.randn(2,8,32,32,requires_grad=True)
    result=module(features)
    result.square().mean().backward()
    for name,param in module.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0,name
    assert features.grad is not None and torch.isfinite(features.grad).all()
    with torch.no_grad():module.gate_logit.zero_()
    torch.testing.assert_close(module(features.detach()),features.detach(),rtol=0,atol=0)


def test_trainadd_disabled_never_requires_its_paths_or_hashes(tmp_path):
    train=tmp_path/'train.txt';train.write_text('a.png\nb.png\n')
    val=tmp_path/'test.txt';val.write_text('c.png\n')
    for folder in ('images','masks'):
        (tmp_path/folder).mkdir()
        for name in ('a.png','b.png','c.png'):(tmp_path/folder/name).touch()
    weights=tmp_path/'dino.pth';weights.write_bytes(b'pretrained fixture')
    data={'train_list':str(train),'val_list':str(val),'hard_list':None,'hard_images_dir':None,
          'images_dir':str(tmp_path/'images'),'masks_dir':str(tmp_path/'masks'),
          'use_trainadd':False,'original_count':2,'hard_count':0,'val_count':1,'split_mode':'holdout'}
    training,validation=build_records(data)
    assert len(training)==2 and len(validation)==1
    assert all(row[2]=='original' for row in training+validation)
    assert not {row[0] for row in training}&{row[0] for row in validation}
    signature=run_signature({'data':data,'model':{'encoder':'dino','dino_weights':str(weights)},'training':{}})
    assert set(signature['file_sha256'])=={'train_list','val_list','dino_weights'}
    val.write_text('a.png\n')
    with pytest.raises(ValueError,match='overlap'):build_records(data)
