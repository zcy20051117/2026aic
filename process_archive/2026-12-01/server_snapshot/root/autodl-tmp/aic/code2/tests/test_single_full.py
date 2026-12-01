import csv
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from aic_dual_m2f.data.dataset import build_records
from aic_dual_m2f.models.model import SingleEncoderMask2Former
from aic_dual_m2f.prediction_output import MaskOutput


def test_full_data_includes_old_validation_and_keeps_augmented_variants(tmp_path):
    data={'original_count':2,'val_count':1,'hard_count':1}
    for key,names in [('train_list',['a.png','b.png']),('val_list',['c.png']),('hard_list',['a.png'])]:
        p=tmp_path/(key+'.txt');p.write_text('\n'.join(names));data[key]=str(p)
    for key in ('images_dir','masks_dir','hard_images_dir'):
        p=tmp_path/key;p.mkdir();data[key]=str(p)
        for name in ('a.png','b.png','c.png'):(p/name).touch()
    original,validation=build_records(data)
    assert len(original)==3 and len(validation)==1
    data['split_mode']='full'
    full,validation=build_records(data)
    assert len(full)==4 and validation==[]
    assert len(set(full))==4
    assert sum(r[2]=='original' for r in full)==3
    assert sum(r[2]=='trainadd' for r in full)==1
    assert full[2][0].endswith('c.png')


def test_single_model_has_no_yolo_and_freezes_only_backbone():
    class FakeAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=nn.Conv2d(3,32,1);self.backbone.embed_dim=32
            self.backbone.requires_grad_(False)
            self.scale=nn.Parameter(torch.ones(1))

        def forward(self,x):
            with torch.no_grad():features=self.backbone(x)
            return {str(i):features[:,:,::stride,::stride]*self.scale
                    for i,stride in enumerate((4,8,16,32),1)}

    class FakeDecoder(nn.Module):
        def __init__(self):
            super().__init__();self.scale=nn.Parameter(torch.ones(1))

        def forward(self,features):
            return sum(feature.square().mean() for feature in features.values())*self.scale

    model=SingleEncoderMask2Former(FakeAdapter(),FakeDecoder(),channels=32)
    model.train();model.assert_frozen()
    model(torch.randn(2,3,64,64)).backward()
    assert not hasattr(model,'yolo_backbone')
    assert model.dino_adapter.scale.grad is not None
    assert all(p.grad is not None for p in model.projection.parameters())
    assert model.decoder.scale.grad is not None
    model.assert_frozen()


def test_zip_contains_only_root_masks_and_is_not_finalized_when_incomplete(tmp_path):
    mask=np.ones((1024,1024),dtype=np.uint8)
    target=tmp_path/'prediction.zip'
    with MaskOutput(target,['a.png','b.png']) as output:
        output.write('a.png',mask)
        output.write('b.png',mask*8)
    with zipfile.ZipFile(target) as archive:
        assert archive.namelist()==['a.png','b.png']
        assert archive.testzip() is None
    with pytest.raises(FileExistsError):
        with MaskOutput(target,['a.png']):pass
    incomplete=tmp_path/'incomplete.zip'
    with pytest.raises(RuntimeError,match='Incomplete'):
        with MaskOutput(incomplete,['a.png','b.png']) as output:output.write('a.png',mask)
    assert not incomplete.exists()
    assert incomplete.with_name(incomplete.name+'.part').exists()
