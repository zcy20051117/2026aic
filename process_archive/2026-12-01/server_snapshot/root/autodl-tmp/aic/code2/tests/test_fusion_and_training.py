import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from aic_dual_m2f.models.fusion import MultiScaleFusion
from aic_dual_m2f.models.block_fusion import AdjacentBlockFusion
from aic_dual_m2f.losses.criterion import SourceWeightedSetCriterion
from aic_dual_m2f.data.dataset import targets_from_semantic,LightAugmentation
from aic_dual_m2f.data.constants import map_official_to_internal
from aic_dual_m2f.engine.loop import accumulation_window_samples
from aic_dual_m2f.engine.optim import build_adamw,PolynomialWarmupScheduler
from aic_dual_m2f.engine.checkpoint import save_checkpoint,restore_checkpoint,warm_start_from_checkpoint

@pytest.fixture(autouse=True)
def single_thread():torch.set_num_threads(1)

def test_three_scale_fusion_gradients_and_alignment():
    fusion=MultiScaleFusion(dino_channels=32,yolo_channels=(16,16,16),channels=32)
    dino={str(i):torch.randn(1,32,s,s) for i,s in enumerate([16,8,4,2],1)}
    yolo={str(i):torch.randn(1,16,s,s) for i,s in zip([2,3,4],[8,4,2])}
    out=fusion(dino,yolo)
    assert [list(v.shape) for v in out.values()]==[[1,32,s,s] for s in [16,8,4,2]]
    sum(v.square().mean() for v in out.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fusion.parameters())
    assert fusion.yolo_projection['2'][0].weight.grad.abs().sum()>0
    yolo['2']=torch.randn(1,16,7,8)
    with pytest.raises(ValueError,match='Misaligned'):fusion(dino,yolo)

def test_adjacent_dino_depth_fusion_keeps_four_stages_and_receives_gradient():
    groups=[[4,5,6],[10,11,12],[16,17,18],[21,22,23]]
    module=AdjacentBlockFusion(groups,[5,11,17,23])
    assert module.indices==(4,5,6,10,11,12,16,17,18,21,22,23)
    features=tuple((torch.full((2,4,4),float(i)),torch.full((2,4),float(i))) for i in module.indices)
    out=module(features)
    assert len(out)==4 and all(p.shape==(2,4,4) and c.shape==(2,4) for p,c in out)
    torch.testing.assert_close(out[0][0],torch.full((2,4,4),5.))
    out[0][0].sum().backward()
    assert module.logits.grad is not None and module.logits.grad[0].abs().sum()>0
    with pytest.raises(ValueError,match='three ordered'):AdjacentBlockFusion([[5,4,6],*groups[1:]],[5,11,17,23])

class FirstMatch(nn.Module):
    def forward(self,outputs,targets,**kwargs):
        return [(torch.arange(len(t['labels'])),torch.arange(len(t['labels']))) for t in targets]

def criterion():
    return SourceWeightedSetCriterion(num_classes=8,matcher=FirstMatch(),class_weight=2.,mask_weight=5.,dice_weight=5.,
        no_object_weight=.1,num_points=12,oversample_ratio=3.,importance_sample_ratio=.75,
        semantic_class_weights=[.535,.662,.948,1.129,2.09,.528,1.062,3.],hard_source_weight=.5,expected_source_weight=.9)

def outputs():
    torch.manual_seed(9)
    return {'pred_logits':torch.randn(1,4,9,requires_grad=True),'pred_masks':torch.randn(1,4,8,8,requires_grad=True),
        'aux_outputs':[{'pred_logits':torch.randn(1,4,9,requires_grad=True),'pred_masks':torch.randn(1,4,8,8,requires_grad=True)}]}

def test_source_weight_halves_full_loss_and_gradient_for_batch_one():
    c=criterion();o=outputs();targets=targets_from_semantic(torch.zeros(1,8,8,dtype=torch.long))
    a=c(o,targets,['original'],generator=torch.Generator().manual_seed(1))
    ga=torch.autograd.grad(a['loss_total'],[o['pred_logits'],o['pred_masks'],o['aux_outputs'][0]['pred_logits']],retain_graph=True)
    b=c(o,targets,['trainadd'],generator=torch.Generator().manual_seed(1))
    gb=torch.autograd.grad(b['loss_total'],[o['pred_logits'],o['pred_masks'],o['aux_outputs'][0]['pred_logits']])
    torch.testing.assert_close(b['loss_total'],a['loss_total']*.5)
    for left,right in zip(ga,gb):torch.testing.assert_close(right,left*.5)

def test_validation_never_applies_source_weight():
    c=criterion();o=outputs();target=targets_from_semantic(torch.zeros(1,8,8,dtype=torch.long))
    a=c(o,target,['original'],training=False,generator=torch.Generator().manual_seed(1))
    b=c(o,target,['trainadd'],training=False,generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(a['loss_total'],b['loss_total'])

def test_all_ignore_is_finite_zero_with_auxiliary_branch():
    o=outputs();target=targets_from_semantic(torch.full((1,8,8),255))
    loss=criterion()(o,target,['trainadd'])['loss_total']
    assert loss.item()==0.;loss.backward()
    assert torch.count_nonzero(o['pred_logits'].grad)==0
    assert torch.count_nonzero(o['aux_outputs'][0]['pred_masks'].grad)==0

def test_label_mapping_and_no_object_are_distinct():
    mapped=map_official_to_internal(np.arange(9,dtype=np.uint8)[None])
    assert mapped.tolist()==[[255,0,1,2,3,4,5,6,7]]
    c=criterion();assert c.empty_weight.shape==(9,)
    assert c.empty_weight[0].item()==pytest.approx(.535)
    assert c.empty_weight[8].item()==pytest.approx(.1)
    targets=targets_from_semantic(torch.tensor(mapped.astype(np.int64))[None])
    assert targets[0]['labels'].tolist()==list(range(8))
    assert not targets[0]['valid_mask'][0,0]

def test_uneven_accumulation_weights_by_samples():
    assert [accumulation_window_samples(i,3,2,10) for i in range(4)]==[6,6,4,4]
    x=torch.arange(10.).reshape(-1,1);model=nn.Linear(1,1,bias=False)
    for start,stop in [(0,6),(6,10)]:
        model.zero_grad();model(x[start:stop]).square().mean().backward();expected=model.weight.grad.clone()
        model.zero_grad()
        for i in range(start,stop,3):
            batch=x[i:min(i+3,stop)]
            (model(batch).square().mean()*len(batch)/(stop-start)).backward()
        torch.testing.assert_close(model.weight.grad,expected)

def test_geometric_augmentation_is_shared_with_labels():
    labels=torch.arange(32*32).reshape(32,32)%9;image=labels.float()[None].repeat(3,1,1)/8
    aug=LightAugmentation({'horizontal_flip_probability':1.,'vertical_flip_probability':1.,'rotation_probability':0.,
        'color_jitter':dict(brightness=0.,contrast=0.,saturation=0.,hue=0.),'rare_crop_probability':0.,
        'scale_range':[1.,1.],'rare_crop_side':16,'rare_crop_classes_official':[5,8]},32)
    im,gt=aug(image,labels);torch.testing.assert_close(im[0],gt.float()/8)

class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.dino_adapter=nn.Module();self.dino_adapter.backbone=nn.Linear(2,2)
        self.yolo_backbone=nn.Linear(2,2);self.head=nn.Linear(2,1)
        self.dino_adapter.backbone.requires_grad_(False);self.yolo_backbone.requires_grad_(False)

def test_resume_restores_optimizer_scheduler_rng_and_excludes_backbones(tmp_path):
    torch.manual_seed(5);model=Tiny();opt=build_adamw(model,learning_rate=.01,weight_decay=.05)
    sch=PolynomialWarmupScheduler(opt,total_steps=10,warmup_steps=2,warmup_start_factor=.01,power=.9,min_learning_rate=1e-6)
    model.head(torch.ones(2,2)).sum().backward();opt.step();sch.step()
    path=tmp_path/'last.pth';signature={'test':'v1'}
    save_checkpoint(path,model,config={},signature=signature,epoch=1,global_step=1,best_miou=.3,best_epoch=1,bad_epochs=0,optimizer=opt,scheduler=sch)
    expected_random=torch.rand(3);expected=model.head.weight.clone();model.head.weight.data.zero_()
    payload=restore_checkpoint(path,model,signature=signature,optimizer=opt,scheduler=sch)
    torch.testing.assert_close(torch.rand(3),expected_random);torch.testing.assert_close(model.head.weight,expected)
    assert all(not k.startswith(('dino_adapter.backbone.','yolo_backbone.')) for k in payload['downstream'])
    with pytest.raises(ValueError,match='changed'):restore_checkpoint(path,model,signature={'test':'v2'})

def test_warm_start_copies_legacy_weights_and_rejects_changed_data(tmp_path):
    source=Tiny()
    class TinyWithMix(Tiny):
        def __init__(self):
            super().__init__()
            self.dino_adapter.block_fusion=nn.Module()
            self.dino_adapter.block_fusion.logits=nn.Parameter(torch.zeros((4,3)))
    target=TinyWithMix()
    fields={key:{} for key in ['data','loss','augmentation','validation','diagnostics']}
    old_model={'interaction_indexes':[4,11,17,23],'num_classes':8}
    new_model={'interaction_indexes':[5,11,17,23],
               'block_fusion_groups':[[4,5,6],[10,11,12],[16,17,18],[21,22,23]],'num_classes':8}
    old_config={**fields,'model':old_model,'training':{}}
    new_config={**fields,'model':new_model,'training':{}}
    path=tmp_path/'best.pth'
    save_checkpoint(path,source,config=old_config,signature={'file_sha256':{'data':'same'}},
                    epoch=24,global_step=19464,best_miou=.8006,best_epoch=24,bad_epochs=0)
    report=warm_start_from_checkpoint(path,target,target_signature={'config':new_config,'file_sha256':{'data':'same'}})
    assert report['source_epoch']==24 and report['new_tensors']==['dino_adapter.block_fusion.logits']
    torch.testing.assert_close(target.head.weight,source.head.weight)
    torch.testing.assert_close(target.dino_adapter.block_fusion.logits,torch.zeros(4,3))
    with pytest.raises(ValueError,match='Data lists'):
        warm_start_from_checkpoint(path,target,target_signature={'config':new_config,'file_sha256':{'data':'different'}})

def test_metrics_write_nan_as_null_and_atomically_reject_duplicate_epoch(tmp_path):
    import json,csv
    from aic_dual_m2f.train import write_json,append_metrics_atomic
    from aic_dual_m2f.metrics.confusion import ConfusionMatrix8
    cm=ConfusionMatrix8();cm.update(np.zeros((3,3),dtype=np.int64),np.zeros((3,3),dtype=np.int64))
    metrics=cm.compute(require_all_classes=False)
    write_json(tmp_path/'metrics.json',metrics)
    decoded=json.loads((tmp_path/'metrics.json').read_text())
    assert decoded['per_class_iou']==[1.,None,None,None,None,None,None,None]
    append_metrics_atomic(tmp_path/'epochs.csv',{'epoch':1,'miou':.2})
    append_metrics_atomic(tmp_path/'epochs.csv',{'epoch':2,'miou':.3})
    with pytest.raises(ValueError):append_metrics_atomic(tmp_path/'epochs.csv',{'epoch':2,'miou':.4})
    assert len(list(csv.DictReader((tmp_path/'epochs.csv').open())))==2
