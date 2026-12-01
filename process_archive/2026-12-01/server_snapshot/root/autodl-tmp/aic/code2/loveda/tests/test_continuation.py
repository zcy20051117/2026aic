from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from aic_dual_m2f.engine.checkpoint import capture_rng, downstream_state
from aic_dual_m2f.engine.optim import build_adamw, PolynomialWarmupScheduler
from loveda.continue_train import initialize_from_source, make_preserved_optimizer, reconcile_metrics, validate_source


def test_optimizer_momentum_and_completed_lr_match_uninterrupted(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    torch.manual_seed(9)
    model = torch.nn.Linear(3, 2)
    config = {'training':{'learning_rate':1e-5,'weight_decay':.05}}
    optimizer = build_adamw(model, learning_rate=1e-5, weight_decay=.05)
    scheduler = PolynomialWarmupScheduler(optimizer, total_steps=6, warmup_steps=1,
        warmup_start_factor=.1,power=.9,min_learning_rate=1e-6)
    x = torch.tensor([[.2,.4,.9],[.6,.1,.7]])
    def update(m,o,s):
        o.zero_grad(set_to_none=True)
        m(x).square().sum().backward()
        o.step(); s.step()
    for _ in range(6):update(model,optimizer,scheduler)
    source = deepcopy({'downstream':downstream_state(model),'optimizer':optimizer.state_dict(),
        'scheduler':scheduler.state_dict(),'rng':capture_rng()})
    restored = torch.nn.Linear(3,2)
    opt2,sch2 = make_preserved_optimizer(config,restored,source['scheduler'])
    initialize_from_source(restored,opt2,sch2,source)
    assert sch2.step_count==6 and sch2.get_last_lr()==[1e-6,1e-6]
    for _ in range(5):
        update(model,optimizer,scheduler)
        update(restored,opt2,sch2)
        assert sch2.get_last_lr()==[1e-6,1e-6]
    assert sch2.step_count==11 and sch2.total_steps==6
    for p,q in zip(model.parameters(),restored.parameters()):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
    for a,b in zip(optimizer.state.values(),opt2.state.values()):
        for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)


def test_only_authorized_config_changes_pass():
    original={'training':{'output_dir':'old','initial_checkpoint':'epoch25','max_epochs':10,
        'num_workers':4,'log_every_steps':20,'learning_rate':1e-5},
        'model':{'encoder':'dino'},'augmentation':{'enabled':True},
        'loveda':{'source_weights':{'train_no_car':.35,'train_car':.7,'trainadd':.5,'loveda':1.},
                  'diagnostic_steps_per_epoch':None}}
    config=deepcopy(original)
    config['training'].update(output_dir='new',initial_checkpoint='epoch10',max_epochs=15)
    config['loveda']['source_weights']['loveda']=1.1
    config['continuation']={'source_epoch':10,'additional_epochs':5,'source_sha256':'abc',
                            'scheduler_mode':'preserve_completed_schedule'}
    signature={'file_sha256':{'initial_checkpoint':'abc','dino_weights':'def'}}
    source={'format':'aic_dual_m2f_v1','epoch':10,'global_step':12150,'config':original,
            'scheduler':{'step_count':12150,'total_steps':12150,'min_learning_rate':1e-6},
            'optimizer':{'param_groups':[{'lr':1e-6}]},
            'signature':{'file_sha256':{'initial_checkpoint':'old','dino_weights':'def'}}}
    validate_source(config,source,signature)
    for field in ('model','augmentation'):
        bad=deepcopy(config);bad[field]['new_setting']=True
        with pytest.raises(ValueError):validate_source(bad,source,signature)
    bad=deepcopy(config);bad['loveda']['source_weights']['train_car']=.8
    with pytest.raises(ValueError):validate_source(bad,source,signature)


def test_continuation_metrics_recovery_uses_epoch_offset(tmp_path):
    payload={'epoch':11,'metrics_row':{'epoch':11,'global_step':13365,'trainloss':1.2}}
    reconcile_metrics(tmp_path,payload,10)
    reconcile_metrics(tmp_path,payload,10)
    lines=(tmp_path/'epoch_metrics.csv').read_text().splitlines()
    assert len(lines)==2 and lines[-1].startswith('11,')
