from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import yaml

from aic_dual_m2f.config import PROJECT_ROOT
from aic_dual_m2f.engine.checkpoint import sha256
from .train import HERE, write_json


def run(*arguments):
    subprocess.run([sys.executable,*map(str,arguments)],cwd=PROJECT_ROOT,check=True)


def main():
    run('-m','pytest','-q','loveda/tests/test_continuation.py')
    run('-m','loveda.continue_train','--prepare-only')
    directory=HERE/'checks'/('continue5_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
    directory.mkdir(parents=True)
    configuration=directory/'smoke.yaml'
    output=directory/'training'
    configuration.write_text(yaml.safe_dump({'extends':str(HERE/'continue5_w11.yaml'),
        'training':{'output_dir':str(output),'num_workers':0,'log_every_steps':1},
        'loveda':{'diagnostic_steps_per_epoch':1}}))
    source=HERE/'outputs/dino25_loveda10/last.pt'
    source_hash=sha256(source)
    run('-m','loveda.continue_train','--config',configuration,'--stop-after-epoch',11)
    first=torch.load(output/'last.pt',map_location='cpu',weights_only=False)
    assert first['epoch']==11 and first['global_step']==first['scheduler']['step_count']==12151
    assert all(g['lr']==1e-6 for g in first['optimizer']['param_groups'])
    key=next(k for k,v in first['downstream'].items() if k.startswith('decoder.') and k.endswith('weight') and v.ndim>1)
    weight=first['downstream'][key].clone()
    del first
    run('-m','loveda.continue_train','--config',configuration,'--resume',output/'last.pt','--stop-after-epoch',12)
    last=torch.load(output/'last.pt',map_location='cpu',weights_only=False)
    assert last['epoch']==12 and last['global_step']==last['scheduler']['step_count']==12152
    assert all(g['lr']==1e-6 for g in last['optimizer']['param_groups'])
    assert not torch.equal(last['downstream'][key],weight)
    assert last['config']['loveda']['source_weights']['loveda']==1.1
    assert [p.name for p in output.glob('*.pt')]==['last.pt']
    assert not list(output.glob('*.pth'))
    assert len((output/'epoch_metrics.csv').read_text().splitlines())==3
    peak=last['metrics_row']['peak_memory_gib']
    del last,weight
    assert sha256(source)==source_hash
    report={'status':'passed','source_checkpoint_unchanged':True,'source_sha256':source_hash,
        'diagnostic_epochs':[11,12],'optimizer_steps':[12151,12152],
        'learning_rate_preserved':1e-6,'optimizer_and_rng_resumed':True,
        'loveda_weight':1.1,'only_last_saved':True,'peak_memory_gib':peak,'output':str(directory)}
    write_json(HERE/'checks/latest_continue5_verification.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
