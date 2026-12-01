from __future__ import annotations
from pathlib import Path
import hashlib,json,os,random
import numpy as np
import torch

FROZEN_PREFIXES=('dino_adapter.backbone.','yolo_backbone.')

def frozen_weight_keys(config):
    return ('dino_weights',) if config['model'].get('encoder')=='dino' else ('dino_weights','yolo_weights')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def run_signature(config):
    semantic=json.loads(json.dumps(config))
    for key in ['output_dir','num_workers','log_every_steps']:semantic['training'].pop(key,None)
    list_keys=['train_list','val_list']
    if config['data'].get('use_trainadd',True):list_keys.append('hard_list')
    files={key:sha256(config['data'][key]) for key in list_keys}
    files.update({key:sha256(config['model'][key]) for key in frozen_weight_keys(config)})
    return {'config':semantic,'file_sha256':files}

def downstream_state(model):
    return {k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith(FROZEN_PREFIXES)}

def load_downstream(model,state):
    expected={k for k in model.state_dict() if not k.startswith(FROZEN_PREFIXES)}
    if expected!=set(state):raise ValueError(f'Checkpoint structure mismatch: missing={sorted(expected-set(state))[:8]}, extra={sorted(set(state)-expected)[:8]}')
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys or any(not k.startswith(FROZEN_PREFIXES) for k in result.missing_keys):
        raise RuntimeError('Downstream checkpoint load failed')

def warm_start_from_checkpoint(path,model,*,target_signature):
    """Reuse every existing downstream tensor while introducing only depth-mixer weights.

    A changed architecture cannot safely inherit optimizer, scheduler, or RNG state.
    This intentionally creates a new run from a validated source checkpoint.
    """
    path=Path(path).resolve(strict=True)
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported warm-start checkpoint')
    if payload['signature']['file_sha256']!=target_signature['file_sha256']:
        raise ValueError('Data lists or frozen backbone weights differ from source run')
    source_config=payload['config'];target_config=target_signature['config']
    for key in ['data','loss','augmentation','validation','diagnostics']:
        if source_config[key]!=target_config[key]:raise ValueError(f'Warm-start {key} configuration changed')
    original_model=dict(source_config['model']);target_model=dict(target_config['model'])
    for model_config in (original_model,target_model):
        model_config.pop('interaction_indexes',None)
        model_config.pop('block_fusion_groups',None)
    if original_model!=target_model:
        raise ValueError('Warm-start permits only DINO block depth selection/fusion changes')
    source=payload['downstream'];target=downstream_state(model)
    new_keys=set(target)-set(source)
    if new_keys!={'dino_adapter.block_fusion.logits'} or set(source)-set(target):
        raise ValueError(f'Unexpected architecture difference: new={sorted(new_keys)}')
    if any(value.shape!=target[key].shape or value.dtype!=target[key].dtype for key,value in source.items()):
        raise ValueError('Existing downstream tensor shape or dtype changed')
    result=model.load_state_dict(source,strict=False)
    expected_missing={*new_keys,*[key for key in model.state_dict() if key.startswith(FROZEN_PREFIXES)]}
    actual_missing=set(result.missing_keys)
    # PyTorch does not report some missing BatchNorm tracking buffers when loading
    # an older compatible state, even though they appear in model.state_dict().
    if result.unexpected_keys or actual_missing-expected_missing or not new_keys<=actual_missing:
        raise RuntimeError(f'Warm-start load mismatch: extra_missing={sorted(actual_missing-expected_missing)[:12]}, '
                           f'unreported_missing={sorted(expected_missing-actual_missing)[:12]}, '
                           f'unexpected={result.unexpected_keys[:12]}')
    return {'source_checkpoint':str(path),'source_checkpoint_sha256':sha256(path),
            'source_epoch':int(payload['epoch']),'source_best_miou':float(payload['best_miou']),
            'copied_tensors':len(source),'new_tensors':sorted(new_keys),
            'optimizer_state':'reinitialized','scheduler_state':'reinitialized'}

def capture_rng():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state_all(state['cuda'])

def atomic_save(payload,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    torch.save(payload,temporary)
    with temporary.open('rb') as handle:os.fsync(handle.fileno())
    os.replace(temporary,path)

def save_checkpoint(path,model,*,config,signature,epoch,global_step,best_miou,best_epoch,bad_epochs,
                    optimizer=None,scheduler=None,metrics_row=None):
    payload={'format':'aic_dual_m2f_v1','downstream':downstream_state(model),'config':config,'signature':signature,
             'epoch':epoch,'global_step':global_step,'best_miou':best_miou,'best_epoch':best_epoch,'bad_epochs':bad_epochs,
             'metrics_row':metrics_row}
    if optimizer is not None:
        payload.update(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=capture_rng())
    atomic_save(payload,path)

def restore_checkpoint(path,model,*,signature,optimizer=None,scheduler=None):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported checkpoint format')
    if payload['signature']!=signature:raise ValueError('Config, split lists or pretrained weights changed; start a new experiment')
    load_downstream(model,payload['downstream'])
    if optimizer is not None:
        if 'optimizer' not in payload:raise ValueError('Use last.pth to resume training; best.pth is evaluation-only')
        optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
        if payload['global_step']!=scheduler.step_count:raise ValueError('Scheduler step mismatch')
        restore_rng(payload['rng'])
    return payload
