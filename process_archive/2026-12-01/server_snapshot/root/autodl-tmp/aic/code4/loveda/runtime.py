import bootstrap
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from train_sam31_aic import (AICSupervisedModel, build_sam3_image_model,
    configure_trainable, enforce_frozen_eval, load_model_checkpoint, load_prompts, move_batch)

FLAGS = ('use_fpn_context', 'use_deep_fpn_refiner', 'use_direct_semantic_head', 'use_highres_refiner')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_model(config, device='cuda'):
    initial = torch.load(config['model']['initial_checkpoint'], map_location='cpu', weights_only=False)
    original_args = initial['args']
    model = AICSupervisedModel(build_sam3_image_model(device='cpu', eval_mode=True,
        checkpoint_path=config['model']['base_checkpoint'], load_from_HF=False,
        enable_segmentation=True, enable_inst_interactivity=False, compile=False),
        **{key: bool(original_args.get(key, False)) for key in FLAGS})
    incompatible = model.load_state_dict(initial['model'], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f'Unexpected SAM checkpoint keys: {incompatible.unexpected_keys}')
    model._persistent_state_names.update(initial['model'])
    trainable = configure_trainable(model, config['model']['train_stage'])
    if set(trainable) != set(initial['trainable_names']):
        raise ValueError('Trainable parameter selection differs from the original SAM Stage D checkpoint')
    report = {'initial_epoch': initial['epoch'], 'initial_step': initial['step'],
        'loaded_tensors': len(initial['model']), 'trainable_tensors': len(trainable),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'frozen_parameters': sum(p.numel() for p in model.parameters() if not p.requires_grad),
        'stage': config['model']['train_stage'], 'same_trainable_names_as_original': True,
        'trainable_groups': dict(Counter('.'.join(n.split('.')[:3]) for n in trainable))}
    del initial
    model.to(device)
    return model, original_args, report


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def make_signature(config):
    return {'config_sha256': hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            'files': {key: sha256(config['model'][key]) for key in ('base_checkpoint','initial_checkpoint','prompts_json')},
            'manifest_sha256': sha256(config['data']['prepared_manifest'])}
