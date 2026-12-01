from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def _merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result

def load_config(path, _visited=None):
    path = Path(path).resolve(strict=True)
    visited = set() if _visited is None else _visited
    if path in visited: raise ValueError('Cyclic config inheritance')
    visited.add(path)
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    parent = config.pop('extends', None)
    if parent: config = _merge(load_config(path.parent / parent, visited), config)
    encoder = config['model'].get('encoder', 'dual')
    if encoder not in ('dual', 'dino'):
        raise ValueError('Unknown encoder selection')
    if config['model'].get('fft',{}).get('enabled') and encoder!='dino':
        raise ValueError('FFT branch is implemented for the single DINO model')
    for key in (('dino_weights', 'yolo_weights') if encoder == 'dual' else ('dino_weights',)):
        p = Path(config['model'][key])
        config['model'][key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    p = Path(config['training']['output_dir'])
    config['training']['output_dir'] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    t = config['training']
    if t.get('initial_checkpoint'):
        p = Path(t['initial_checkpoint'])
        t['initial_checkpoint'] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    if t['physical_batch_size'] < 1 or t['target_effective_batch'] % t['physical_batch_size']:
        raise ValueError('Effective batch must be divisible by physical batch')
    if not 0 <= t['warmup_epochs'] < t['max_epochs']:
        raise ValueError('Warmup must finish before the final epoch')
    if config['model']['num_classes'] != 8: raise ValueError('This project uses eight classes')
    if config['data'].get('split_mode', 'holdout') not in ('holdout', 'full'):
        raise ValueError('Unknown data split mode')
    groups = config['model'].get('block_fusion_groups')
    if groups is not None:
        anchors = config['model']['interaction_indexes']
        if len(anchors)!=4 or any(len(group)!=3 or anchor not in group for anchor,group in zip(anchors,groups)):
            raise ValueError('Adjacent block groups must cover the four adapter anchors')
    return config
