from __future__ import annotations

import json
import argparse
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image

from common.custom_semantic import AuditSemanticValidator
from common.paths import CODE_ROOT, TRAIN_IMAGES, TRAIN_MASKS, SPLIT_ROOT, read_names
from common.stage_c_trainer import StageCTrainer
from train.smoke_sampler_v2 import area_fraction, ensure_link


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable. Start the GPU instance before running Stage C.')
    if args.cpu:
        torch.set_num_threads(2)
    tag = str(time.time_ns())
    names = []
    for name in read_names(SPLIT_ROOT / 'train.txt'):
        if area_fraction(np.asarray(Image.open(TRAIN_MASKS / name)), 5) >= .01:
            names.append(name)
        if len(names) == 2:
            break
    root = CODE_ROOT / 'data_views' / ('smoke_stage_c_' + tag)
    for split in ('train', 'val'):
        for name in names:
            ensure_link(root / 'images' / split / name, TRAIN_IMAGES / name)
            ensure_link(root / 'masks' / split / name, TRAIN_MASKS / name)
    data = yaml.safe_load((CODE_ROOT / 'configs/aic_yolo26_semantic.yaml').read_text())
    data['path'] = str(root)
    (root / 'data.yaml').write_text(yaml.safe_dump(data))
    partition = dict(train=names, validation=names, fit=names, candidate=names)
    (root / 'partition.json').write_text(json.dumps(partition))
    base = yaml.safe_load((CODE_ROOT / 'configs/sampler_v2_p1_mild_fold0.yaml').read_text())
    options = base.pop('experiment')
    options['sampling']['extra_fraction'] = .5
    base.update(data=str(root / 'data.yaml'), batch=2, workers=0, epochs=1, patience=0,
                plots=False, val=False, cache='ram', lr0=.001)
    if args.cpu:
        base.update(device='cpu', imgsz=128, amp=False)
    stage = dict(role='auxiliary', partition=str(root / 'partition.json'))
    base['name'] = 'smoke_stage_c_aux_' + tag
    auxiliary = StageCTrainer(overrides=base, experiment_options=options, stage_c=stage)
    if args.cpu:
        torch.set_num_threads(2)
    with patch.object(AuditSemanticValidator, '__call__', side_effect=AssertionError('Auxiliary evaluated!')):
        auxiliary.train()
    state = torch.load(Path(auxiliary.save_dir) / 'weights/last.pt', map_location='cpu', weights_only=False)
    assert state['epoch'] == 0
    del state, auxiliary
    torch.cuda.empty_cache()
    base.update(name='smoke_stage_c_final_' + tag, epochs=2)
    stage.update(role='final', hard_names=[names[0]], quota=1)
    final = StageCTrainer(overrides=base, experiment_options=options, stage_c=stage)
    if args.cpu:
        torch.set_num_threads(2)
    final.train()
    audits = [json.loads(x) for x in (Path(final.save_dir) / 'hard_epoch_stats.jsonl').read_text().splitlines()]
    assert len(audits) == 2 and all(r['samples'] == 4 and r['actual_crops'] == 0 for r in audits)
    assert all(r['visit_kinds'] == dict(base=2, barren=1, hard=1) for r in audits)
    assert all(np.isfinite(float(v)) for v in final.tloss.values())
    assert float(final.tloss['aux_loss']) > 0 and float(final.tloss['lovasz_loss']) > 0
    print(json.dumps({'status': 'PASS', 'device': 'cpu' if args.cpu else 'cuda',
                      'auxiliary_validation_disabled': True, 'audits': audits}, indent=2))


if __name__ == '__main__':
    main()
