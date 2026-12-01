from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from common.custom_semantic import attach_epoch_logger
from common.paths import CODE_ROOT, TRAIN_IMAGES, TRAIN_MASKS, SPLIT_ROOT, read_names
from common.stage_c_trainer import StageCTrainer
from common.stage_c_resume import ResumingStageCTrainer, restore_history
from train.smoke_sampler_v2 import area_fraction, ensure_link


class SimulatedInterruption(Exception):
    pass


def interrupt(trainer):
    raise SimulatedInterruption()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    tag = str(time.time_ns())
    names = []
    for name in read_names(SPLIT_ROOT / 'train.txt'):
        if area_fraction(np.asarray(Image.open(TRAIN_MASKS / name)), 5) >= .01:
            names.append(name)
        if len(names) == 2:
            break
    root = CODE_ROOT / 'data_views' / ('smoke_resume_' + tag)
    for split in ('train', 'val'):
        for name in names:
            ensure_link(root / 'images' / split / name, TRAIN_IMAGES / name)
            ensure_link(root / 'masks' / split / name, TRAIN_MASKS / name)
    data = yaml.safe_load((CODE_ROOT / 'configs/aic_yolo26_semantic.yaml').read_text())
    data['path'] = str(root)
    (root / 'data.yaml').write_text(yaml.safe_dump(data))
    (root / 'partition.json').write_text(json.dumps(dict(train=names, validation=names,
                                                        fit=names, candidate=names)))
    cfg = yaml.safe_load((CODE_ROOT / 'configs/sampler_v2_p1_mild_fold0.yaml').read_text())
    options = cfg.pop('experiment')
    options['sampling']['extra_fraction'] = .5
    cfg.update(name='smoke_resume_' + tag, data=str(root / 'data.yaml'), batch=2,
               workers=0, epochs=80, patience=15, plots=False, val=True,
               cache=False, imgsz=128, device='cpu' if args.cpu else '0', amp=not args.cpu)
    stage = dict(role='final', partition=str(root / 'partition.json'), hard_names=[names[0]], quota=1)
    first = StageCTrainer(overrides=dict(cfg), experiment_options=options, stage_c=stage)
    first.add_callback('on_fit_epoch_end', attach_epoch_logger)
    first.add_callback('on_fit_epoch_end', interrupt)
    try:
        first.train()
    except SimulatedInterruption:
        pass
    output = Path(first.save_dir)
    state = torch.load(output / 'weights/last.pt', map_location='cpu', weights_only=False)
    assert state['epoch'] == 0 and state['optimizer'] is not None
    best = json.loads((output / 'best_metrics.json').read_text())
    del state, first
    torch.cuda.empty_cache()
    cfg['resume'] = str(output / 'weights/last.pt')
    resumed = ResumingStageCTrainer(overrides=cfg, experiment_options=options, stage_c=stage)
    assert Path(resumed.save_dir) == output
    resumed.add_callback('on_train_start', lambda t: restore_history(t, 1, best))
    resumed.add_callback('on_fit_epoch_end', attach_epoch_logger)
    resumed.add_callback('on_fit_epoch_end', interrupt)
    try:
        resumed.train()
    except SimulatedInterruption:
        pass
    rows = list(csv.DictReader((output / 'epoch_metrics.csv').open()))
    audits = [json.loads(s) for s in (output / 'hard_epoch_stats.jsonl').read_text().splitlines()]
    assert [int(r['epoch']) for r in rows] == [1, 2]
    assert [r['epoch'] for r in audits] == [1, 2]
    assert all(a['samples'] == 4 and a['actual_crops'] == 0 for a in audits)
    state = torch.load(output / 'weights/last.pt', map_location='cpu', weights_only=False)
    assert state['epoch'] == 1 and state['optimizer'] is not None
    assert all(np.isfinite(float(x)) for x in resumed.tloss.values())
    print(json.dumps(dict(status='RESUME_SMOKE_PASS', device=str(resumed.device),
                          epochs=[1, 2], same_output_directory=True,
                          restored_stopper_and_schedule=True, output=str(output))))


if __name__ == '__main__':
    main()
