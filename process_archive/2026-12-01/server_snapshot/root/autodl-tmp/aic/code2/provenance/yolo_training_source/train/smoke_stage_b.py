from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common.custom_semantic import BaselineSemanticTrainer
from common.improvements import PairedRandomRotate90
from common.paths import CODE_ROOT, SPLIT_ROOT, TRAIN_IMAGES, TRAIN_MASKS, read_names
from train.smoke_sampler_v2 import area_fraction, ensure_link


def check_native_geometry(dataset):
    import random
    from ultralytics.data.augment import RandomPerspective, RandomFlip
    for seed in range(4):
        random.seed(seed)
        raw = dataset.get_image_and_label(0)
        raw['img'] = np.zeros((1024, 1024, 3), dtype=np.uint8)
        raw['img'][:, 512:] = 200
        raw['semantic_mask'] = np.zeros((1024, 1024), dtype=np.uint8)
        raw['semantic_mask'][:, 512:] = 4
        result = RandomPerspective(translate=.2, scale=0, size=(1024, 1024))(raw)
        result = RandomFlip(p=1, direction='horizontal')(result)
        result = RandomFlip(p=1, direction='vertical')(result)
        result = PairedRandomRotate90.rotate(result, 1)
        image, mask = result['img'][:, :, 0], result['semantic_mask']
        # Ignore interpolated edge pixels; the interior must remain exactly aligned.
        for intensity, label in ((0, 0), (200, 4), (114, 255)):
            interior = image == intensity
            if not interior.any() or not np.all(mask[interior] == label):
                raise RuntimeError('Native spatial transform alignment/Ignore test failed')


def main():
    names = []
    for name in read_names(SPLIT_ROOT / 'train.txt'):
        if area_fraction(np.asarray(Image.open(TRAIN_MASKS / name)), 5) >= 0.01:
            names.append(name)
        if len(names) == 2:
            break
    if len(names) != 2:
        raise RuntimeError('Need two eligible training images for smoke test')
    root = CODE_ROOT / 'data_views/smoke_stage_b'
    for split in ('train', 'val'):
        for name in names:
            ensure_link(root / 'images' / split / name, TRAIN_IMAGES / name)
            ensure_link(root / 'masks' / split / name, TRAIN_MASKS / name)
    data = yaml.safe_load((CODE_ROOT / 'configs/aic_yolo26_semantic.yaml').read_text())
    data['path'] = str(root)
    data_path = root / 'data.yaml'
    data_path.write_text(yaml.safe_dump(data))
    cfg = yaml.safe_load((CODE_ROOT / 'configs/stage_b_v2_target_crop_fold0.yaml').read_text())
    options = cfg.pop('experiment')
    options['sampling']['extra_fraction'] = 0.5
    cfg.update(data=str(data_path), name='smoke_stage_b', epochs=2, patience=0,
               batch=2, workers=2, cache='ram', val=False, save=False, plots=False,
               exist_ok=False, lr0=0.001)
    # Each invocation has its own audit files; never append to an old smoke run.
    import time
    cfg['name'] += '_' + str(time.time_ns())
    trainer = BaselineSemanticTrainer(overrides=cfg, experiment_options=options)
    trainer.train()
    check_native_geometry(trainer.train_loader.dataset)
    rows = [json.loads(line) for line in (Path(trainer.save_dir) / 'crop_epoch_stats.jsonl').read_text().splitlines()]
    passed = (len(rows) == 2 and all(r['samples'] == 3 and r['actual_crops'] == 1 for r in rows)
              and all(np.isfinite(float(v)) for v in trainer.tloss.values())
              and float(trainer.tloss['aux_loss']) > 0 and float(trainer.tloss['lovasz_loss']) > 0)
    result = {'status': 'PASS' if passed else 'FAIL', 'images': names, 'crop_epochs': rows,
              'losses': {k: float(v) for k, v in trainer.tloss.items()}, 'run_dir': str(trainer.save_dir)}
    (Path(trainer.save_dir) / 'smoke_status.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not passed:
        raise RuntimeError('Stage B GPU smoke failed')


if __name__ == '__main__':
    main()
