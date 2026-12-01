from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from common.hard_mining import difficulty, select_hard_pool
from common.labels import OFFICIAL_NAMES
from common.metrics import confusion_from_yolo
from common.paths import CODE_ROOT, TRAIN_IMAGES, TRAIN_MASKS
from scripts.run_stage_c import ROOT, AUX, verify_manifest, verify_partition, write_json
from scripts.run_stage_b import sha
from train.evaluate_val import _prediction_batches


def main():
    verify_manifest()
    partition = json.loads((ROOT / 'partition.json').read_text())
    verify_partition(partition)
    checkpoint = CODE_ROOT / 'outputs/train' / AUX / 'weights/last.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['epoch'] != 39:
        raise RuntimeError('Auxiliary model must finish exactly 40 epochs')
    del state
    model = YOLO(str(checkpoint), task='semantic')
    error_dir = ROOT / 'candidate_errors'
    error_dir.mkdir(exist_ok=False)
    rows = []
    for name, pred in _prediction_batches(model, partition['candidate'], TRAIN_IMAGES, 1, '0'):
        gt = np.asarray(Image.open(TRAIN_MASKS / name))
        if gt.shape != pred.shape:
            raise RuntimeError('Full-resolution mining shape mismatch')
        cm = confusion_from_yolo(gt, pred)
        score, iou = difficulty(cm)
        error = (gt != 0) & (gt != pred + 1)
        Image.fromarray(error.astype(np.uint8) * 255).save(error_dir / name)
        rows.append({'filename': name, 'difficulty': score,
                     'per_class_iou': {OFFICIAL_NAMES[i + 1]: iou[i] for i in range(8)},
                     'gt_pixels': cm.sum(1).tolist(), 'misclassified_pixels': (cm.sum(1) - np.diag(cm)).tolist(),
                     'error_map': str(Path('candidate_errors') / name)})
    if sorted(r['filename'] for r in rows) != partition['candidate']:
        raise RuntimeError('Candidate prediction coverage mismatch')
    hard = select_hard_pool(rows)
    write_json(ROOT / 'candidate_metrics.json', sorted(rows, key=lambda r: (-r['difficulty'], r['filename'])))
    write_json(ROOT / 'mining_report.json', {'status': 'MINED', 'candidate_count': len(rows),
        'hard_names': [r['filename'] for r in hard], 'hard_count': len(hard),
        'pool_class_presence': {OFFICIAL_NAMES[i + 1]: sum(r['gt_pixels'][i] > 0 for r in hard) for i in range(8)},
        'pool_class_pixels': {OFFICIAL_NAMES[i + 1]: sum(r['gt_pixels'][i] for r in hard) for i in range(8)},
        'auxiliary_epoch': 40, 'checkpoint_sha256': sha(checkpoint), 'validation_used': False,
        'scope': 'single internal holdout; not full training-set OOF'})


if __name__ == '__main__':
    main()
