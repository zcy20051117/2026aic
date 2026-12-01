from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from common.paths import CODE_ROOT, SPLIT_ROOT
from common.twofold import EXPECTED_SPLIT_SHA
from scripts.run_twofold_search import verify_backup_target

NAME = 'stage_b_v2_target_crop_fold0'
BACKUP = Path('/root/autodl-fs/yolo26_stage_b_backup')


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def choose_crop(crop_miou: float, full_image_miou: float) -> str:
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (crop_miou, full_image_miou)):
        raise ValueError('Invalid mIoU')
    if abs(crop_miou - full_image_miou) <= 0.001 + 1e-12:
        return 'UNCERTAIN_KEEP_FULL_IMAGE'
    return 'KEEP_TARGET_CROP' if crop_miou > full_image_miou else 'KEEP_FULL_IMAGE'


def check_config(config: dict, reference: dict) -> None:
    expected = json.loads(json.dumps(reference))
    expected['name'] = NAME
    expected['patience'] = 10
    expected['experiment']['target_crop'] = {'enabled': True, 'class_name': 'Barren', 'size': 768,
                                             'min_fraction': 0.01, 'max_attempts': 5}
    if config != expected:
        raise ValueError('Stage B must differ from V2 only in name, target crops and requested patience=10')


def run(*args: str) -> None:
    subprocess.run(list(args), cwd=CODE_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    config_path = CODE_ROOT / 'configs' / (NAME + '.yaml')
    cfg = yaml.safe_load(config_path.read_text())
    reference_path = CODE_ROOT / 'configs/sampler_v2_p1_mild_fold0.yaml'
    check_config(cfg, yaml.safe_load(reference_path.read_text()))
    if sha(SPLIT_ROOT / 'fold_assignment.csv') != EXPECTED_SPLIT_SHA:
        raise RuntimeError('Frozen split SHA mismatch')
    train = Path(cfg['project']) / NAME
    val = CODE_ROOT / 'outputs/val' / NAME
    audit = CODE_ROOT / 'outputs/stage_b' / NAME
    for path in (train, val, audit, BACKUP / NAME):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite: {path}')
    reference_metrics = CODE_ROOT / 'outputs/val/sampler_v2_p1_mild_fold0/metrics.json'
    previous = json.loads(reference_metrics.read_text())
    if previous.get('validation_fold') != 0 or previous.get('evaluation_batch') != 1 or previous.get('images') != 1399:
        raise RuntimeError('Reference evaluation protocol mismatch')
    if not Path(cfg['model']).is_file():
        raise FileNotFoundError(cfg['model'])
    decision = json.loads((CODE_ROOT / 'outputs/stage_a/stage_a_v2_ce_fold0/report.json').read_text())
    if decision.get('loss_decision') != 'ce_lovasz_050':
        raise RuntimeError('Stage A did not select Lovasz 0.5; revisit the loss branch')
    verify_backup_target(BACKUP.parent)
    run(sys.executable, 'scripts/prepare_twofold_views.py', '--fold', '0', '--verify-only')
    if args.check_only:
        print('STAGE_B_PREFLIGHT_PASS')
        return
    audit.mkdir(parents=True)
    sources = [config_path, reference_path, CODE_ROOT / 'env.sh']
    for folder in ('common', 'train', 'scripts'):
        sources.extend(sorted((CODE_ROOT / folder).glob('*.py')))
    sources.append(CODE_ROOT / 'scripts/run_stage_b.sh')
    hashes = {}
    for path in sources:
        relative = path.relative_to(CODE_ROOT)
        target = audit / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = sha(path)
    manifest = {'config': cfg, 'source_sha256': hashes, 'split_sha256': EXPECTED_SPLIT_SHA,
                'initial_model_sha256': sha(Path(cfg['model'])), 'reference_metrics': previous}
    (audit / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    started = time.monotonic()
    run(sys.executable, 'train/smoke_stage_b.py')
    run(sys.executable, 'train/train_yolo26l_sem.py', '--config', str(config_path))
    run(sys.executable, 'train/evaluate_val.py', '--model', str(train / 'weights/best.pt'),
        '--output', str(val), '--batch', '1', '--worst-count', '30', '--fold', '0')
    # Preserve expensive results even if the subsequent metric audit fails.
    (audit / 'report.json').write_text(json.dumps({'status': 'PENDING_AUDIT',
        'elapsed_seconds': time.monotonic() - started, 'next_stage_started': False}), encoding='utf-8')
    for source, suffix in ((train, 'train'), (val, 'val'), (audit, 'audit')):
        target = BACKUP / NAME / suffix
        target.mkdir(parents=True, exist_ok=True)
        run('rsync', '-a', str(source) + '/', str(target) + '/')
    metrics = json.loads((val / 'metrics.json').read_text())
    best = json.loads((train / 'best_metrics.json').read_text())
    with (train / 'epoch_metrics.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    maximum = max(float(row['miou']) for row in rows)
    selected = [row for row in rows if int(row['epoch']) == best['best_epoch']]
    if len(selected) != 1 or abs(float(selected[0]['miou']) - maximum) > 1e-6:
        raise RuntimeError('Saved best epoch is not the maximum mIoU epoch')
    if abs(best['best_miou'] - maximum) > 1e-6:
        raise RuntimeError('Best metric metadata mismatch')
    if (metrics.get('validation_fold'), metrics.get('evaluation_batch'), metrics.get('images')) != (0, 1, 1399):
        raise RuntimeError('Independent evaluation protocol mismatch')
    if abs(metrics['miou'] - maximum) > 0.0001:
        raise RuntimeError('Independent mIoU differs by more than 0.0001; investigate before selection')
    if any(sha(CODE_ROOT / path) != digest for path, digest in hashes.items()):
        raise RuntimeError('Source changed during experiment')
    crop_rows = [json.loads(line) for line in (train / 'crop_epoch_stats.jsonl').read_text().splitlines()]
    if len(crop_rows) != len(rows) or any(r['samples'] != 6157 or r['base_full_images'] != 5597
                                        or r['extra_visits'] != 560 for r in crop_rows):
        raise RuntimeError('Crop epoch audit is missing or has incorrect sample counts')
    report = {'status': 'EVALUATED', 'miou': metrics['miou'], 'best_epoch': best['best_epoch'],
              'reference_miou': previous['miou'], 'delta': metrics['miou'] - previous['miou'],
              'crop_decision': choose_crop(metrics['miou'], previous['miou']),
              'patience': 10, 'reference_patience': 15, 'auxiliary_ce_weight': 0.4,
              'per_class_iou': metrics['per_class_iou'], 'elapsed_seconds': time.monotonic() - started,
              'next_stage_started': False}
    (audit / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    destination = BACKUP / NAME
    for source, suffix in ((train, 'train'), (val, 'val'), (audit, 'audit')):
        target = destination / suffix
        target.mkdir(parents=True, exist_ok=True)
        run('rsync', '-a', str(source) + '/', str(target) + '/')
        for item in source.rglob('*'):
            if item.is_file() and sha(item) != sha(target / item.relative_to(source)):
                raise RuntimeError(f'Backup checksum mismatch: {item}')
    print(json.dumps({**report, 'backup_verified': True, 'backup': str(destination)}, indent=2))


if __name__ == '__main__':
    main()
