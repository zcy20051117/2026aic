from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common.hard_mining import internal_split, names_sha
from common.paths import CODE_ROOT, TRAIN_IMAGES, TRAIN_MASKS
from common.twofold import load_fold_assignments, split_names, EXPECTED_SPLIT_SHA
from scripts.run_stage_b import sha
from scripts.run_twofold_search import verify_backup_target

ROOT = CODE_ROOT / 'outputs/stage_c'
BACKUP = Path('/root/autodl-fs/yolo26_stage_c_backup')
AUX = 'stage_c_auxiliary_fold0'
FINAL = 'stage_c_v2_hard_full_fold0'


def run(*args):
    subprocess.run(list(map(str, args)), cwd=CODE_ROOT, check=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def choose_hard_mining(delta):
    if not math.isfinite(delta):
        raise ValueError('Invalid Stage C mIoU delta')
    if abs(delta) <= .001 + 1e-12:
        return 'UNCERTAIN_KEEP_V2'
    return 'KEEP_HARD_MINING' if delta > 0 else 'KEEP_V2'


def verify_partition(partition):
    train, validation = split_names(load_fold_assignments(), 0)
    if partition['train'] != train or partition['validation'] != validation:
        raise RuntimeError('Partition differs from frozen Fold0')
    fit, held = partition['fit'], partition['candidate']
    if len(fit) != 4477 or len(held) != 1120 or set(fit) & set(held) or sorted(fit + held) != train:
        raise RuntimeError('Invalid internal holdout')
    for key in ('train', 'validation', 'fit', 'candidate'):
        if len(partition[key]) != len(set(partition[key])) or names_sha(partition[key]) != partition['sha256'][key]:
            raise RuntimeError('Internal list SHA mismatch')


def prepare():
    train, validation = split_names(load_fold_assignments(), 0)
    presence = {}
    for name in train:
        values = np.unique(np.asarray(Image.open(TRAIN_MASKS / name)))
        presence[name] = tuple(int(c in values) for c in (5, 7, 8))
    fit, candidate = internal_split(presence)
    partition = dict(train=train, validation=validation, fit=fit, candidate=candidate,
                     split_sha256=EXPECTED_SPLIT_SHA, seed=42)
    partition['sha256'] = {k: names_sha(partition[k]) for k in ('train', 'validation', 'fit', 'candidate')}
    partition['class_presence_counts'] = {k: {c: sum(presence[n][i] for n in partition[k])
        for i, c in enumerate(('Barren', 'Agricultural', 'Vehicle'))} for k in ('fit', 'candidate')}
    verify_partition(partition)
    if set(fit) & set(validation) or set(candidate) & set(validation):
        raise RuntimeError('Official Fold0 validation leaked into the internal Stage C split')
    write_json(ROOT / 'partition.json', partition)
    view = CODE_ROOT / 'data_views/stage_c_auxiliary'
    if view.exists():
        raise FileExistsError(view)
    # The framework requires a val path; it points only to auxiliary fit images.
    # StageCTrainer disables validation and final_eval for the auxiliary model.
    for split in ('train', 'val'):
        for category, source in (('images', TRAIN_IMAGES), ('masks', TRAIN_MASKS)):
            folder = view / category / split
            folder.mkdir(parents=True)
            for name in fit:
                (folder / name).symlink_to(source / name)
    data = yaml.safe_load((CODE_ROOT / 'configs/aic_yolo26_semantic.yaml').read_text())
    data['path'] = str(view)
    (view / 'data.yaml').write_text(yaml.safe_dump(data))
    base = yaml.safe_load((CODE_ROOT / 'configs/sampler_v2_p1_mild_fold0.yaml').read_text())
    aux = json.loads(json.dumps(base))
    aux.update(name=AUX, data=str(view / 'data.yaml'), epochs=40, patience=0, val=False, plots=False)
    aux['stage_c'] = {'role': 'auxiliary', 'partition': str(ROOT / 'partition.json')}
    final = json.loads(json.dumps(base))
    final['name'] = FINAL
    final['stage_c'] = {'role': 'final', 'partition': str(ROOT / 'partition.json')}
    for cfg, name in ((aux, AUX), (final, FINAL)):
        (CODE_ROOT / 'configs' / (name + '.yaml')).write_text(yaml.safe_dump(cfg, sort_keys=False))
    sources = []
    for folder in ('common', 'train', 'scripts'):
        sources.extend((CODE_ROOT / folder).glob('*.py'))
    sources.extend([CODE_ROOT / 'scripts/run_stage_c.sh', CODE_ROOT / 'configs/sampler_v2_p1_mild_fold0.yaml',
                    CODE_ROOT / 'configs' / (AUX + '.yaml'), CODE_ROOT / 'configs' / (FINAL + '.yaml')])
    hashes = {}
    for path in sources:
        relative = path.relative_to(CODE_ROOT)
        dst = ROOT / 'source_snapshot' / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
        hashes[str(relative)] = sha(path)
    write_json(ROOT / 'manifest.json', {'source_sha256': hashes, 'initial_model': base['model'],
                                      'initial_model_sha256': sha(Path(base['model'])),
                                      'partition_sha256': sha(ROOT / 'partition.json')})
    return partition


def verify_manifest():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for path, digest in manifest['source_sha256'].items():
        if sha(CODE_ROOT / path) != digest:
            raise RuntimeError(f'Source/config changed after preparation: {path}')
    if sha(Path(manifest['initial_model'])) != manifest['initial_model_sha256']:
        raise RuntimeError('Initial weights changed')
    if sha(ROOT / 'partition.json') != manifest['partition_sha256']:
        raise RuntimeError('Partition manifest changed')


def backup():
    verify_backup_target(BACKUP.parent)
    pairs = [(ROOT, BACKUP / 'audit')]
    for name in (AUX, FINAL):
        for category in ('train', 'val'):
            source = CODE_ROOT / 'outputs' / category / name
            if source.exists():
                pairs.append((source, BACKUP / category / name))
    for source, dest in pairs:
        dest.mkdir(parents=True, exist_ok=True)
        run('rsync', '-a', str(source) + '/', str(dest) + '/')
        for path in source.rglob('*'):
            if path.is_file() and sha(path) != sha(dest / path.relative_to(source)):
                raise RuntimeError(f'Backup mismatch: {path}')


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mine', action='store_true')
    mode.add_argument('--final', action='store_true')
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    train, val = split_names(load_fold_assignments(), 0)
    if (len(train), len(val)) != (5597, 1399):
        raise RuntimeError('Unexpected Fold0 sizes')
    run(sys.executable, 'scripts/prepare_twofold_views.py', '--fold', '0', '--verify-only')
    verify_backup_target(BACKUP.parent)
    if args.check_only:
        print('STAGE_C_PREFLIGHT_PASS')
        return
    started = time.monotonic()
    if args.prepare or (args.mine and not ROOT.exists()):
        for path in (ROOT, BACKUP, CODE_ROOT / 'outputs/train' / AUX,
                     CODE_ROOT / 'data_views/stage_c_auxiliary'):
            if path.exists():
                raise FileExistsError(f'Refusing to overwrite prior Stage C: {path}')
        prepare()
        if args.prepare:
            print('STAGE_C_PREPARED: auxiliary 4477, candidate 1120; run --mine next')
            return
    if args.mine:
        verify_manifest()
        if (CODE_ROOT / 'outputs/train' / AUX).exists() or (ROOT / 'mining_report.json').exists():
            raise FileExistsError('Auxiliary output already exists; do not restart or overwrite')
        run(sys.executable, 'train/smoke_stage_c.py')
        run(sys.executable, 'train/train_stage_c.py', '--config', CODE_ROOT / 'configs' / (AUX + '.yaml'))
        backup()  # Preserve the 40-epoch model before mining inference.
        run(sys.executable, 'train/mine_stage_c.py')
        verify_manifest()
        report = json.loads((ROOT / 'mining_report.json').read_text())
        report['elapsed_seconds'] = time.monotonic() - started
        write_json(ROOT / 'mining_report.json', report)
        write_json(ROOT / 'mining_integrity.json', {'report_sha256': sha(ROOT / 'mining_report.json')})
        backup()
        print(json.dumps({'mining': report, 'backup_verified': True, 'next': 'bash scripts/run_stage_c.sh --final'}, indent=2))
        return
    verify_manifest()
    partition = json.loads((ROOT / 'partition.json').read_text())
    verify_partition(partition)
    integrity = json.loads((ROOT / 'mining_integrity.json').read_text())
    if sha(ROOT / 'mining_report.json') != integrity['report_sha256']:
        raise RuntimeError('Mining report changed after ranking')
    name = FINAL
    out = CODE_ROOT / 'outputs/train' / name
    ev = CODE_ROOT / 'outputs/val' / name
    if out.exists() or ev.exists():
        raise FileExistsError('Final Stage C output already exists')
    run(sys.executable, 'train/smoke_stage_c.py')
    run(sys.executable, 'train/train_stage_c.py', '--config', CODE_ROOT / 'configs' / (name + '.yaml'))
    backup()
    run(sys.executable, 'train/evaluate_val.py', '--model', out / 'weights/best.pt', '--output', ev,
        '--batch', '1', '--fold', '0')
    backup()
    metrics = json.loads((ev / 'metrics.json').read_text())
    best = json.loads((out / 'best_metrics.json').read_text())
    rows = list(csv.DictReader((out / 'epoch_metrics.csv').open()))
    maximum = max(float(r['miou']) for r in rows)
    chosen = next(r for r in rows if int(r['epoch']) == best['best_epoch'])
    if abs(float(chosen['miou']) - maximum) > 1e-6 or abs(best['best_miou'] - maximum) > 1e-6:
        raise RuntimeError('Checkpoint selection does not match maximum mIoU')
    if not math.isfinite(metrics['miou']) or abs(metrics['miou'] - maximum) > .0001:
        raise RuntimeError('Independent score differs from trainer; investigate')
    if (metrics['evaluation_batch'], metrics['validation_fold'], metrics['images']) != (1, 0, 1399):
        raise RuntimeError('Wrong final evaluation protocol')
    audits = [json.loads(x) for x in (out / 'hard_epoch_stats.jsonl').read_text().splitlines()]
    expected_visits = {'base': 5597, 'barren': 280, 'hard': 224, 'fill': 56}
    if (len(audits) != len(rows)
            or any(r['samples'] != 6157 or r['actual_crops'] != 0
                   or r['visit_kinds'] != expected_visits for r in audits)):
        raise RuntimeError('Hard sampling epoch audit mismatch')
    verify_manifest()
    reference = json.loads((CODE_ROOT / 'outputs/val/sampler_v2_p1_mild_fold0/metrics.json').read_text())
    delta = metrics['miou'] - reference['miou']
    report = {'status': 'EVALUATED', 'miou': metrics['miou'], 'reference_miou': reference['miou'],
              'delta': delta, 'best_epoch': best['best_epoch'], 'epochs': len(rows),
              'per_class_iou': metrics['per_class_iou'], 'elapsed_seconds': time.monotonic() - started,
              'decision': choose_hard_mining(delta),
              'small_single_run_difference': abs(delta) <= .001, 'next_stage_started': False}
    write_json(ROOT / 'final_report.json', report)
    backup()
    print(json.dumps({**report, 'backup_verified': True}, indent=2))


if __name__ == '__main__':
    main()
