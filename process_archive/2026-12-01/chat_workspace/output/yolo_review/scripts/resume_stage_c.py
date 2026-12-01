from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from common.custom_semantic import attach_epoch_logger
from common.stage_c_resume import ResumingStageCTrainer, check_history, restore_history
from scripts.run_stage_c import (
    ROOT, BACKUP, FINAL, CODE_ROOT, backup, choose_hard_mining, run, sha,
    verify_manifest, verify_partition, write_json,
)
from scripts.run_twofold_search import verify_backup_target
from train.train_yolo26l_sem import check_fitness


def snapshot(output, destination):
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(output, destination)
    for p in output.rglob('*'):
        copied = destination / p.relative_to(output)
        if p.is_file() and (not copied.is_file() or sha(p) != sha(copied)):
            raise RuntimeError(f'Snapshot checksum mismatch: {p.name}')


def training_seconds(output):
    with (output / 'results.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not rows[-1].get('time'):
        raise RuntimeError('Missing completed training time in results.csv')
    seconds = float(rows[-1]['time'])
    if not math.isfinite(seconds) or seconds < 0:
        raise RuntimeError('Invalid completed training time')
    return seconds


def preflight():
    verify_manifest()
    verify_partition(json.loads((ROOT / 'partition.json').read_text()))
    integrity = json.loads((ROOT / 'mining_integrity.json').read_text())
    if sha(ROOT / 'mining_report.json') != integrity['report_sha256']:
        raise RuntimeError('Mining pool changed')
    verify_backup_target(BACKUP.parent)
    check_fitness()
    output = CODE_ROOT / 'outputs/train' / FINAL
    training_seconds(output)
    reference = json.loads((CODE_ROOT / 'outputs/val/sampler_v2_p1_mild_fold0/metrics.json').read_text())
    if not math.isfinite(reference['miou']):
        raise RuntimeError('Invalid V2 reference score')
    checkpoint = output / 'weights/last.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    completed = int(state['epoch']) + 1
    if not 0 < completed < 80 or state.get('optimizer') is None or state.get('ema') is None:
        raise RuntimeError('Checkpoint is not resumable')
    rows, best = check_history(output, completed)
    if abs(float(state['best_fitness']) - best['best_miou']) > 1e-6:
        raise RuntimeError('Checkpoint best fitness does not match history')
    cfg = yaml.safe_load((CODE_ROOT / 'configs' / (FINAL + '.yaml')).read_text())
    for key, value in cfg.items():
        saved = state['train_args'].get(key)
        if key == 'device':
            saved, value = str(saved), str(value)
        if key not in ('experiment', 'stage_c') and saved != value:
            raise RuntimeError(f'Checkpoint/config mismatch: {key}')
    if cfg['epochs'] != 80 or cfg['patience'] != 15:
        raise RuntimeError('Unexpected original training horizon')
    del state
    return output, checkpoint, completed, rows, best, cfg


def finish(output, tag, started, previous_seconds, completed):
    backup()
    evaluation = CODE_ROOT / 'outputs/val' / FINAL
    if evaluation.exists():
        raise FileExistsError(f'Evaluation already exists; inspect it before retrying: {evaluation}')
    run(str(CODE_ROOT / '.venv/bin/python'), 'train/evaluate_val.py', '--model',
        output / 'weights/best.pt', '--output', evaluation, '--batch', '1', '--fold', '0')
    metrics = json.loads((evaluation / 'metrics.json').read_text())
    with (output / 'epoch_metrics.csv').open() as handle:
        count = len(list(csv.DictReader(handle)))
    rows, best = check_history(output, count)
    if count != 80:
        raise RuntimeError(f'Expected 80 completed epochs, got {count}')
    if (not math.isfinite(metrics['miou'])
            or abs(metrics['miou'] - best['best_miou']) > .0001
            or (metrics['evaluation_batch'], metrics['validation_fold'], metrics['images']) != (1, 0, 1399)):
        raise RuntimeError('Independent validation protocol or mIoU mismatch')
    verify_manifest()
    reference = json.loads((CODE_ROOT / 'outputs/val/sampler_v2_p1_mild_fold0/metrics.json').read_text())
    delta = metrics['miou'] - reference['miou']
    report = dict(status='EVALUATED', miou=metrics['miou'], reference_miou=reference['miou'],
                  delta=delta, best_epoch=best['best_epoch'], epochs=count,
                  per_class_iou=metrics['per_class_iou'], elapsed_seconds=time.monotonic() - started,
                  elapsed_seconds_scope='this_resume_invocation_including_evaluation',
                  previous_completed_training_seconds=previous_seconds,
                  decision=choose_hard_mining(delta), small_single_run_difference=abs(delta) <= .001,
                  resumed_from_epoch=completed, resume_record=tag, next_stage_started=False,
                  exact_uninterrupted_replay=False)
    write_json(ROOT / 'final_report.json', report)
    backup()
    print(json.dumps({**report, 'backup_verified': True}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--resume-final', action='store_true')
    args = parser.parse_args()
    # Kernel releases this lock even after an abrupt process/container exit.
    import fcntl
    with (ROOT / 'resume.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another Stage C resume process is already running')
        output, checkpoint, completed, rows, best, cfg = preflight()
        if (ROOT / 'final_report.json').exists():
            raise RuntimeError('Final report already exists')
        print(json.dumps(dict(status='RESUME_PREFLIGHT_PASS', completed_epochs=completed,
                              next_epoch=completed + 1, total_epochs=80,
                              best_miou=best['best_miou'], best_epoch=best['best_epoch']), indent=2))
        if args.check_only:
            return
        if (CODE_ROOT / 'outputs/val' / FINAL).exists():
            raise FileExistsError('Validation output already exists')
        started = time.monotonic()
        tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        snapshot(output, BACKUP / 'snapshots' / f'epoch{completed}_{tag}')
        record = ROOT / 'resume_runs' / tag
        record.mkdir(parents=True)
        for relative in ('scripts/resume_stage_c.py', 'scripts/run_stage_c_resume.sh', 'common/stage_c_resume.py'):
            target = record / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(CODE_ROOT / relative, target)
        write_json(record / 'resume.json', dict(checkpoint_sha256=sha(checkpoint),
                   completed_epochs=completed, best=best, rng_state_saved=False,
                   source_sha256={p: sha(CODE_ROOT / p) for p in (
                       'scripts/resume_stage_c.py', 'scripts/run_stage_c_resume.sh', 'common/stage_c_resume.py')}))
        backup()
        previous_seconds = training_seconds(output)
        options = cfg.pop('experiment')
        stage = cfg.pop('stage_c')
        stage['hard_names'] = json.loads((ROOT / 'mining_report.json').read_text())['hard_names']
        cfg['resume'] = str(checkpoint)
        trainer = ResumingStageCTrainer(overrides=cfg, experiment_options=options, stage_c=stage)
        if Path(trainer.save_dir).resolve() != output.resolve():
            raise RuntimeError('Resume output directory mismatch')
        trainer.add_callback('on_train_start', lambda t: restore_history(t, completed, best))
        trainer.add_callback('on_fit_epoch_end', attach_epoch_logger)
        try:
            trainer.train()
            finish(output, tag, started, previous_seconds, completed)
        except BaseException:
            backup()
            raise


if __name__ == '__main__':
    main()
