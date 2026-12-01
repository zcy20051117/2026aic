"""Warm-start epoch 25; train all four sources without a new validation split."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import signal
import time

import torch
from torch.utils.data import DataLoader
import yaml

from aic_dual_m2f.config import load_config
from aic_dual_m2f.data.dataset import targets_from_semantic
from aic_dual_m2f.engine.checkpoint import (
    load_downstream, restore_checkpoint, run_signature, save_checkpoint, sha256,
)
from aic_dual_m2f.engine.optim import build_adamw, PolynomialWarmupScheduler
from aic_dual_m2f.runtime import build_model, seed_all, seed_worker
from aic_dual_m2f.train import append_metrics_atomic, parameter_report, write_json
from .data import MixedDataset, make_sampler, prepare_manifest
from .losses import make_criterion
from .sampler import SOURCES

HERE = Path(__file__).resolve().parent


def log(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=False), flush=True)


def validate_config(config):
    t = config['training']
    if (t['physical_batch_size'], t['target_effective_batch']) != (2, 8):
        raise ValueError('This experiment uses physical batch 2, accumulation 4, effective batch 8')
    if config['validation'].get('enabled') is not False or t.get('patience') is not None:
        raise ValueError('This full-data experiment has no validation or early stopping')
    if config['model'].get('encoder') != 'dino' or config['model'].get('fft', {}).get('enabled', False):
        raise ValueError('Expected the unchanged single-DINO model without FFT')
    weights = config['loveda']['source_weights']
    if set(weights) != set(SOURCES) or any(not math.isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError('All four sources need positive, finite loss weights')
    if t['max_epochs'] <= 0 or not t.get('initial_checkpoint'):
        raise ValueError('An initial checkpoint and positive epoch count are required')


def make_signature(config):
    signature = run_signature(config)
    signature['file_sha256']['loveda_manifest'] = sha256(config['loveda']['prepared_manifest'])
    signature['file_sha256']['initial_checkpoint'] = sha256(config['training']['initial_checkpoint'])
    return signature


def load_epoch25(config, model, signature):
    path = Path(config['training']['initial_checkpoint'])
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format') != 'aic_dual_m2f_v1' or payload['epoch'] != 25:
        raise ValueError('The starting file must be the original epoch-25 checkpoint')
    if payload['config']['model'] != config['model']:
        raise ValueError('The model architecture differs from the epoch-25 checkpoint')
    if payload['signature']['file_sha256']['dino_weights'] != signature['file_sha256']['dino_weights']:
        raise ValueError('Frozen DINO pretrained weights differ from the original run')
    load_downstream(model, payload['downstream'])
    report = {'path': str(path), 'epoch': 25, 'tensors_loaded': len(payload['downstream']),
              'sha256': signature['file_sha256']['initial_checkpoint'],
              'optimizer': 'fresh AdamW', 'scheduler': 'fresh warmup and polynomial decay'}
    del payload
    return report


def make_optimizer_scheduler(config, model, steps):
    t = config['training']
    optimizer = build_adamw(model, learning_rate=t['learning_rate'], weight_decay=t['weight_decay'])
    scheduler = PolynomialWarmupScheduler(optimizer, total_steps=steps * t['max_epochs'],
        warmup_steps=int(t['warmup_steps']), warmup_start_factor=t['warmup_start_factor'],
        power=t['poly_power'], min_learning_rate=t['min_learning_rate'])
    return optimizer, scheduler


def train_epoch(config, model, dataset, sampler, criterion, optimizer, scheduler, device, *, epoch, global_step):
    t = config['training']
    model.train()
    model.assert_frozen()
    accumulation = t['target_effective_batch'] // t['physical_batch_size']
    loader = DataLoader(dataset, batch_size=t['physical_batch_size'], sampler=sampler, shuffle=False,
        drop_last=False, num_workers=t['num_workers'], pin_memory=device.type == 'cuda',
        persistent_workers=False, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(int(config['seed']) + epoch))
    bf16 = bool(t['bf16'] and device.type == 'cuda')
    criterion.expected_source_weight = sampler.normalizer(config['loveda']['source_weights'])
    optimizer.zero_grad(set_to_none=True)
    totals, source_counts, source_raw, car_counts = Counter(), Counter(), Counter(), Counter()
    samples = 0
    started = time.perf_counter()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for microbatch, batch in enumerate(loader):
        images = batch['image'].to(device, non_blocking=True)
        labels = batch['semantic'].to(device, non_blocking=True)
        sources = list(batch['source'])
        targets = targets_from_semantic(labels)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            outputs = model(images)
        with torch.autocast(device_type=device.type, enabled=False):
            losses = criterion(outputs, targets, sources)
        loss = losses['loss_total']
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite loss: epoch={epoch}, microbatch={microbatch}')
        # Every window has exactly four physical batches. Normalize only once
        # across its eight images, using the fixed epoch source normalizer.
        (loss / accumulation).backward()
        for name in ('loss_total', 'loss_ce', 'loss_mask', 'loss_dice', 'loss_aux'):
            totals[name] += float(losses[name].detach()) * len(sources)
        for source, raw, has_car in zip(sources, losses['per_image_total'].cpu().tolist(),
                                       batch['vehicle_after_augmentation'].tolist()):
            source_counts[source] += 1
            source_raw[source] += raw
            car_counts[source] += int(has_car)
        samples += len(sources)
        if (microbatch + 1) % accumulation == 0:
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], t['gradient_clip_norm'], error_if_nonfinite=True))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if global_step % t['log_every_steps'] == 0:
                log('train_step', epoch=epoch, step=global_step, samples=samples,
                    loss=totals['loss_total'] / samples, lr=scheduler.get_last_lr()[0],
                    gradient_norm=gradient_norm, seconds=round(time.perf_counter() - started, 2))
        del images, labels, targets, outputs, losses, loss
    if samples != len(sampler) or len(loader) % accumulation:
        raise RuntimeError('Data loader did not finish the planned complete accumulation windows')
    model.assert_frozen()
    return {**{name: total / samples for name, total in totals.items()},
            'samples': samples, 'global_step': global_step, 'source_counts': dict(source_counts),
            'source_raw_loss': {s: source_raw[s] / source_counts[s] for s in SOURCES},
            'vehicle_present_after_augmentation': dict(car_counts),
            'expected_source_weight': criterion.expected_source_weight,
            'seconds': time.perf_counter() - started,
            'peak_memory_gib': torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else 0.}


def reconcile_metrics(output, checkpoint):
    path = output / 'epoch_metrics.csv'
    with path.open(encoding='utf-8') if path.exists() else open('/dev/null') as stream:
        rows = list(csv.DictReader(stream))
    epoch = checkpoint['epoch']
    if len(rows) == epoch - 1 and checkpoint.get('metrics_row'):
        append_metrics_atomic(path, checkpoint['metrics_row'])
        rows.append(checkpoint['metrics_row'])
    if len(rows) != epoch or int(rows[-1]['epoch']) != epoch:
        raise ValueError('Metrics and last checkpoint refer to different epochs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(HERE / 'config.yaml'))
    parser.add_argument('--prepare-only', action='store_true', help='Prepare data and sampler report without loading a model')
    parser.add_argument('--rebuild-manifest', action='store_true', help='Refresh data metadata before a new experiment')
    parser.add_argument('--resume', type=Path, help='Resume this experiment from its last.pth')
    parser.add_argument('--stop-after-epoch', type=int, help='Pause after this additional epoch without changing the schedule')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    t = config['training']
    output = Path(t['output_dir'])
    if args.resume and args.rebuild_manifest:
        raise ValueError('Do not rebuild data during checkpoint recovery')
    manifest = prepare_manifest(config, rebuild=args.rebuild_manifest)
    plan = make_sampler(config, manifest, 1)
    report = {**plan.report(), 'weights': config['loveda']['source_weights'],
              'source_normalizer': plan.normalizer(config['loveda']['source_weights']),
              'physical_batch_size': 2, 'accumulation_steps': 4,
              'max_epochs': t['max_epochs'], 'total_optimizer_steps': plan.steps * t['max_epochs'],
              'validation_enabled': False, 'output': str(output)}
    if args.prepare_only:
        write_json(HERE / 'checks' / 'data_plan.json', report)
        log('data_prepared', **report)
        return
    stop = t['max_epochs'] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1 <= stop <= t['max_epochs']:
        raise ValueError('Stop epoch must fall within the configured schedule')
    if args.resume and args.resume.resolve() != (output / 'last.pth').resolve():
        raise ValueError('Resume this experiment using its own last.pth')
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.training.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and ((output / 'last.pth').exists() or (output / 'epoch_metrics.csv').exists()):
            raise FileExistsError('Training already exists here; use --resume rather than overwriting it')
        torch.set_num_threads(4)
        seed_all(config['seed'])
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        signature = make_signature(config)
        model = build_model(config).to(device)
        model.train()
        model.assert_frozen()
        optimizer, scheduler = make_optimizer_scheduler(config, model, plan.steps)
        start, global_step = 1, 0
        if args.resume:
            checkpoint = restore_checkpoint(args.resume, model, signature=signature,
                                             optimizer=optimizer, scheduler=scheduler)
            reconcile_metrics(output, checkpoint)
            start, global_step = checkpoint['epoch'] + 1, checkpoint['global_step']
            # Recover an interruption between last.pth and the lightweight copy.
            snapshot = output / f"epoch_{checkpoint['epoch']:03d}.pth"
            if not snapshot.exists():
                save_checkpoint(snapshot, model, config=config, signature=signature,
                    epoch=checkpoint['epoch'], global_step=global_step, best_miou=None,
                    best_epoch=None, bad_epochs=0, metrics_row=checkpoint.get('metrics_row'))
            del checkpoint
        else:
            initialization = load_epoch25(config, model, signature)
            (output / 'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            code = {str(p.relative_to(HERE)): sha256(p) for p in sorted(HERE.rglob('*.py'))}
            write_json(output / 'run_manifest.json', {**report, 'signature': signature,
                'initialization': initialization, 'parameter_counts': parameter_report(model),
                'source_hashes': code, 'diagnostic_run': config['loveda'].get('diagnostic_steps_per_epoch') is not None})
        if start > t['max_epochs']:
            log('already_complete', last_epoch=start - 1, output=str(output))
            return
        if stop < start:
            raise ValueError('Requested stopping epoch has already been completed')
        dataset = MixedDataset(manifest, augmentation=config['augmentation'])
        criterion = make_criterion(config, report['source_normalizer']).to(device)
        last_complete = start - 1
        log('training_start', **report, next_epoch=start, initialization_epoch=25, pid=os.getpid())
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        try:
            for epoch in range(start, stop + 1):
                sampler = make_sampler(config, manifest, epoch)
                write_json(output / 'status.json', {'state': 'running', 'last_epoch': last_complete,
                    'active_epoch': epoch, 'global_step': global_step, 'validation_enabled': False})
                result = train_epoch(config, model, dataset, sampler, criterion, optimizer, scheduler,
                                     device, epoch=epoch, global_step=global_step)
                global_step = result['global_step']
                row = {'epoch': epoch, 'global_step': global_step, 'trainloss': result['loss_total'],
                       'lr': scheduler.get_last_lr()[0], 'train_seconds': result['seconds'],
                       'peak_memory_gib': result['peak_memory_gib'], 'source_normalizer': result['expected_source_weight']}
                for key in ('loss_ce', 'loss_mask', 'loss_dice', 'loss_aux'):
                    row['train_' + key] = result[key]
                for source in SOURCES:
                    row[source + '_count'] = result['source_counts'][source]
                    row[source + '_raw_loss'] = result['source_raw_loss'][source]
                    row[source + '_has_car_after_aug'] = result['vehicle_present_after_augmentation'].get(source, 0)
                common = dict(config=config, signature=signature, epoch=epoch, global_step=global_step,
                              best_miou=None, best_epoch=None, bad_epochs=0, metrics_row=row)
                save_checkpoint(output / 'last.pth', model, optimizer=optimizer, scheduler=scheduler, **common)
                last_complete = epoch
                save_checkpoint(output / f'epoch_{epoch:03d}.pth', model, **common)
                append_metrics_atomic(output / 'epoch_metrics.csv', row)
                write_json(output / 'epochs' / f'epoch_{epoch:03d}.json', {**result, 'sampling': sampler.report()})
                log('epoch_complete', **row)
        except KeyboardInterrupt:
            write_json(output / 'status.json', {'state': 'paused', 'last_epoch': last_complete,
                'restart_incomplete_epoch': True, 'resume': str(output / 'last.pth') if last_complete else 'restart from epoch 25'})
            log('paused', last_epoch=last_complete, output=str(output))
            return
        except Exception as error:
            write_json(output / 'status.json', {'state': 'failed', 'last_epoch': last_complete,
                'error_type': type(error).__name__, 'message': str(error), 'restart_incomplete_epoch': True})
            raise
        state = 'complete' if last_complete == t['max_epochs'] else 'paused'
        write_json(output / 'status.json', {'state': state, 'last_epoch': last_complete,
            'global_step': global_step, 'validation_enabled': False})
        log(state, last_epoch=last_complete, global_step=global_step, output=str(output))


if __name__ == '__main__':
    main()
