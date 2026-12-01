"""Warm-start the original SAM E17 model for ten four-source training epochs."""
import argparse
from collections import Counter
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time

import bootstrap
import torch
from torch.utils.data import DataLoader
import yaml

from data import MixedSAMDataset, aic_collate, make_sampler, prepare_manifest
from losses import FourSourceSAMLoss
from optim import build_adamw, PolynomialWarmupScheduler
from runtime import (build_model, enforce_frozen_eval, load_model_checkpoint, load_prompts,
    make_signature, move_batch, restore_rng, rng_state, seed_all, seed_worker, sha256)
from sampler import SOURCES

HERE = Path(__file__).resolve().parent


def log(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=False), flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    os.replace(temporary, path)


def append_metrics(path, row):
    rows = []
    if path.exists():
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
    if rows and int(rows[-1]['epoch']) >= row['epoch']:
        return
    rows.append(row)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def save_last(path, model, optimizer, scheduler, config, signature, original_args, row):
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    # Include the inherited trained backbone tensors even when frozen in future runs.
    names = trainable | model._persistent_state_names | {n for n, _ in model.named_buffers()}
    state = {n: p.detach().cpu() for n, p in model.state_dict().items() if n in names}
    inference_args = {**original_args, 'checkpoint': config['model']['base_checkpoint'],
        'prompts_json': config['model']['prompts_json'], 'stage': config['model']['train_stage'],
        'epochs': config['training']['max_epochs'],
        'batch_size': config['training']['physical_batch_size'],
        'grad_accum': config['training']['accumulation_steps'],
        'supplement_source': 'none', 'loss_stage': config['loss']['stage'],
        'class_weights': config['loss']['class_weights']}
    payload = {'format': 'aic_sam31_trainable_state_v2', 'model': state,
        'trainable_names': sorted(trainable), 'state_names': sorted(state),
        'epoch': row['epoch'], 'step': row['global_step'], 'global_step': row['global_step'],
        'metrics': row, 'metrics_row': row, 'args': inference_args, 'best_miou': None,
        'config': config, 'signature': signature, 'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(), 'rng': rng_state()}
    temporary = path.with_suffix('.pt.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def restore_last(path, model, optimizer, scheduler, signature):
    payload = load_model_checkpoint(model, path)
    if payload['signature'] != signature:
        raise ValueError('Checkpoint configuration or input files changed during resume')
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload


def train_epoch(config, model, dataset, sampler, criterion, optimizer, scheduler, epoch, step, output):
    training = config['training']
    model.train()
    enforce_frozen_eval(model)
    accumulation = training['accumulation_steps']
    loader = DataLoader(dataset, batch_size=training['physical_batch_size'], sampler=sampler, num_workers=training['num_workers'],
        collate_fn=aic_collate, pin_memory=True, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(config['seed'] + epoch))
    criterion.normalizer = sampler.normalizer(config['data']['source_weights'])
    totals, counts, source_losses, cars = Counter(), Counter(), Counter(), Counter()
    optimizer.zero_grad(set_to_none=True)
    samples = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    parameters = [p for p in model.parameters() if p.requires_grad]
    for microbatch, batch in enumerate(loader):
        batch = move_batch(batch, torch.device('cuda'))
        sources = batch.aic_sources
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=training['bf16']):
            outputs = model(batch)
        with torch.autocast('cuda', enabled=False):
            losses = criterion(outputs, batch.aic_labels, sources)
        if not torch.isfinite(losses['loss']):
            raise FloatingPointError(f'Non-finite loss at epoch {epoch}, microbatch {microbatch}')
        (losses['loss'] / accumulation).backward()
        samples += len(sources)
        for key, value in losses.items():
            if key.startswith('loss'):
                totals[key] += float(value.detach()) * len(sources)
        car_presence = (batch.aic_labels == 8).flatten(1).any(1).tolist()
        for source, raw_loss, has_car in zip(sources, losses['per_image_loss'].tolist(), car_presence):
            counts[source] += 1
            source_losses[source] += raw_loss
            cars[source] += int(has_car)
        if (microbatch + 1) % accumulation == 0:
            norm = float(torch.nn.utils.clip_grad_norm_(parameters, training['gradient_clip_norm'], error_if_nonfinite=True))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % training['log_every_steps'] == 0 or microbatch == accumulation-1:
                log('train_step', epoch=epoch, step=step, samples=samples, loss=totals['loss']/samples,
                    lr=scheduler.get_last_lr()[0], gradient_norm=norm,
                    seconds=round(time.perf_counter()-started, 2),
                    peak_memory_gib=torch.cuda.max_memory_allocated()/1024**3)
                write_json(output/'status.json', {'state':'running','active_epoch':epoch,
                    'last_epoch':epoch-1,'global_step':step,'samples_in_epoch':samples,'pid':os.getpid()})
        del batch, outputs, losses
    if dict(counts) != sampler.source_counts:
        raise RuntimeError('Observed source counts differ from the sampler')
    result = {'epoch': epoch, 'global_step': step, 'trainloss': totals['loss']/samples,
        'lr':scheduler.get_last_lr()[0], 'train_seconds':time.perf_counter()-started,
        'peak_memory_gib':torch.cuda.max_memory_allocated()/1024**3,
        'source_normalizer':criterion.normalizer}
    result.update({'train_'+k:v/samples for k,v in totals.items() if k!='loss'})
    for source in SOURCES:
        result[source+'_count'] = counts[source]
        result[source+'_raw_loss'] = source_losses[source]/counts[source]
        result[source+'_has_car_after_aug'] = cars[source]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'config.yaml')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    t = config['training']
    if (t['physical_batch_size'], t['accumulation_steps']) not in ((2, 4), (3, 3)):
        raise ValueError('Expected physical batch/accumulation 2x4 or 3x3')
    if t['validation_enabled'] or config['model']['train_stage'] != 'D':
        raise ValueError('This experiment preserves Stage D and has no validation')
    if set(config['data']['source_weights']) != set(SOURCES):
        raise ValueError('Expected all four data sources')
    manifest = prepare_manifest(config)
    plan = make_sampler(config, manifest, 1)
    report = {**plan.report(), 'weights':config['data']['source_weights'],
        'normalizer':plan.normalizer(config['data']['source_weights']),
        'physical_batch_size':t['physical_batch_size'], 'accumulation_steps':t['accumulation_steps'],
        'effective_batch_size':t['physical_batch_size']*t['accumulation_steps'],
        'max_epochs':t['max_epochs'], 'total_optimizer_steps':plan.steps*t['max_epochs']}
    if args.prepare_only:
        write_json(HERE/'checks/data_plan.json', report)
        log('data_prepared', **report)
        return
    output = Path(t['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    stop = args.stop_after_epoch or t['max_epochs']
    if not 1 <= stop <= t['max_epochs']:
        raise ValueError('Invalid stopping epoch')
    if args.resume and args.resume.resolve() != (output/'last.pt').resolve():
        raise ValueError('Resume this run using its own last.pt')
    with (output/'.training.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and ((output/'last.pt').exists() or (output/'epoch_metrics.csv').exists()):
            raise FileExistsError('A run already exists; use --resume to continue')
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('high')
        seed_all(config['seed'])
        signature = make_signature(config)
        log('loading_model', initial_checkpoint=config['model']['initial_checkpoint'])
        model, original_args, model_report = build_model(config)
        optimizer = build_adamw(model, learning_rate=t['learning_rate'], weight_decay=t['weight_decay'])
        scheduler = PolynomialWarmupScheduler(optimizer, total_steps=plan.steps*t['max_epochs'],
            warmup_steps=t['warmup_steps'], warmup_start_factor=t['warmup_start_factor'],
            power=t['poly_power'], min_learning_rate=t['min_learning_rate'])
        start, step = 1, 0
        if args.resume:
            payload = restore_last(args.resume, model, optimizer, scheduler, signature)
            start, step = payload['epoch']+1, payload['global_step']
            append_metrics(output/'epoch_metrics.csv', payload['metrics_row'])
            del payload
        else:
            (output/'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
            write_json(output/'run_manifest.json', {**report, 'signature':signature, 'model':model_report,
                'code_sha256':{p.name:sha256(p) for p in HERE.glob('*.py')},
                'validation':False, 'checkpoint_policy':'last_only'})
        if start > t['max_epochs']:
            log('already_complete', last_epoch=start-1)
            return
        dataset = MixedSAMDataset(manifest, load_prompts(Path(config['model']['prompts_json'])), config['augmentation'])
        criterion = FourSourceSAMLoss(config, report['normalizer']).cuda()
        last_complete = start-1
        log('training_start', **report, model=model_report, next_epoch=start, global_step=step,
            pid=os.getpid(), output=str(output), checkpoint_policy='last_only')
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        signal.signal(signal.SIGINT, interrupt)
        try:
            for epoch in range(start, stop+1):
                write_json(output/'status.json', {'state':'running','last_epoch':last_complete,
                    'active_epoch':epoch,'global_step':step,'pid':os.getpid()})
                sampler = make_sampler(config, manifest, epoch)
                row = train_epoch(config, model, dataset, sampler, criterion, optimizer, scheduler, epoch, step, output)
                step = row['global_step']
                save_last(output/'last.pt', model, optimizer, scheduler, config, signature, original_args, row)
                last_complete = epoch
                append_metrics(output/'epoch_metrics.csv', row)
                write_json(output/'epochs'/f'epoch_{epoch:03d}.json', {**row,'sampling':sampler.report()})
                log('epoch_complete', **row)
        except KeyboardInterrupt:
            write_json(output/'status.json', {'state':'paused','last_epoch':last_complete,
                'restart_incomplete_epoch':True, 'resume':str(output/'last.pt') if last_complete else None})
            log('paused', last_epoch=last_complete)
            return
        except Exception as error:
            write_json(output/'status.json', {'state':'failed','last_epoch':last_complete,
                'error':f'{type(error).__name__}: {error}'})
            raise
        state = 'complete' if last_complete == t['max_epochs'] else 'paused'
        write_json(output/'status.json', {'state':state, 'last_epoch':last_complete,'global_step':step,
            'validation_enabled':False})
        log(state, last_epoch=last_complete, global_step=step)


if __name__ == '__main__':
    main()
