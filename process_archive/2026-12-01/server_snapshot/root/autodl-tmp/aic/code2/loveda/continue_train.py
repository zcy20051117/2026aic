"""Continue the completed LoveDA run without resetting optimizer or learning rate."""
import argparse
from copy import deepcopy
import csv
import fcntl
import json
import os
from pathlib import Path
import signal

import torch
import yaml

from aic_dual_m2f.config import load_config
from aic_dual_m2f.engine.checkpoint import load_downstream, restore_checkpoint, restore_rng, save_checkpoint
from aic_dual_m2f.engine.optim import build_adamw, PolynomialWarmupScheduler
from aic_dual_m2f.runtime import build_model, seed_all
from .data import MixedDataset, make_sampler, prepare_manifest
from .losses import make_criterion
from .sampler import SOURCES
from .train import (HERE, log, make_signature, parameter_report,
                    train_epoch, validate_config, write_json)


def validate_source(config, source, signature):
    c = config['continuation']
    if source.get('format') != 'aic_dual_m2f_v1' or source['epoch'] != c['source_epoch']:
        raise ValueError('Unexpected continuation source checkpoint')
    if signature['file_sha256']['initial_checkpoint'] != c['source_sha256']:
        raise ValueError('Source is not the checkpoint used for the verified test_3 ZIP')
    if config['training']['max_epochs'] != c['source_epoch'] + c['additional_epochs']:
        raise ValueError('Additional epoch count is inconsistent')
    if c['scheduler_mode'] != 'preserve_completed_schedule':
        raise ValueError('This continuation must preserve the completed learning-rate schedule')
    if source['scheduler']['step_count'] != source['global_step']:
        raise ValueError('Source optimizer step and scheduler step differ')
    if source['global_step'] < source['scheduler']['total_steps']:
        raise ValueError('Expected the completed ten-epoch learning-rate schedule')
    if any(g['lr'] != source['scheduler']['min_learning_rate'] for g in source['optimizer']['param_groups']):
        raise ValueError('Source learning rate has not reached its recorded minimum')
    target = deepcopy(config)
    target.pop('continuation')
    original = source['config']
    # Permit only this requested extension, LoveDA weighting, and diagnostic I/O.
    for key in ('output_dir','initial_checkpoint','max_epochs','num_workers','log_every_steps'):
        target['training'][key] = original['training'][key]
    target['loveda']['source_weights']['loveda'] = original['loveda']['source_weights']['loveda']
    target['loveda']['diagnostic_steps_per_epoch'] = original['loveda'].get('diagnostic_steps_per_epoch')
    if target != original:
        raise ValueError('Other training, model, data, loss, or augmentation settings changed')
    for key, value in source['signature']['file_sha256'].items():
        if key != 'initial_checkpoint' and signature['file_sha256'].get(key) != value:
            raise ValueError(f'Input file differs from the completed run: {key}')


def make_preserved_optimizer(config, model, scheduler_state):
    t = config['training']
    optimizer = build_adamw(model, learning_rate=t['learning_rate'], weight_decay=t['weight_decay'])
    scheduler = PolynomialWarmupScheduler(optimizer,
        total_steps=scheduler_state['total_steps'], warmup_steps=scheduler_state['warmup_steps'],
        warmup_start_factor=scheduler_state['warmup_start_factor'],
        power=scheduler_state['power'], min_learning_rate=scheduler_state['min_learning_rate'])
    return optimizer, scheduler


def initialize_from_source(model, optimizer, scheduler, source):
    load_downstream(model, source['downstream'])
    optimizer.load_state_dict(source['optimizer'])
    scheduler.load_state_dict(source['scheduler'])
    restore_rng(source['rng'])


def append_continuation_metrics(path, row, source_epoch):
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
    if len(rows) != row['epoch'] - source_epoch - 1:
        raise ValueError('Continuation metric row does not follow the previous epoch')
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([*rows, row])
    os.replace(temporary, path)


def reconcile_metrics(output, payload, source_epoch):
    path = output/'epoch_metrics.csv'
    rows = []
    if path.exists():
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
    expected = payload['epoch'] - source_epoch
    if len(rows) == expected-1 and payload.get('metrics_row'):
        append_continuation_metrics(path, payload['metrics_row'], source_epoch)
        rows.append(payload['metrics_row'])
    if len(rows) != expected or (rows and int(rows[-1]['epoch']) != payload['epoch']):
        raise ValueError('Continuation metrics and last checkpoint differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(HERE/'continue5_w11.yaml'))
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    t, c = config['training'], config['continuation']
    source = torch.load(t['initial_checkpoint'], map_location='cpu', weights_only=False)
    manifest = prepare_manifest(config)
    signature = make_signature(config)
    validate_source(config, source, signature)
    plan = make_sampler(config, manifest, c['source_epoch']+1)
    output = Path(t['output_dir'])
    report = {**plan.report(), 'source_epoch':c['source_epoch'], 'additional_epochs':c['additional_epochs'],
        'source_global_step':source['global_step'], 'additional_optimizer_steps':plan.steps*c['additional_epochs'],
        'planned_final_global_step':source['global_step']+plan.steps*c['additional_epochs'],
        'source_checkpoint':t['initial_checkpoint'], 'source_checkpoint_sha256':c['source_sha256'],
        'weights':config['loveda']['source_weights'], 'normalizer':plan.normalizer(config['loveda']['source_weights']),
        'physical_batch_size':2, 'accumulation_steps':4, 'learning_rates':[g['lr'] for g in source['optimizer']['param_groups']],
        'scheduler_mode':c['scheduler_mode'], 'output':str(output), 'validation_enabled':False,
        'diagnostic_run':config['loveda'].get('diagnostic_steps_per_epoch') is not None}
    if args.prepare_only:
        write_json(HERE/'checks/continue5_w11_plan.json', report)
        log('continuation_prepared', **report)
        return
    output.mkdir(parents=True, exist_ok=True)
    stop = args.stop_after_epoch or t['max_epochs']
    if not c['source_epoch'] < stop <= t['max_epochs']:
        raise ValueError('Stop epoch must be in the additional epoch range')
    if args.resume and args.resume.resolve() != (output/'last.pt').resolve():
        raise ValueError('Resume using this continuation run’s own last.pt')
    with (output/'.training.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and ((output/'last.pt').exists() or (output/'epoch_metrics.csv').exists()):
            raise FileExistsError('Continuation already exists; use --resume')
        torch.set_num_threads(4)
        seed_all(config['seed'])
        model = build_model(config).cuda()
        optimizer, scheduler = make_preserved_optimizer(config, model, source['scheduler'])
        start, step = source['epoch']+1, source['global_step']
        if args.resume:
            payload = restore_checkpoint(args.resume, model, signature=signature, optimizer=optimizer, scheduler=scheduler)
            reconcile_metrics(output, payload, c['source_epoch'])
            start, step = payload['epoch']+1, payload['global_step']
            del payload
        else:
            initialize_from_source(model, optimizer, scheduler, source)
            (output/'resolved_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
            write_json(output/'run_manifest.json', {**report, 'signature':signature,
                'parameter_counts':parameter_report(model), 'checkpoint_policy':'last_only'})
        del source
        if start > t['max_epochs']:
            log('already_complete', last_epoch=start-1)
            return
        dataset = MixedDataset(manifest, augmentation=config['augmentation'])
        criterion = make_criterion(config, report['normalizer']).cuda()
        last_complete = start-1
        log('training_start', **report, next_epoch=start, global_step=step, pid=os.getpid(), checkpoint_policy='last_only')
        def interrupt(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        try:
            for epoch in range(start, stop+1):
                write_json(output/'status.json', {'state':'running','active_epoch':epoch,'last_epoch':last_complete,
                    'global_step':step,'source_epoch':c['source_epoch'],'pid':os.getpid(),'validation_enabled':False})
                sampler = make_sampler(config, manifest, epoch)
                result = train_epoch(config, model, dataset, sampler, criterion, optimizer, scheduler,
                    torch.device('cuda'), epoch=epoch, global_step=step)
                step = result['global_step']
                row = {'epoch':epoch,'global_step':step,'trainloss':result['loss_total'],
                    'lr':scheduler.get_last_lr()[0],'train_seconds':result['seconds'],
                    'peak_memory_gib':result['peak_memory_gib'],'source_normalizer':result['expected_source_weight']}
                for key in ('loss_ce','loss_mask','loss_dice','loss_aux'):
                    row['train_'+key] = result[key]
                for s in SOURCES:
                    row[s+'_count'] = result['source_counts'][s]
                    row[s+'_raw_loss'] = result['source_raw_loss'][s]
                    row[s+'_has_car_after_aug'] = result['vehicle_present_after_augmentation'].get(s,0)
                save_checkpoint(output/'last.pt', model, config=config, signature=signature, epoch=epoch,
                    global_step=step,best_miou=None,best_epoch=None,bad_epochs=0,
                    optimizer=optimizer,scheduler=scheduler,metrics_row=row)
                last_complete = epoch
                append_continuation_metrics(output/'epoch_metrics.csv', row, c['source_epoch'])
                write_json(output/'epochs'/f'epoch_{epoch:03d}.json', {**result,'sampling':sampler.report()})
                log('epoch_complete', **row)
        except KeyboardInterrupt:
            write_json(output/'status.json', {'state':'paused','last_epoch':last_complete,
                'restart_incomplete_epoch':True,'resume':str(output/'last.pt') if (output/'last.pt').exists() else t['initial_checkpoint']})
            log('paused',last_epoch=last_complete)
            return
        except Exception as error:
            write_json(output/'status.json', {'state':'failed','last_epoch':last_complete,
                'error':f'{type(error).__name__}: {error}'})
            raise
        state = 'complete' if last_complete == t['max_epochs'] else 'paused'
        write_json(output/'status.json', {'state':state,'last_epoch':last_complete,'global_step':step,
            'source_epoch':c['source_epoch'],'validation_enabled':False})
        log(state,last_epoch=last_complete,global_step=step)


if __name__ == '__main__':
    main()
