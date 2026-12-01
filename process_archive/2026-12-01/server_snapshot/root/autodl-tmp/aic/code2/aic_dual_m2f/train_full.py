from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import json
import math
from pathlib import Path

import torch
import yaml

from .config import load_config
from .data.dataset import AICDataset
from .engine.checkpoint import run_signature,save_checkpoint,restore_checkpoint
from .engine.loop import make_loader,run_epoch
from .engine.optim import build_adamw,PolynomialWarmupScheduler
from .runtime import build_model,build_criterion,seed_all
from .train import prepare_records,parameter_report,source_snapshot,write_json,append_metrics_atomic


def validate_full_config(config):
    if config['model'].get('encoder')!='dino' or config['data'].get('split_mode')!='full':
        raise ValueError('This entry point requires a single DINO and the full labelled split')
    if config['validation'].get('enabled') is not False or config['training'].get('patience') is not None:
        raise ValueError('Full training must disable validation and early stopping')
    if config['training'].get('initial_checkpoint'):
        raise ValueError('Fresh downstream initialization is required; use --resume only for interruption recovery')


def main():
    parser=argparse.ArgumentParser(description='Single frozen DINO; full labelled data; fixed epochs; last checkpoint')
    parser.add_argument('--config',required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--stop-after-epoch',type=int,help='Pause after a complete epoch without changing the learning-rate plan')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    config=load_config(args.config);validate_full_config(config)
    t=config['training'];output=Path(t['output_dir'])
    stop=t['max_epochs'] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1<=stop<=t['max_epochs']:raise ValueError('Invalid stopping epoch')
    if args.resume:
        if args.resume.resolve()!=output.joinpath('last.pth').resolve() or not args.resume.is_file():
            raise ValueError('Resume requires this run\'s last.pth')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Run directory is not empty: {output}')
    torch.set_num_threads(4);seed_all(config['seed']);device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    records,val_records=prepare_records(config)
    if val_records:raise ValueError('Full-data training must not have a validation set')
    signature=run_signature(config)
    model=build_model(config).to(device);model.train();model.assert_frozen()
    if any(name.startswith(('yolo_backbone.','fusion.')) for name,_ in model.named_parameters()):
        raise RuntimeError('Unexpected YOLO or dual-encoder fusion parameters')
    steps=math.ceil(len(records)/t['target_effective_batch'])
    report={'event':'full_training_ready','training_record_counts':dict(Counter(r[2] for r in records)),
            'train_records':len(records),'validation_count':0,'max_epochs':t['max_epochs'],
            'steps_per_epoch':steps,'total_optimizer_steps':steps*t['max_epochs'],
            'parameter_counts':parameter_report(model),'initialization':'pretrained DINO; fresh downstream',
            'selected_checkpoint':'last.pth','output':str(output)}
    if args.check_only:
        if args.resume:restore_checkpoint(args.resume,model,signature=signature)
        print(json.dumps(report),flush=True)
        return
    output.mkdir(parents=True,exist_ok=True)
    lock_handle=(output/'.training.lock').open('a')
    fcntl.flock(lock_handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not args.resume and any(p.name!='.training.lock' for p in output.iterdir()):
        raise FileExistsError(f'Run directory became nonempty: {output}')
    criterion=build_criterion(config,records).to(device)
    optimizer=build_adamw(model,learning_rate=t['learning_rate'],weight_decay=t['weight_decay'])
    scheduler=PolynomialWarmupScheduler(optimizer,total_steps=steps*t['max_epochs'],
        warmup_steps=steps*t['warmup_epochs'],warmup_start_factor=t['warmup_start_factor'],
        power=t['poly_power'],min_learning_rate=t['min_learning_rate'])
    start=1;global_step=0
    if args.resume:
        checkpoint=restore_checkpoint(args.resume,model,signature=signature,optimizer=optimizer,scheduler=scheduler)
        start=checkpoint['epoch']+1;global_step=checkpoint['global_step']
        metrics=output/'epoch_metrics.csv'
        with metrics.open(newline='',encoding='utf-8') if metrics.exists() else open('/dev/null') as stream:
            rows=list(csv.DictReader(stream))
        if len(rows)==checkpoint['epoch']-1 and checkpoint.get('metrics_row'):
            append_metrics_atomic(metrics,checkpoint['metrics_row']);rows.append(checkpoint['metrics_row'])
        if len(rows)!=checkpoint['epoch'] or int(rows[-1]['epoch'])!=checkpoint['epoch']:
            raise ValueError('Checkpoint and metrics are inconsistent')
    else:
        (output/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        source_snapshot(output)
        write_json(output/'run_manifest.json',{**report,'signature':signature,'training_records':records,
                   'validation_records':[],'diagnostic_run':config['diagnostics']['train_limit'] is not None,
                   'expected_source_weight':criterion.expected_source_weight})
    if start>stop+1:raise ValueError('Requested stop is before the last completed epoch')
    print(json.dumps({**report,'event':'full_training_start','next_epoch':start}),flush=True)
    dataset=AICDataset(records,image_size=config['data']['image_size'],augmentation=config['augmentation'])
    last_completed=start-1
    try:
        for epoch in range(start,stop+1):
            write_json(output/'status.json',{'state':'running','last_epoch':last_completed,'active_epoch':epoch,
                                             'global_step':global_step,'validation_enabled':False})
            loader=make_loader(dataset,batch_size=t['physical_batch_size'],workers=t['num_workers'],
                               seed=config['seed']+epoch,shuffle=True)
            result=run_epoch(model,loader,criterion,device,config=config,epoch=epoch,
                             optimizer=optimizer,scheduler=scheduler,global_step=global_step)
            global_step=result['global_step']
            row={'epoch':epoch,'global_step':global_step,'trainloss':result['loss_total'],
                 'lr':scheduler.get_last_lr()[0],'train_seconds':result['seconds'],
                 'peak_memory_gib':result['peak_memory_gib']}
            for key in ('loss_ce','loss_mask','loss_dice','loss_aux'):row['train_'+key]=result[key]
            for source in ('original','trainadd'):
                row[source+'_count']=result['source_counts'].get(source,0)
                row[source+'_raw_loss']=result['source_raw_loss'].get(source,0.)
            save_checkpoint(output/'last.pth',model,config=config,signature=signature,epoch=epoch,
                            global_step=global_step,best_miou=None,best_epoch=None,bad_epochs=0,
                            optimizer=optimizer,scheduler=scheduler,metrics_row=row)
            append_metrics_atomic(output/'epoch_metrics.csv',row)
            last_completed=epoch
            print(json.dumps({'event':'epoch_complete',**row}),flush=True)
    except KeyboardInterrupt:
        write_json(output/'status.json',{'state':'paused','last_epoch':last_completed,
                    'validation_enabled':False,'resume_from':'last complete epoch'})
        print('Interrupted: use last.pth to repeat the incomplete epoch.',flush=True)
        return
    state='complete' if last_completed==t['max_epochs'] else 'paused'
    write_json(output/'status.json',{'state':state,'last_epoch':last_completed,'global_step':global_step,
                                    'validation_enabled':False,'selected_checkpoint':'last.pth'})
    print(json.dumps({'event':'full_training_'+state,'last_epoch':last_completed,'output':str(output)}),flush=True)


if __name__=='__main__':main()
