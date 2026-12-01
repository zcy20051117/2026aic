from __future__ import annotations
import argparse,csv,json,math,os,platform,subprocess,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import yaml
from .config import load_config,PROJECT_ROOT
from .data.constants import CLASS_NAMES
from .data.dataset import AICDataset,build_records,diagnostic_subset
from .runtime import build_model,build_criterion,seed_all
from .engine.optim import build_adamw,PolynomialWarmupScheduler
from .engine.loop import make_loader,run_epoch
from .engine.checkpoint import run_signature,save_checkpoint,restore_checkpoint,sha256,load_downstream

def json_safe(value):
    if isinstance(value,np.ndarray):return json_safe(value.tolist())
    if isinstance(value,np.generic):return json_safe(value.item())
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    return value

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(json_safe(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)

def append_metrics_atomic(path,row):
    path=Path(path)
    old=list(csv.DictReader(path.open(encoding='utf-8'))) if path.exists() else []
    if len(old)!=int(row['epoch'])-1:raise ValueError('Metric row does not follow existing epochs')
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
        writer.writerows(old);writer.writerow(row);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

def prepare_records(config):
    train,val=build_records(config['data'])
    diag=config['diagnostics']
    return diagnostic_subset(train,diag['train_limit'],config['seed']),diagnostic_subset(val,diag['val_limit'],config['seed']+1)

def parameter_report(model):
    groups={}
    for name,p in model.named_parameters():
        prefix='dino_backbone' if name.startswith('dino_adapter.backbone.') else name.split('.')[0]
        row=groups.setdefault(prefix,{'trainable':0,'frozen':0})
        row['trainable' if p.requires_grad else 'frozen']+=p.numel()
    return groups

def source_snapshot(output):
    files={}
    for p in sorted((PROJECT_ROOT/'aic_dual_m2f').rglob('*.py')):files[str(p.relative_to(PROJECT_ROOT))]=sha256(p)
    write_json(output/'source_hashes.json',files)

def main():
    parser=argparse.ArgumentParser(description='Frozen encoder(s), trainable adapter and full Mask2Former with validation')
    parser.add_argument('--config',default=str(PROJECT_ROOT/'configs/fusion.yaml'))
    continuation=parser.add_mutually_exclusive_group()
    continuation.add_argument('--resume',type=Path)
    continuation.add_argument('--start-validated',action='store_true',
                              help='Begin epoch 1 from this run\'s validated epoch-0 best.pth')
    parser.add_argument('--check-only',action='store_true',help='Verify --start-validated without training')
    parser.add_argument('--stop-after-epoch',type=int,
                        help='Stop after this new-run epoch, keeping the original learning-rate schedule resumable')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.check_only and not args.start_validated:raise ValueError('--check-only requires --start-validated')
    config=load_config(args.config);t=config['training'];output=Path(t['output_dir'])
    if config['data'].get('split_mode','holdout')=='full' or config['validation'].get('enabled',True) is False:
        raise ValueError('Use train_full for training without validation')
    patience=t.get('patience')
    stop_epoch=t['max_epochs'] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1<=stop_epoch<=t['max_epochs']:
        raise ValueError('--stop-after-epoch must be between 1 and configured max_epochs')
    if args.resume:
        if not args.resume.is_file() or not output.exists():raise FileNotFoundError('Resume requires an existing run and checkpoint')
        if args.resume.resolve()!=output.joinpath('last.pth').resolve():raise ValueError('Resume must use this run\'s last.pth')
    elif args.start_validated:
        if not output.exists() or not (output/'initial_validation.json').is_file() or not (output/'best.pth').is_file():
            raise FileNotFoundError('A completed epoch-0 validation and best.pth are required')
        if (output/'last.pth').exists() or (output/'epoch_metrics.csv').exists():
            raise ValueError('Training epochs already exist; use --resume with last.pth')
        status=json.loads((output/'status.json').read_text())
        if status.get('state')!='validated_only':raise ValueError('Run is not in validated-only state')
    elif output.exists() and any(output.iterdir()):raise FileExistsError(f'Run directory is not empty: {output}')
    output.mkdir(parents=True,exist_ok=True)
    lock=output/'.training.lock'
    # flock releases on process exit; a leftover empty file does not block recovery.
    import fcntl
    lock_handle=lock.open('a')
    fcntl.flock(lock_handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    seed_all(config['seed'])
    records,val_records=prepare_records(config)
    signature=run_signature(config)
    train_set=AICDataset(records,image_size=config['data']['image_size'],augmentation=config['augmentation'])
    val_set=AICDataset(val_records,image_size=config['data']['image_size'])
    model=build_model(config).to(device)
    warm_start=None
    if not args.resume and not args.start_validated and t.get('initial_checkpoint'):
        source_path=Path(t['initial_checkpoint']).resolve(strict=True)
        source_payload=torch.load(source_path,map_location='cpu',weights_only=False)
        if source_payload.get('format')!='aic_dual_m2f_v1': raise ValueError('Unsupported initial checkpoint format')
        load_downstream(model,source_payload['downstream'])
        warm_start={'source_checkpoint':str(source_path),'source_checkpoint_sha256':sha256(source_path),'source_epoch':int(source_payload['epoch']),'source_best_miou':source_payload.get('best_miou'),'copied_tensors':len(source_payload['downstream']),'optimizer_state':'reinitialized because the training split changed','scheduler_state':'reinitialized for the requested 20-epoch run'}
        del source_payload
    criterion=build_criterion(config,records).to(device)
    optimizer=build_adamw(model,learning_rate=t['learning_rate'],weight_decay=t['weight_decay'])
    steps_per_epoch=math.ceil(len(records)/t['target_effective_batch'])
    scheduler=PolynomialWarmupScheduler(optimizer,total_steps=steps_per_epoch*t['max_epochs'],
        warmup_steps=steps_per_epoch*t['warmup_epochs'],warmup_start_factor=t['warmup_start_factor'],
        power=t['poly_power'],min_learning_rate=t['min_learning_rate'])
    start=1;global_step=0;best=-math.inf;best_epoch=0;bad_epochs=0
    if args.resume:
        checkpoint=restore_checkpoint(args.resume,model,signature=signature,optimizer=optimizer,scheduler=scheduler)
        start=checkpoint['epoch']+1;global_step=checkpoint['global_step'];best=checkpoint['best_miou']
        best_epoch=checkpoint['best_epoch'];bad_epochs=checkpoint['bad_epochs']
        # Recover a crash between the atomic checkpoint save and the CSV append.
        existing=list(csv.DictReader((output/'epoch_metrics.csv').open())) if (output/'epoch_metrics.csv').exists() else []
        if len(existing)==checkpoint['epoch']-1 and checkpoint.get('metrics_row'):
            recovered=checkpoint['metrics_row']
            if int(recovered['epoch'])!=checkpoint['epoch']:raise ValueError('Invalid recovery metric row')
            append_metrics_atomic(output/'epoch_metrics.csv',recovered)
            existing.append(recovered)
        if len(existing)!=checkpoint['epoch'] or int(existing[-1]['epoch'])!=checkpoint['epoch']:
            raise ValueError('Metrics/checkpoint epochs differ; reconcile interrupted output before resuming')
    elif args.start_validated:
        checkpoint=restore_checkpoint(output/'best.pth',model,signature=signature)
        if checkpoint['epoch']!=0 or checkpoint['global_step']!=0 or checkpoint['best_epoch']!=0:
            raise ValueError('Validated starting checkpoint must be epoch 0')
        best=checkpoint['best_miou'];best_epoch=0
        initial=json.loads((output/'initial_validation.json').read_text())
        if initial['miou']!=best:raise ValueError('Epoch-0 checkpoint and validation metric differ')
    else:
        (output/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        source_snapshot(output)
        write_json(output/'run_manifest.json',{'signature':signature,'parameter_counts':parameter_report(model),
            'training_record_counts':dict(Counter(r[2] for r in records)),'validation_count':len(val_records),
            'training_records':records,'validation_records':val_records,
            'expected_source_weight':criterion.expected_source_weight,'steps_per_epoch':steps_per_epoch,
            'torch':torch.__version__,'python':platform.python_version(),
            'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
            'diagnostic_run':config['diagnostics']['train_limit'] is not None or config['diagnostics']['val_limit'] is not None,
            'warm_start':warm_start})
    if stop_epoch<start:
        raise ValueError(f'Last saved epoch is {start-1}; requested stop epoch {stop_epoch} is already past')
    if args.check_only:
        print(json.dumps({'event':'validated_start_ready','checkpoint_epoch':0,'initial_miou':best,
                          'next_epoch':start,'stop_after_epoch':stop_epoch,'output':str(output)}),flush=True)
        return
    print(json.dumps({'event':'run_start','output':str(output),'epoch':start,'parameter_counts':parameter_report(model),
                      'train_records':len(records),'validation':len(val_records),
                      'stop_after_epoch':stop_epoch,'source_normalizer':criterion.expected_source_weight}),flush=True)
    val_loader=make_loader(val_set,batch_size=config['validation']['batch_size'],workers=t['num_workers'],seed=config['seed']+100000,shuffle=False)
    if warm_start is not None:
        initial=run_epoch(model,val_loader,criterion,device,config=config,epoch=0)
        if not math.isfinite(initial['miou']):raise FloatingPointError('Initial warm-start mIoU is non-finite')
        best=initial['miou'];best_epoch=0
        write_json(output/'initial_validation.json',initial)
        save_checkpoint(output/'best.pth',model,config=config,signature=signature,epoch=0,global_step=0,
                        best_miou=best,best_epoch=0,bad_epochs=0)
        write_json(output/'best_metrics.json',initial)
        np.savetxt(output/'final_best_confusion.csv',np.asarray(initial['confusion']),delimiter=',',fmt='%d',
                   header=','.join(CLASS_NAMES),comments='')
        print(json.dumps({'event':'warm_start_evaluated','source_epoch':warm_start['source_epoch'],
                          'initial_miou':best,'output':str(output)}),flush=True)
    last_completed_epoch=start-1
    for epoch in range(start,stop_epoch+1):
        if patience is not None and bad_epochs>=patience:break
        loader=make_loader(train_set,batch_size=t['physical_batch_size'],workers=t['num_workers'],seed=config['seed']+epoch,shuffle=True)
        tr=run_epoch(model,loader,criterion,device,config=config,epoch=epoch,optimizer=optimizer,scheduler=scheduler,global_step=global_step)
        global_step=tr['global_step']
        va=run_epoch(model,val_loader,criterion,device,config=config,epoch=epoch)
        if not math.isfinite(va['miou']):raise FloatingPointError('Validation mIoU is non-finite')
        improved=va['miou']>best
        if improved:best=va['miou'];best_epoch=epoch;bad_epochs=0
        else:bad_epochs+=1
        row={'epoch':epoch,'global_step':global_step,'trainloss':tr['loss_total'],'valloss':va['loss_total'],
             'miou':va['miou'],'pixel_accuracy':va['pixel_accuracy'],'lr':scheduler.get_last_lr()[0],
             'best_miou':best,'best_epoch':best_epoch,'bad_epochs':bad_epochs,
             'train_seconds':tr['seconds'],'val_seconds':va['seconds'],'peak_memory_gib':max(tr['peak_memory_gib'],va['peak_memory_gib'])}
        for source in ['original','trainadd']:
            row[source+'_count']=tr['source_counts'].get(source,0);row[source+'_raw_loss']=tr['source_raw_loss'].get(source,0.)
        for split,results in [('train',tr),('val',va)]:
            for key in ['loss_ce','loss_mask','loss_dice','loss_aux']:row[f'{split}_{key}']=results[key]
        spectral=getattr(model,'spectral',None)
        if spectral is not None:row['fft_gate']=float(spectral.gate_logit.detach().tanh())
        for i,name in enumerate(CLASS_NAMES):
            for metric in ['iou','precision','recall']:row[f'{name.lower()}_{metric}']=va['per_class_'+metric][i]
        validation_dir=output/'validation';validation_dir.mkdir(exist_ok=True)
        np.savetxt(validation_dir/f'epoch_{epoch:03d}_confusion.csv',np.asarray(va['confusion']),delimiter=',',fmt='%d',header=','.join(CLASS_NAMES),comments='')
        write_json(validation_dir/f'epoch_{epoch:03d}.json',{'train':tr,'validation':va,'feature_shapes':model.feature_shapes})
        if spectral is not None:write_json(validation_dir/f'epoch_{epoch:03d}_fft.json',spectral.diagnostics())
        if improved:
            save_checkpoint(output/'best.pth',model,config=config,signature=signature,epoch=epoch,global_step=global_step,best_miou=best,best_epoch=best_epoch,bad_epochs=bad_epochs)
            write_json(output/'best_metrics.json',va)
            np.savetxt(output/'final_best_confusion.csv',np.asarray(va['confusion']),delimiter=',',fmt='%d',header=','.join(CLASS_NAMES),comments='')
        # Save resumable state and its corresponding metric row together in the checkpoint.
        save_checkpoint(output/'last.pth',model,config=config,signature=signature,epoch=epoch,global_step=global_step,
                        best_miou=best,best_epoch=best_epoch,bad_epochs=bad_epochs,optimizer=optimizer,scheduler=scheduler,metrics_row=row)
        append_metrics_atomic(output/'epoch_metrics.csv',row)
        write_json(output/'status.json',{'state':'running','last_epoch':epoch,'best_epoch':best_epoch,'best_miou':best,'global_step':global_step})
        print(json.dumps(json_safe({'event':'epoch_complete',**row}),ensure_ascii=False),flush=True)
        last_completed_epoch=epoch
    paused=stop_epoch<t['max_epochs'] and last_completed_epoch==stop_epoch and (patience is None or bad_epochs<patience)
    final_state='paused' if paused else 'complete'
    write_json(output/'status.json',{'state':final_state,'last_epoch':last_completed_epoch,
                                     'best_epoch':best_epoch,'best_miou':best,'global_step':global_step,
                                     'stop_after_epoch':stop_epoch})
    print(json.dumps({'event':'training_paused' if paused else 'training_complete',
                      'last_epoch':last_completed_epoch,'best_epoch':best_epoch,
                      'best_miou':best,'output':str(output)}),flush=True)

if __name__=='__main__':main()
