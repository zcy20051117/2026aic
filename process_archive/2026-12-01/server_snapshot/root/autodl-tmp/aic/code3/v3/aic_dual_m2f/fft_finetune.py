"""Warm-start a new FFT residual run; retain a validated epoch-zero fallback."""
from __future__ import annotations
import argparse,csv,json,math,signal,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import yaml
from .config import load_config
from .data.constants import CLASS_NAMES
from .data.dataset import AICDataset,build_records,read_names,diagnostic_subset
from .engine.checkpoint import (capture_rng,restore_rng,run_signature,sha256,downstream_state,
    load_downstream,save_checkpoint,restore_checkpoint,frozen_weight_keys)
from .engine.loop import make_loader,run_epoch
from .engine.optim import build_adamw,PolynomialWarmupScheduler
from .metrics.confusion import ConfusionMatrix8
from .models.postprocess import semantic_scores
from .runtime import build_model,build_criterion,seed_all
from .train import write_json,json_safe,append_metrics_atomic,parameter_report,source_snapshot


def log(event,**values):
    print(json.dumps(json_safe({'event':event,**values}),ensure_ascii=False),flush=True)


def prepare_data(config):
    data=config['data']
    if data.get('split_mode')!='holdout' or not data.get('use_trainadd'):
        raise ValueError('FFT fine-tuning requires a holdout split with trainadd')
    train,val=build_records(data)
    names=read_names(data['valadd_list'])
    if len(names)!=data['valadd_count'] or not set(names)<={Path(r[0]).name for r in val}:
        raise ValueError('valadd must match a subset of validation originals')
    if set(names)&{Path(r[0]).name for r in train}:
        raise ValueError('Validation scene or degraded version leaks into new training')
    added=[(str(Path(data['hard_images_dir'])/n),str(Path(data['masks_dir'])/n),'original') for n in names]
    for image,mask,_ in added:
        if not Path(image).is_file() or not Path(mask).is_file():raise FileNotFoundError((image,mask))
    diag=config['diagnostics']
    train=diagnostic_subset(train,diag.get('train_limit'),config['seed'])
    if diag.get('val_limit') is not None:
        # Diagnostic subset includes paired clean/degraded views by construction.
        added=added[:min(diag['val_limit'],len(added))]
        selected={Path(r[0]).name for r in added}
        val=[r for r in val if Path(r[0]).name in selected]
    return train,val,added


def signature_for(config):
    signature=run_signature(config)
    signature['file_sha256']['valadd_list']=sha256(config['data']['valadd_list'])
    signature['file_sha256']['initial_checkpoint']=sha256(config['training']['initial_checkpoint'])
    return signature


def load_source(config,model):
    path=Path(config['training']['initial_checkpoint'])
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('format')!='aic_dual_m2f_v1' or payload['epoch']!=25:
        raise ValueError('Expected the original epoch-25 checkpoint')
    original=dict(payload['config']['model']);target=dict(config['model'])
    original.pop('fft',None);target.pop('fft',None)
    if original!=target or model.spectral is None:
        raise ValueError('Only the FFT residual may differ from the source architecture')
    for key in ('loss','augmentation'):
        if payload['config'][key]!=config[key]:raise ValueError(f'Unexpected {key} change')
    if payload['config']['data']['hard_source_weight']!=config['data']['hard_source_weight']:
        raise ValueError('Source weighting changed')
    for key in frozen_weight_keys(config):
        if sha256(config['model'][key])!=payload['signature']['file_sha256'][key]:
            raise ValueError('Frozen backbone differs from source')
    target_state=downstream_state(model);source=payload['downstream']
    new=set(target_state)-set(source)
    expected={k for k in target_state if k.startswith('spectral.')}
    if new!=expected or set(source)-set(target_state):raise ValueError('Unexpected checkpoint keys')
    for key,value in source.items():
        if value.shape!=target_state[key].shape or value.dtype!=target_state[key].dtype:
            raise ValueError('Tensor mismatch: '+key)
    # Zero only the output projection. Other branch weights and gate remain live.
    with torch.no_grad():model.spectral.up.weight.zero_()
    combined=downstream_state(model);combined.update(source)
    load_downstream(model,combined)
    for key,value in source.items():
        if not torch.equal(model.state_dict()[key].cpu(),value):raise ValueError('Copied tensor differs: '+key)
    return {'source':str(path),'source_epoch':25,'source_sha256':sha256(path),
            'copied_tensors':len(source),'new_tensors':sorted(new),
            'fft_output_zero_initialized':True,'optimizer':'fresh','scheduler':'fresh',
            'validation_is_previously_seen':True}


def make_optimizer(model,config):
    t=config['training']
    template=build_adamw(model,learning_rate=t['learning_rate'],weight_decay=t['weight_decay'])
    spectral_ids={id(p) for p in model.spectral.parameters()}
    groups=[]
    for old in template.param_groups:
        for is_fft in (False,True):
            params=[p for p in old['params'] if (id(p) in spectral_ids)==is_fft]
            if params:groups.append({'params':params,'weight_decay':old['weight_decay'],
                'lr':t['fft_learning_rate'] if is_fft else t['learning_rate'],
                'group_name':('fft_' if is_fft else 'existing_')+old['group_name']})
    ids=[id(p) for g in groups for p in g['params']]
    if len(ids)!=len(set(ids)) or set(ids)!={id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Optimizer parameter coverage mismatch')
    return torch.optim.AdamW(groups,betas=template.defaults['betas'])


def selection(score,best,best_epoch,bad_epochs,epoch):
    if not math.isfinite(score):raise FloatingPointError('Non-finite validation mIoU')
    improved=score>best
    return (score,epoch,0,True) if improved else (best,best_epoch,bad_epochs+1,False)


def matrix_metrics(matrix):
    cm=ConfusionMatrix8();cm.matrix=matrix.copy()
    result=cm.compute(require_all_classes=False)
    result['confusion']=matrix.tolist()
    result['gt_present_classes']=[CLASS_NAMES[i] for i in np.flatnonzero(matrix.sum(1))]
    return result


@torch.inference_mode()
def evaluate(model,config,val,added):
    model.eval();model.assert_frozen()
    rng=capture_rng();started=time.monotonic();results={};paired=np.zeros((8,8),dtype=np.int64)
    paired_names={Path(r[0]).name for r in added}
    try:
        for split,recs in [('val',val),('valadd',added)]:
            cm=ConfusionMatrix8();count=0
            loader=make_loader(AICDataset(recs,image_size=config['data']['image_size']),batch_size=1,
                workers=config['training']['num_workers'],seed=config['seed']+100000,shuffle=False)
            for batch in loader:
                x=batch['image'].cuda(non_blocking=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['training']['bf16']):out=model(x)
                scores=semantic_scores(out['pred_logits'],out['pred_masks'],output_size=batch['semantic'].shape[-2:],
                    query_chunk=config['validation']['query_chunk'])
                pred=scores.argmax(1)[0].cpu().numpy();truth=batch['semantic'][0].numpy()
                one=ConfusionMatrix8();one.update(truth,pred);cm.matrix+=one.matrix
                if split=='val' and batch['filename'][0] in paired_names:paired+=one.matrix
                count+=1
                del x,out,scores
            if count!=len(recs):raise ValueError('Evaluation record count mismatch')
            results[split]={'count':count,**matrix_metrics(cm.matrix)}
        if not np.array_equal(paired.sum(1),np.asarray(results['valadd']['confusion']).sum(1)):
            raise ValueError('Clean/degraded ground truth mismatch')
        results['paired_clean']={'count':len(added),**matrix_metrics(paired)}
        support=paired.sum(1)>0
        results['paired_drop']=float(np.asarray(results['paired_clean']['per_class_iou'])[support].mean()
                                    -np.asarray(results['valadd']['per_class_iou'])[support].mean())
        if config['diagnostics'].get('val_limit') is None and len(results['val']['gt_present_classes'])!=8:
            raise ValueError('Main validation must contain all eight classes')
        results['seconds']=time.monotonic()-started
        return results
    finally:restore_rng(rng)


def write_evaluation(output,epoch,results,model):
    folder=output/'validation';folder.mkdir(exist_ok=True)
    write_json(folder/f'epoch_{epoch:03d}.json',results)
    write_json(folder/f'epoch_{epoch:03d}_fft.json',model.spectral.diagnostics())
    for split in ('val','valadd','paired_clean'):
        np.savetxt(folder/f'epoch_{epoch:03d}_{split}_confusion.csv',results[split]['confusion'],
                   fmt='%d',delimiter=',',header=','.join(CLASS_NAMES),comments='')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/dino_fft_from25_v2.yaml')
    p.add_argument('--resume',type=Path);p.add_argument('--stop-after-epoch',type=int)
    args=p.parse_args();config=load_config(args.config);t=config['training'];output=Path(t['output_dir'])
    stop=t['max_epochs'] if args.stop_after_epoch is None else args.stop_after_epoch
    if not 1<=stop<=t['max_epochs'] or t['patience']<1:raise ValueError('Invalid epoch or patience')
    if args.resume:
        if args.resume.resolve()!=(output/'last.pth').resolve() or not args.resume.is_file():
            raise ValueError('Resume requires this experiment last.pth')
    elif output.exists() and any(output.iterdir()):raise FileExistsError(output)
    output.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(output/'.training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seed_all(config['seed']);torch.set_num_threads(4)
    train,val,added=prepare_data(config);signature=signature_for(config)
    model=build_model(config).cuda();criterion=build_criterion(config,train).cuda()
    optimizer=make_optimizer(model,config);steps=math.ceil(len(train)/t['target_effective_batch'])
    scheduler=PolynomialWarmupScheduler(optimizer,total_steps=steps*t['max_epochs'],warmup_steps=steps*t['warmup_epochs'],
        warmup_start_factor=t['warmup_start_factor'],power=t['poly_power'],min_learning_rate=t['min_learning_rate'])
    epoch=0;step=0;best=-math.inf;best_epoch=0;bad=0
    if args.resume:
        ck=restore_checkpoint(args.resume,model,signature=signature,optimizer=optimizer,scheduler=scheduler)
        epoch=ck['epoch'];step=ck['global_step'];best=ck['best_miou'];best_epoch=ck['best_epoch'];bad=ck['bad_epochs']
        rows=list(csv.DictReader((output/'epoch_metrics.csv').open())) if (output/'epoch_metrics.csv').exists() else []
        if len(rows)==epoch-1 and ck.get('metrics_row'):
            append_metrics_atomic(output/'epoch_metrics.csv',ck['metrics_row']);rows.append(ck['metrics_row'])
        if len(rows)!=epoch:raise ValueError('Checkpoint/metrics mismatch')
        del ck
    else:
        initialization=load_source(config,model)
        (output/'resolved_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        source_snapshot(output)
        write_json(output/'run_manifest.json',{'signature':signature,'initialization':initialization,
            'parameter_counts':parameter_report(model),'training_records':train,'validation_records':val,
            'valadd_records':added,'training_counts':dict(Counter(r[2] for r in train)),
            'expected_source_weight':criterion.expected_source_weight,'steps_per_epoch':steps,
            'optimizer_groups':[{'name':g['group_name'],'base_lr':lr,'weight_decay':g['weight_decay']}
                                for g,lr in zip(optimizer.param_groups,scheduler.base_lrs)]})
        write_json(output/'status.json',{'state':'initial_validation','last_epoch':0})
        initial=evaluate(model,config,val,added);best=initial['val']['miou']
        write_evaluation(output,0,initial,model)
        write_json(output/'initial_validation.json',initial);write_json(output/'best_metrics.json',initial)
        save_checkpoint(output/'best.pth',model,config=config,signature=signature,epoch=0,global_step=0,
            best_miou=best,best_epoch=0,bad_epochs=0)
        save_checkpoint(output/'last.pth',model,config=config,signature=signature,epoch=0,global_step=0,
            best_miou=best,best_epoch=0,bad_epochs=0,optimizer=optimizer,scheduler=scheduler)
        log('initial_validation',val_miou=best,valadd_miou=initial['valadd']['miou'],source_epoch=25)
    if stop<=epoch:raise ValueError('Requested epochs already completed')
    log('finetune_start',next_epoch=epoch+1,max_epochs=t['max_epochs'],patience=t['patience'],
        train=len(train),val=len(val),valadd=len(added),base_lrs=scheduler.base_lrs)
    train_set=AICDataset(train,image_size=config['data']['image_size'],augmentation=config['augmentation'])
    try:
        while epoch<stop and bad<t['patience']:
            active=epoch+1
            write_json(output/'status.json',{'state':'running','active_epoch':active,'last_epoch':epoch,
                'best_epoch':best_epoch,'best_miou':best,'bad_epochs':bad})
            loader=make_loader(train_set,batch_size=t['physical_batch_size'],workers=t['num_workers'],
                seed=config['seed']+active,shuffle=True)
            tr=run_epoch(model,loader,criterion,torch.device('cuda'),config=config,epoch=active,
                optimizer=optimizer,scheduler=scheduler,global_step=step)
            va=evaluate(model,config,val,added)
            best,best_epoch,bad,improved=selection(va['val']['miou'],best,best_epoch,bad,active)
            step=tr['global_step']
            row={'epoch':active,'global_step':step,'trainloss':tr['loss_total'],'miou':va['val']['miou'],
                'valadd_miou':va['valadd']['miou'],'paired_clean_miou':va['paired_clean']['miou'],
                'paired_drop':va['paired_drop'],'best_miou':best,'best_epoch':best_epoch,'bad_epochs':bad,
                'original_count':tr['source_counts'].get('original',0),'trainadd_count':tr['source_counts'].get('trainadd',0),
                'fft_gate':float(model.spectral.gate_logit.detach().tanh()),
                'train_seconds':tr['seconds'],'val_seconds':va['seconds'],'peak_memory_gib':tr['peak_memory_gib']}
            for group,lr in zip(optimizer.param_groups,scheduler.get_last_lr()):row['lr_'+group['group_name']]=lr
            for key in ('loss_ce','loss_mask','loss_dice','loss_aux'):row[key]=tr[key]
            for split in ('val','valadd'):
                for i,name in enumerate(CLASS_NAMES):row[f'{split}_{name.lower()}_iou']=va[split]['per_class_iou'][i]
            write_evaluation(output,active,va,model)
            if improved:
                save_checkpoint(output/'best.pth',model,config=config,signature=signature,epoch=active,
                    global_step=step,best_miou=best,best_epoch=best_epoch,bad_epochs=bad)
                write_json(output/'best_metrics.json',va)
            save_checkpoint(output/'last.pth',model,config=config,signature=signature,epoch=active,
                global_step=step,best_miou=best,best_epoch=best_epoch,bad_epochs=bad,
                optimizer=optimizer,scheduler=scheduler,metrics_row=row)
            epoch=active
            append_metrics_atomic(output/'epoch_metrics.csv',row)
            log('epoch_complete',**row)
    except KeyboardInterrupt:
        write_json(output/'status.json',{'state':'paused','last_epoch':epoch,'resume':'last complete epoch'})
        log('paused',last_epoch=epoch);return
    state='early_stopped' if bad>=t['patience'] else ('complete' if epoch==t['max_epochs'] else 'paused')
    write_json(output/'status.json',{'state':state,'last_epoch':epoch,'best_epoch':best_epoch,
        'best_miou':best,'bad_epochs':bad,'global_step':step})
    log(state,last_epoch=epoch,best_epoch=best_epoch,best_miou=best)


if __name__=='__main__':main()
