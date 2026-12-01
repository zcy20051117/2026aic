"""Full-parameter memorization with evaluation only at configured epochs."""
import argparse,fcntl,gc,json,math,os,signal,time
from pathlib import Path
import numpy as np
import torch
from common import *

def train_epoch(model,c,selected,opt,sch,scaler,criterion,device,epoch,step,verify_gradients=False):
    model.train();t=c['training'];acc=t['gradient_accumulation_steps']
    assert all(p.requires_grad for p in model.parameters())
    assert model.dino_adapter.backbone.training
    if t['batchnorm_mode']=='fixed_running_stats':
        for m in model.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
    elif t['batchnorm_mode']!='train_running_stats':raise ValueError('Unknown BatchNorm policy')
    batches=loader(c,selected,True,epoch);opt.zero_grad(set_to_none=True)
    start=time.perf_counter();totals={};count=0;visited=[];gradient_report=None
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    for i,b in enumerate(batches):
        images=b['image'].to(device);truth=b['semantic'].to(device);n=len(b['filename'])
        with amp(c,device):output=model(images)
        with torch.autocast(device.type,enabled=False):
            losses=criterion(output,targets_from_semantic(truth),b['source'],training=True)
        loss=losses['loss_total']
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        start_sample=(i//acc)*acc*t['batch_size'];window=min(acc*t['batch_size'],len(selected)-start_sample)
        scaler.scale(loss*n/window).backward()
        if verify_gradients and gradient_report is None:
            gradient_report={}
            for prefix in ('dino_adapter.backbone.blocks.0.','dino_adapter.backbone.blocks.23.','dino_adapter.spm.','decoder.'):
                values=[p.grad.detach().float().norm().item() for name,p in model.named_parameters() if name.startswith(prefix) and p.grad is not None]
                gradient_report[prefix]={'gradient_tensors':len(values),'gradient_norm_sum':sum(values)}
                assert values and sum(values)>0,prefix
            gradient_report['parameters_without_gradient']=[name for name,p in model.named_parameters() if p.grad is None]
        if (i+1)%acc==0 or i+1==len(batches):
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip_norm'],error_if_nonfinite=True)
            before=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=before:sch.step();step+=1
            opt.zero_grad(set_to_none=True)
        for k in ('loss_total','loss_ce','loss_mask','loss_dice','loss_aux'):totals[k]=totals.get(k,0)+float(losses[k].detach())*n
        count+=n;visited.extend(b['filename'])
        if (i+1)%acc==0 and (step==1 or step%t['log_every_steps']==0):
            progress={'event':'train_step','epoch':epoch,'global_step':step,'images':count,'total_images':len(selected),
                'loss':totals['loss_total']/count,'lr':sch.get_last_lr(),'seconds':time.perf_counter()-start}
            print(json.dumps(progress),flush=True)
            if not verify_gradients:write_json(ROOT/'reports/progress.json',progress)
        del output,losses,loss,images,truth
    assert len(visited)==len(selected) and sorted(visited)==sorted(selected)
    if device.type=='cuda':torch.cuda.synchronize()
    result={'epoch':epoch,'samples':count,'global_step':step,'seconds':time.perf_counter()-start,'learning_rates':sch.get_last_lr(),
        'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else 0,
        'reserved_memory_gib':torch.cuda.max_memory_reserved()/2**30 if device.type=='cuda' else 0,
        **{k:v/count for k,v in totals.items()}}
    if gradient_report:result['gradient_check']=gradient_report
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--resume',type=Path);a=p.parse_args()
    c=load_config(a.config);device=torch.device(c['training']['device']);torch.set_num_threads(4);seed_all(c['seed'])
    lock=(ROOT/'weights/.training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not a.resume and (ROOT/'weights/last.pth').exists():raise FileExistsError('Use --resume; refusing to overwrite experiment')
    if a.resume and a.resume.resolve()!=(ROOT/'weights/last.pth').resolve():raise ValueError('Resume must use this experiment last.pth')
    selected=names();assert len(selected)==3594
    model,load_report=build(c,initial=not bool(a.resume));model.to(device)
    criterion=build_criterion(c,records(c,selected)).to(device)
    opt,sch,scaler=setup_optim(c,model,math.ceil(len(selected)/(c['training']['batch_size']*c['training']['gradient_accumulation_steps'])))
    history=[];start=1;step=0;best={'miou':-1.,'epoch':None,'sample_count':None,'scope':'training_subset'}
    if a.resume:
        state=restore(a.resume,model,c,opt,sch,scaler);start=state['epoch']+1;step=state['global_step'];best=state['best'];history=state['history'];del state;gc.collect()
    else:
        write_json(ROOT/'reports/weight_loading.json',load_report)
        write_json(ROOT/'reports/source_hashes.json',{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py')})
    max_epochs=c['training']['max_epochs']
    stop_reason=None
    for epoch in range(start,max_epochs+1):
        epoch_start=time.perf_counter()
        write_json(ROOT/'reports/status.json',{'state':'training','epoch':epoch,'last_completed_epoch':epoch-1,'pid':os.getpid(),'max_epochs':max_epochs})
        training=train_epoch(model,c,selected,opt,sch,scaler,criterion,device,epoch,step);step=training['global_step']
        item={'epoch':epoch,'training':training,'validation':None};improved=False
        label=c['evaluation']['schedule'].get(epoch)
        if label:
            write_json(ROOT/'reports/status.json',{'state':'sample_evaluation','epoch':epoch,'subset':label,'pid':os.getpid()})
            rng=capture_rng()
            metrics=evaluate(model,c,names(label),device,ROOT/f'validation/epoch_{epoch:03d}',epoch=epoch,scope='training_subset_'+label)
            restore_rng(rng)
            item['validation']={k:v for k,v in metrics.items() if k not in ('sample_names','confusion_matrix')}
            if metrics['miou']>best['miou']:
                improved=True;best={'miou':metrics['miou'],'epoch':epoch,'sample_count':metrics['sample_count'],'scope':metrics['scope']}
            threshold=c['training'].get('stop_on_val_miou')
            if threshold is not None and metrics['miou']>=threshold:
                full_metrics=evaluate(model,c,names(),device,ROOT/f'validation/full_threshold_epoch_{epoch:03d}',epoch=epoch,scope='full_training_set_threshold_check')
                item['full_threshold_validation']={k:v for k,v in full_metrics.items() if k not in ('sample_names','confusion_matrix')}
                if full_metrics['miou']>=threshold:
                    stop_reason={'epoch':epoch,'threshold':threshold,'miou':metrics['miou'],'full_miou':full_metrics['miou'],'subset':label}
        history.append(item)
        save_start=time.perf_counter();save(ROOT/'weights/last.pth',model,opt,sch,scaler,c,epoch,step,best,history)
        if improved:
            link_snapshot(ROOT/'weights/last.pth',ROOT/'weights/best.pth');write_json(ROOT/'reports/best_selection.json',best)
        if epoch%c['training']['checkpoint_every']==0:link_snapshot(ROOT/'weights/last.pth',ROOT/f'weights/checkpoint_epoch_{epoch:03d}.pth')
        write_json(ROOT/f'reports/epoch_{epoch:03d}.json',{**item,'checkpoint_seconds':time.perf_counter()-save_start,'total_epoch_seconds':time.perf_counter()-epoch_start})
        write_json(ROOT/'reports/history.json',history)
        print(json.dumps(json_safe({'event':'epoch_complete',**item,'best':best})),flush=True)
        if stop_reason:
            write_json(ROOT/'reports/status.json',{'state':'training_stopped_on_validation_threshold','epochs':epoch,'best':best,**stop_reason})
            return
    write_json(ROOT/'reports/status.json',{'state':'training_complete_pending_full_inference','epochs':max_epochs,'best':best})

if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_json(ROOT/'reports/failure.json',{'error':repr(e),'time':time.time(),'last_checkpoint':str(ROOT/'weights/last.pth')})
        raise
