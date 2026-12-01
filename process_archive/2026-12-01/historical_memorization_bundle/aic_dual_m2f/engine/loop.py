from __future__ import annotations
from collections import Counter
import math,time,json
import torch
from torch.utils.data import DataLoader
from ..data.dataset import targets_from_semantic
from ..metrics.confusion import ConfusionMatrix8
from ..models.postprocess import semantic_scores
from ..runtime import seed_worker

def make_loader(dataset,*,batch_size,workers,seed,shuffle):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,drop_last=False,num_workers=workers,
        pin_memory=torch.cuda.is_available(),persistent_workers=False,worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed))

def accumulation_window_samples(index,batch_size,accumulation_steps,total_samples):
    start=(index//accumulation_steps)*accumulation_steps*batch_size
    return min(start+accumulation_steps*batch_size,total_samples)-start

def run_epoch(model,loader,criterion,device,*,config,epoch,optimizer=None,scheduler=None,global_step=0):
    training=optimizer is not None
    model.train(training);model.assert_frozen()
    t=config['training'];v=config['validation']
    accumulation=t['target_effective_batch']//t['physical_batch_size'] if training else 1
    bf16=bool(t['bf16'] and device.type=='cuda')
    if bf16 and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported on this GPU')
    if training:optimizer.zero_grad(set_to_none=True)
    totals=Counter();source_counts=Counter();source_totals=Counter();count=0;gradient_norm=None
    cm=ConfusionMatrix8() if not training else None
    started=time.perf_counter()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for index,batch in enumerate(loader):
        images=batch['image'].to(device,non_blocking=True)
        semantic=batch['semantic'].to(device,non_blocking=True)
        targets=targets_from_semantic(semantic)
        sources=list(batch['source']);n=len(sources)
        generator=None if training else torch.Generator(device=device).manual_seed(int(v['loss_seed'])+index)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=bf16):outputs=model(images)
            # Hungarian costs and sampled losses are evaluated in float32.
            with torch.autocast(device_type=device.type,enabled=False):
                losses=criterion(outputs,targets,sources,training=training,generator=generator)
            loss=losses['loss_total']
            if not torch.isfinite(loss):raise FloatingPointError(f'Non-finite loss at epoch {epoch}, batch {index}')
            if training:
                window=accumulation_window_samples(index,loader.batch_size,accumulation,len(loader.dataset))
                (loss*n/window).backward()
                if (index+1)%accumulation==0 or index+1==len(loader):
                    gradient_norm=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                        t['gradient_clip_norm'],error_if_nonfinite=True))
                    optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);global_step+=1
            else:
                scores=semantic_scores(outputs['pred_logits'],outputs['pred_masks'],output_size=tuple(semantic.shape[-2:]),query_chunk=v['query_chunk'])
                predictions=scores.argmax(1).cpu().numpy()
                truths=semantic.cpu().numpy()
                for truth,prediction in zip(truths,predictions):cm.update(truth,prediction)
                del scores
        for key in ['loss_total','loss_ce','loss_mask','loss_dice','loss_aux']:totals[key]+=float(losses[key].detach())*n
        for source,raw_loss in zip(sources,losses['per_image_total'].cpu().tolist()):
            source_counts[source]+=1;source_totals[source]+=raw_loss
        count+=n
        if training and ((index+1)%accumulation==0 or index+1==len(loader)) and global_step%t['log_every_steps']==0:
            print(json.dumps({'event':'train_step','epoch':epoch,'step':global_step,'samples':count,
                'loss':totals['loss_total']/count,'lr':scheduler.get_last_lr()[0],
                'gradient_norm':gradient_norm,'seconds':round(time.perf_counter()-started,2)}),flush=True)
        del outputs,losses,loss,targets,images,semantic
    model.assert_frozen()
    if count!=len(loader.dataset):raise RuntimeError('Epoch did not visit each configured record exactly once')
    result={k:value/count for k,value in totals.items()}
    result.update(samples=count,seconds=time.perf_counter()-started,global_step=global_step,
        source_counts=dict(source_counts),source_raw_loss={s:source_totals[s]/n for s,n in source_counts.items()},
        peak_memory_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0.)
    if cm is not None:
        partial=config.get('diagnostics',{}).get('val_limit') is not None
        result.update(cm.compute(require_all_classes=not partial));result['confusion']=cm.matrix.tolist()
    return result
