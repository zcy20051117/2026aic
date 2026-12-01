"""SAM3 Full-FT Baseline v1: Fold1-4 training with Fold0 early stopping."""
import argparse, csv, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from sam3.model_builder import build_sam3_image_model
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_baseline_v1.evaluator import AICMetricsAccumulator, scores_to_official_ids
from overfit32 import sample, optimizer

ROOT=Path('/root/autodl-tmp/aic'); BASE=ROOT/'code2/baseline_v1'; OUT=BASE/'outputs/sam3_full_ft_baseline_v1'; CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def batches(names,n):
 for i in range(0,len(names),n): yield names[i:i+n]
def write_progress(payload):
 (OUT/'logs/progress.json').write_text(json.dumps(payload,indent=2),encoding='utf8')
def evaluate(model,names,epoch):
 model.eval(); metric=AICMetricsAccumulator(); start=time.time()
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for index,group in enumerate(tqdm(batches(names,1),total=len(names),desc=f'Epoch {epoch:02d} validation',unit='image',file=sys.stdout,dynamic_ncols=False,mininterval=5,disable=False),1):
   raw=[sample(x) for x in group]; batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda'); out=model(batch['aic'])[0]
   scores=out['semantic_seg'].squeeze(1).reshape(1,8,*out['semantic_seg'].shape[-2:])
   metric.update(scores_to_official_ids(scores[0],(1024,1024)).cpu(),raw[0][1])
   if index % 25 == 0: write_progress({'phase':'validation','epoch':epoch,'completed':index,'total':len(names)})
 return metric.summary(),time.time()-start
def main():
 p=argparse.ArgumentParser(); p.add_argument('--resume',action='store_true'); args=p.parse_args()
 os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1'); random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
 train=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()]; val=[x.strip() for x in open(ROOT/'splits/v1/val.txt') if x.strip()]
 if len(train)!=5597 or len(val)!=1399 or set(train)&set(val): raise RuntimeError('fixed split contract failed')
 for d in (OUT/'weights',OUT/'checkpoints',OUT/'logs'): d.mkdir(parents=True,exist_ok=True)
 model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False); patched=install_trainable_vit_mlp(model)
 criterion=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda(); opt=optimizer(model)
 total_steps=((len(train)+3)//4)*40; sched=[InverseSquareRootParamScheduler(base_lr=g['lr'],timescale=20,warmup_steps=20,cooldown_steps=20) for g in opt.param_groups]
 start_epoch=1; global_step=0; best=-float('inf'); stale=0; history=[]; last=OUT/'checkpoints/last.pt'
 if args.resume:
  state=torch.load(last,map_location='cpu',weights_only=False); model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); start_epoch=state['epoch']+1; global_step=state['global_step']; best=state['best_miou']; stale=state['stale']; history=state['history']
 for epoch in range(start_epoch,41):
  model.train(); order=list(train); random.Random(42+epoch).shuffle(order); opt.zero_grad(set_to_none=True); values=[]; t0=time.time(); torch.cuda.reset_peak_memory_stats()
  print(f'FORMAL EPOCH {epoch}/40 START',flush=True); write_progress({'phase':'training','epoch':epoch,'completed':0,'total':len(order)})
  for j,group in enumerate(tqdm(batches(order,1),total=len(order),desc=f'Epoch {epoch:02d} training',unit='image',file=sys.stdout,dynamic_ncols=False,mininterval=5,disable=False),1):
   raw=[sample(x) for x in group]; batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16): out=model(batch['aic'])[0]; loss=criterion(out,backconvert_aic_target(model,batch['aic'].find_targets[0])); scaled=loss['core_loss']/4
   scaled.backward(); values.append({k:float(v.detach().cpu()) for k,v in loss.items() if torch.is_tensor(v) and v.ndim==0})
   if j%4==0 or j==len(order):
    torch.nn.utils.clip_grad_norm_(model.parameters(),.1); global_step+=1; where=global_step/total_steps
    for g,s in zip(opt.param_groups,sched): g['lr']=s(step=global_step,where=where)
    opt.step(); opt.zero_grad(set_to_none=True)
    if j % 25 == 0:
     recent=sum(v['core_loss'] for v in values[-25:])/min(25,len(values)); write_progress({'phase':'training','epoch':epoch,'completed':j,'total':len(order),'recent_loss':recent,'global_step':global_step});
     tqdm.write(f'Epoch {epoch:02d}: {j}/{len(order)} images | recent loss {recent:.4f} | step {global_step}',file=sys.stdout)
  val_summary,val_seconds=evaluate(model,val,epoch); miou=val_summary['miou']; improved=miou>best+1e-4; best=miou if improved else best; stale=0 if improved else stale+1
  row={'epoch':epoch,'train_total_loss':sum(v['core_loss'] for v in values)/len(values),'train_semantic_loss':sum(v['loss_semantic_seg'] for v in values)/len(values),'train_dice_loss':sum(v['loss_semantic_dice'] for v in values)/len(values),'train_presence_loss':sum(v['loss_semantic_presence'] for v in values)/len(values),'val_miou':miou,'pixel_accuracy':val_summary['pixel_accuracy'],'train_seconds':time.time()-t0-val_seconds,'val_seconds':val_seconds,'best_miou':best,'patience_counter':stale,'peak_vram':torch.cuda.max_memory_allocated(),'learning_rates':[g['lr'] for g in opt.param_groups]}; history.append(row)
  if improved: torch.save({'model':model.state_dict(),'epoch':epoch,'miou':miou,'source_checkpoint_sha256':sha(CKPT),'patched_vit_mlp_count':patched},OUT/'weights/best.pt')
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'global_step':global_step,'best_miou':best,'stale':stale,'history':history,'source_checkpoint_sha256':sha(CKPT)},last)
  with open(OUT/'logs/train_history.csv','w',newline='',encoding='utf8') as f: w=csv.DictWriter(f,fieldnames=row.keys()); w.writeheader(); w.writerows(history)
  with open(OUT/'logs/train_history.jsonl','w',encoding='utf8') as f: [f.write(json.dumps(x)+'\n') for x in history]
  print(json.dumps(row),flush=True)
  if stale>=8: break
if __name__=='__main__': main()
