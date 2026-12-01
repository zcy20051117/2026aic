"""SAM3 LoRA v1 formal training: 40 epochs max, Fold0 validation, resumable."""
import argparse,csv,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from sam3.model_builder import build_sam3_image_model
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler
from sam3_lora_v1.evaluator import AICMetricsAccumulator,scores_to_official_ids
from sam3_lora_v1.lora import inject_lora
from sam3_lora_v1.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v1.official_adapter import backconvert_aic_target,collate_aic_semantic_samples,move_aic_batch_to_device
from sam3_lora_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v1.training import build_optimizer,configure_trainability
ROOT=Path('/root/autodl-tmp/aic');CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt';OUT=ROOT/'code2/lora_v1/outputs/sam3_lora_v1'
def load(name):
 im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
 gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True));return im,gt,name
def evaluate(model,names,epoch):
 model.eval();m=AICMetricsAccumulator();t=time.time()
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  for name in tqdm(names,desc=f'Epoch {epoch:02d} validation',unit='image',mininterval=5):
   raw=[load(name)];b=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda');o=model(b['aic'])[0];s=o['semantic_seg'].squeeze(1).reshape(1,8,*o['semantic_seg'].shape[-2:]);m.update(scores_to_official_ids(s[0],(1024,1024)).cpu(),raw[0][1])
 return m.summary(),time.time()-t
def main():
 p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');a=p.parse_args();os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1');random.seed(42);np.random.seed(42);torch.manual_seed(42)
 train=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()];val=[x.strip() for x in open(ROOT/'splits/v1/val.txt') if x.strip()]
 if len(train)!=5597 or len(val)!=1399 or set(train)&set(val):raise RuntimeError('fixed Fold1-4/Fold0 split contract failed')
 for d in (OUT/'weights',OUT/'checkpoints',OUT/'logs'):d.mkdir(parents=True,exist_ok=True)
 import sam3.model.decoder as dm
 def no_ckpt(module):
  def call(*args,**kwargs):kwargs.pop('act_ckpt_enable',None);kwargs.pop('use_reentrant',None);return module(*args,**kwargs)
  return call
 model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False);patched=install_trainable_vit_mlp(model);inject_lora(model);configure_trainability(model);model.backbone.vision_backbone.trunk.use_act_checkpoint=False;model.segmentation_head.act_ckpt=False;dm.activation_ckpt_wrapper=no_ckpt
 crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda();opt=build_optimizer(model);total=((len(train)+3)//4)*40;sched=[InverseSquareRootParamScheduler(base_lr=g['lr'],timescale=20,warmup_steps=20,cooldown_steps=20) for g in opt.param_groups];start=1;step=0;best=-1.;stale=0;hist=[];last=OUT/'checkpoints/last.pt'
 if a.resume:
  state=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start=state['epoch']+1;step=state['global_step'];best=state['best_miou'];stale=state['stale'];hist=state['history']
 for epoch in range(start,41):
  model.train();order=list(train);random.Random(42+epoch).shuffle(order);opt.zero_grad(set_to_none=True);losses=[];t=time.time()
  for j,name in enumerate(tqdm(order,desc=f'Epoch {epoch:02d} training',unit='image',mininterval=5),1):
   b=move_aic_batch_to_device(collate_aic_semantic_samples([load(name)]),'cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):o=model(b['aic'])[0];loss=crit(o,backconvert_aic_target(model,b['aic'].find_targets[0]));(loss['core_loss']/4).backward()
   losses.append(float(loss['core_loss'].detach().cpu()))
   if j%4==0 or j==len(order):
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],.1);step+=1
    for g,s in zip(opt.param_groups,sched):g['lr']=s(step=step,where=step/total)
    opt.step();opt.zero_grad(set_to_none=True)
   if j%25==0:(OUT/'logs/progress.json').write_text(json.dumps({'phase':'training','epoch':epoch,'completed':j,'total':len(order),'global_step':step}),encoding='utf8')
  metric,vs=evaluate(model,val,epoch);miou=metric['miou'];improved=miou>best+1e-4;best=miou if improved else best;stale=0 if improved else stale+1
  row={'epoch':epoch,'train_total_loss':sum(losses)/len(losses),'val_miou':miou,'pixel_accuracy':metric['pixel_accuracy'],'train_seconds':time.time()-t-vs,'val_seconds':vs,'best_miou':best,'patience_counter':stale,'learning_rates':[g['lr'] for g in opt.param_groups]};hist.append(row)
  if improved:torch.save({'trainable_state':{n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},'epoch':epoch,'miou':miou,'patched_vit_mlp_count':patched},OUT/'weights/best_adapter_task.pt')
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'global_step':step,'best_miou':best,'stale':stale,'history':hist},last)
  with open(OUT/'logs/train_history.csv','w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(hist)
  print(json.dumps(row),flush=True)
  if stale>=8:break
if __name__=='__main__':main()
