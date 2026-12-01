"""Mandatory LoRA Overfit32 gate. No formal-training weights are written."""
import csv,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler
from sam3_lora_v1.evaluator import AICMetricsAccumulator,scores_to_official_ids
from sam3_lora_v1.lora import inject_lora
from sam3_lora_v1.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v1.official_adapter import backconvert_aic_target,collate_aic_semantic_samples,move_aic_batch_to_device
from sam3_lora_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v1.training import build_optimizer,configure_trainability
ROOT=Path('/root/autodl-tmp/aic');CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt';OUT=ROOT/'code2/lora_v1/outputs/sam3_lora_v1/preflight/overfit32_batch1_accum4'
def load(name):
 im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
 gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True));return im,gt,name
def main():
 OUT.mkdir(parents=True,exist_ok=True);os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1');random.seed(42);np.random.seed(42);torch.manual_seed(42)
 import sam3.model.decoder as decoder_module
 def no_checkpoint_wrapper(module):
  def call(*args,**kwargs):
   kwargs.pop('act_ckpt_enable',None);kwargs.pop('use_reentrant',None);return module(*args,**kwargs)
  return call
 names=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()][:32]
 model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False);patched=install_trainable_vit_mlp(model);inject_lora(model);configure_trainability(model);model.backbone.vision_backbone.trunk.use_act_checkpoint=False;model.segmentation_head.act_ckpt=False;decoder_module.activation_ckpt_wrapper=no_checkpoint_wrapper
 crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda();opt=build_optimizer(model);sched=[InverseSquareRootParamScheduler(base_lr=g['lr'],timescale=20,warmup_steps=20,cooldown_steps=20) for g in opt.param_groups];hist=[];step=0
 for epoch in range(1,21):
  model.train();opt.zero_grad(set_to_none=True);losses=[];met=AICMetricsAccumulator();t=time.time()
  for i,name in enumerate(names,1):
   raw=[load(name)];batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda')
   with torch.autocast('cuda',dtype=torch.bfloat16):out=model(batch['aic'])[0];loss=crit(out,backconvert_aic_target(model,batch['aic'].find_targets[0]));(loss['core_loss']/4).backward()
   losses.append(float(loss['core_loss'].detach().cpu()));scores=out['semantic_seg'].detach().squeeze(1).reshape(1,8,*out['semantic_seg'].shape[-2:]);met.update(scores_to_official_ids(scores[0],(1024,1024)).cpu(),raw[0][1])
   if i%4==0:
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],.1);step+=1
    for g,s in zip(opt.param_groups,sched):g['lr']=s(step=step,where=step/(20*8))
    opt.step();opt.zero_grad(set_to_none=True)
  row={'epoch':epoch,'train_total_loss':sum(losses)/len(losses),'train_miou':met.summary()['miou'],'pixel_accuracy':met.summary()['pixel_accuracy'],'seconds':time.time()-t};hist.append(row);(OUT/'history.json').write_text(json.dumps(hist,indent=2),encoding='utf8');print(json.dumps(row),flush=True)
 with open(OUT/'history.csv','w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=hist[0]);w.writeheader();w.writerows(hist)
 first=float(np.median([x['train_total_loss'] for x in hist[:4]]));last=float(np.median([x['train_total_loss'] for x in hist[-4:]]));summary={'patched_vit_mlp_count':patched,'first_20pct_loss_median':first,'last_20pct_loss_median':last,'pass_loss_trend':last<first,'first_miou':hist[0]['train_miou'],'last_miou':hist[-1]['train_miou'],'pass_miou_trend':hist[-1]['train_miou']>hist[0]['train_miou']};summary['pass']=summary['pass_loss_trend'] and summary['pass_miou_trend'];(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary),flush=True)
 if not summary['pass']:raise RuntimeError('Overfit32 gate failed')
if __name__=='__main__':main()
