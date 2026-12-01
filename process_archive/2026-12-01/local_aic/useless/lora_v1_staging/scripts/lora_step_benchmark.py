"""Required real LoRA train-step benchmark; never saves model weights."""
import json, os, statistics, subprocess, threading, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.train.optim.schedulers import InverseSquareRootParamScheduler
from sam3_lora_v1.lora import inject_lora
from sam3_lora_v1.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_lora_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v1.training import build_optimizer, configure_trainability
ROOT=Path('/root/autodl-tmp/aic'); CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt'; OUT=ROOT/'code2/lora_v1/outputs/sam3_lora_v1/preflight/lora_step_benchmark'
CONFIGS=[('A',4,1),('B',2,2),('C',1,4)]; FULLFT=.972931
def load(name):
 im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
 gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True)); return im,gt,name
class Sampler:
 def __init__(self): self.values=[]; self.stop=False; self.t=threading.Thread(target=self.run,daemon=True)
 def run(self):
  while not self.stop:
   try:self.values.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0]))
   except Exception:pass
   time.sleep(.5)
 def __enter__(self):self.t.start();return self
 def __exit__(self,*_):self.stop=True;self.t.join(2)
def make_model():
 import sam3.model.decoder as decoder_module
 def no_checkpoint_wrapper(module):
  def call(*args,**kwargs):
   kwargs.pop('act_ckpt_enable',None);kwargs.pop('use_reentrant',None);return module(*args,**kwargs)
  return call
 model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False)
 patched=install_trainable_vit_mlp(model); inject_lora(model); configure_trainability(model)
 model.backbone.vision_backbone.trunk.use_act_checkpoint=False; model.segmentation_head.act_ckpt=False; decoder_module.activation_ckpt_wrapper=no_checkpoint_wrapper
 return model,patched
def update(model,crit,opt,sched,names,bs,acc,offset,step):
 opt.zero_grad(set_to_none=True); start=time.perf_counter()
 for micro in range(acc):
  raw=[load(names[(offset+micro*bs+i)%len(names)]) for i in range(bs)]
  batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda')
  with torch.autocast('cuda',dtype=torch.bfloat16):
   out=model(batch['aic'])[0]; loss=crit(out,backconvert_aic_target(model,batch['aic'].find_targets[0])); (loss['core_loss']/acc).backward()
 torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],.1)
 for group,fn in zip(opt.param_groups,sched):group['lr']=fn(step=step,where=step/(40*((5597+3)//4)))
 opt.step(); torch.cuda.synchronize(); return (time.perf_counter()-start)/(bs*acc)
def main():
 OUT.mkdir(parents=True,exist_ok=True); os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1'); names=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()]; results=[]
 for tag,bs,acc in CONFIGS:
  status=OUT/f'{tag}_status.json'; record={'config':tag,'batch_size':bs,'gradient_accumulation':acc,'effective_batch':4,'vision_cp':False,'decoder_cp':False,'pixel_decoder_cp':False,'warmup_optimizer_updates':5,'measured_optimizer_updates':50,'oom':False}; status.write_text(json.dumps({'phase':'building',**record}),encoding='utf8'); torch.cuda.empty_cache()
  try:
   model,patched=make_model(); crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda(); opt=build_optimizer(model); sched=[InverseSquareRootParamScheduler(base_lr=g['lr'],timescale=20,warmup_steps=20,cooldown_steps=20) for g in opt.param_groups]
   for i in range(5): update(model,crit,opt,sched,names,bs,acc,i*4,i+1)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();values=[];status.write_text(json.dumps({'phase':'measuring','completed':0,'total':50,**record}),encoding='utf8')
   with Sampler() as sampler:
    for i in range(50):
     values.append(update(model,crit,opt,sched,names,bs,acc,(5+i)*4,i+6))
     if (i+1)%5==0: status.write_text(json.dumps({'phase':'measuring','completed':i+1,'total':50,'recent_sec_per_image':statistics.mean(values[-5:]),**record}),encoding='utf8');print(f'{tag} {i+1}/50 {values[-1]:.4f} sec/image',flush=True)
   record.update({'patched_vit_mlp_count':patched,'mean_sec_per_image':statistics.mean(values),'median_sec_per_image':statistics.median(values),'peak_allocated_vram':torch.cuda.max_memory_allocated(),'peak_reserved_vram':torch.cuda.max_memory_reserved(),'gpu_utilization_mean':statistics.mean(sampler.values) if sampler.values else None,'gpu_utilization_median':statistics.median(sampler.values) if sampler.values else None})
  except torch.OutOfMemoryError as e: record.update({'oom':True,'error':str(e)});torch.cuda.empty_cache()
  finally:
   status.write_text(json.dumps({'phase':'complete','result':record},indent=2),encoding='utf8');results.append(record);(OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf8');print(json.dumps(record),flush=True)
   for x in ('model','crit','opt'): 
    if x in locals():del locals()[x]
   torch.cuda.empty_cache()
 valid=[r for r in results if not r['oom']]
 gate={'fullft_c_mean_sec_per_image':FULLFT,'pass':False}
 if valid:
  best=min(valid,key=lambda r:r['mean_sec_per_image']);gate.update({'selected_config':best['config'],'selected_mean_sec_per_image':best['mean_sec_per_image'],'speedup_fraction':(FULLFT-best['mean_sec_per_image'])/FULLFT});gate['pass']=gate['speedup_fraction']>=.15
 (OUT/'speed_gate.json').write_text(json.dumps(gate,indent=2),encoding='utf8');print(json.dumps(gate),flush=True)
if __name__=='__main__':main()
