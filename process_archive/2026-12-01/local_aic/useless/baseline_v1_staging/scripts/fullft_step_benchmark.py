"""A-D full-FT step benchmark. Never reads or writes formal checkpoints."""
import json, os, statistics, subprocess, threading, time
from pathlib import Path
import numpy as np
import torch
from sam3.model_builder import build_sam3_image_model
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp
from overfit32 import optimizer, sample

ROOT=Path('/root/autodl-tmp/aic'); OUT=ROOT/'code2/baseline_v1/outputs/sam3_full_ft_baseline_v1/preflight/fullft_step_benchmark'; CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt'
CONFIGS=[('A',1,4,True,True,True),('B',1,4,True,False,True),('C',1,4,True,False,False),('D',2,2,True,True,True)]
class GPUSampler:
 def __init__(self): self.values=[]; self.stop=False; self.thread=threading.Thread(target=self.run,daemon=True)
 def run(self):
  while not self.stop:
   try: self.values.append(float(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]))
   except Exception: pass
   time.sleep(.5)
 def __enter__(self): self.thread.start(); return self
 def __exit__(self,*_): self.stop=True; self.thread.join(timeout=2)
def no_checkpoint_wrapper(module):
 def call(*args,**kwargs):
  kwargs.pop('act_ckpt_enable',None); kwargs.pop('use_reentrant',None); return module(*args,**kwargs)
 return call
def configure(model,vision_cp,decoder_cp,pixel_cp):
 import sam3.model.decoder as decoder_module
 from sam3.model.act_ckpt_utils import activation_ckpt_wrapper
 model.backbone.vision_backbone.trunk.use_act_checkpoint=vision_cp
 model.segmentation_head.act_ckpt=pixel_cp
 decoder_module.activation_ckpt_wrapper=activation_ckpt_wrapper if decoder_cp else no_checkpoint_wrapper
 return decoder_module,activation_ckpt_wrapper
def one_update(model,crit,opt,names,batch_size,accum,index):
 opt.zero_grad(set_to_none=True); start=time.perf_counter()
 for k in range(accum):
  raw=[sample(names[(index*accum+k)*batch_size+i % len(names)]) for i in range(batch_size)]
  batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda')
  with torch.autocast('cuda',dtype=torch.bfloat16):
   out=model(batch['aic'])[0]; loss=crit(out,backconvert_aic_target(model,batch['aic'].find_targets[0])); (loss['core_loss']/accum).backward()
 torch.nn.utils.clip_grad_norm_(model.parameters(),.1); opt.step(); torch.cuda.synchronize()
 return (time.perf_counter()-start)/(batch_size*accum)
def main():
 os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1'); OUT.mkdir(parents=True,exist_ok=True)
 names=[x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip()]; results=[]
 for tag,bs,acc,vision_cp,decoder_cp,pixel_cp in CONFIGS:
  status=OUT/f'{tag}_status.json'; status.write_text(json.dumps({'config':tag,'phase':'building'}),encoding='utf8'); torch.cuda.empty_cache()
  model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False); patched=install_trainable_vit_mlp(model); decoder_module,original_wrapper=configure(model,vision_cp,decoder_cp,pixel_cp)
  crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda(); opt=optimizer(model)
  record={'config':tag,'batch_size':bs,'accumulation':acc,'vision_cp':vision_cp,'decoder_cp':decoder_cp,'pixel_decoder_cp':pixel_cp,'warmup_updates':10,'measured_updates':50,'patched_vit_mlp_count':patched,'oom':False}
  try:
   for i in range(10): one_update(model,crit,opt,names,bs,acc,i)
   torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); seconds=[]; status.write_text(json.dumps({'config':tag,'phase':'measuring','completed':0,'total':50}),encoding='utf8')
   with GPUSampler() as sampler:
    for i in range(50):
     seconds.append(one_update(model,crit,opt,names,bs,acc,10+i));
     if (i+1)%5==0:
      status.write_text(json.dumps({'config':tag,'phase':'measuring','completed':i+1,'total':50,'recent_sec_per_image':sum(seconds[-5:])/5}),encoding='utf8')
   record.update({'mean_sec_per_image':statistics.mean(seconds),'median_sec_per_image':statistics.median(seconds),'peak_allocated_vram':torch.cuda.max_memory_allocated(),'peak_reserved_vram':torch.cuda.max_memory_reserved(),'gpu_utilization_mean':statistics.mean(sampler.values) if sampler.values else None,'gpu_utilization_median':statistics.median(sampler.values) if sampler.values else None})
  except torch.OutOfMemoryError as exc:
   record.update({'oom':True,'error':str(exc)})
   torch.cuda.empty_cache()
  finally:
   decoder_module.activation_ckpt_wrapper=original_wrapper
   status.write_text(json.dumps({'config':tag,'phase':'complete','result':record},indent=2),encoding='utf8')
   results.append(record); (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf8')
   print(json.dumps(record),flush=True); del model,crit,opt; torch.cuda.empty_cache()
if __name__=='__main__': main()
