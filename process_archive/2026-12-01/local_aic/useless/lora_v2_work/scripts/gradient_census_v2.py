"""One real V2 train update: prove gradients exist only on adapters."""
import csv,json,os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3_lora_v2.frozen_backbone import install_no_grad_vision_trunk
from sam3_lora_v2.injection import freeze_base_parameters,inject_seven_module_lora,iter_adapter_parameters
from sam3_lora_v2.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v2.official_adapter import backconvert_aic_target,collate_aic_semantic_samples,move_aic_batch_to_device
from sam3_lora_v2.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v2.training import build_adapter_optimizer
from sam3_lora_v2.adapters import LinearLoRA,ConvLoRA,iter_attention_adapter_parameters
ROOT=Path('/root/autodl-tmp/aic');OUT=ROOT/'code2/lora_v2/outputs/sam3_lora_v2/preflight';CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt';MAP=OUT/'non_backbone_module_map.csv'
def sample():
 name=next(x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip());im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255;gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True));return im,gt,name
def main():
 OUT.mkdir(parents=True,exist_ok=True);status=OUT/'gradient_census_status.json';status.write_text(json.dumps({'phase':'starting'},indent=2),encoding='utf8');os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA BF16 required')
 model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False);install_trainable_vit_mlp(model);inject_seven_module_lora(model,list(csv.DictReader(MAP.open())));freeze_base_parameters(model);install_no_grad_vision_trunk(model);opt=build_adapter_optimizer(model);batch=move_aic_batch_to_device(collate_aic_semantic_samples([sample()]),'cuda');crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.}).cuda()
 model.train();install_no_grad_vision_trunk(model)
 with torch.autocast('cuda',dtype=torch.bfloat16):out=model(batch['aic'])[0];loss=crit(out,backconvert_aic_target(model,batch['aic'].find_targets[0]))
 loss['core_loss'].backward();adapters=list(iter_adapter_parameters(model));torch.nn.utils.clip_grad_norm_(adapters,.1);opt.step()
 adapter_ids={id(p) for p in adapters};base_grad=sum(1 for p in model.parameters() if id(p) not in adapter_ids and p.grad is not None);groups={};adapter_group={}
 for module in model.modules():
  if isinstance(module,LinearLoRA):
   adapter_group[id(module.lora_a)]=module.lora_major_module;adapter_group[id(module.lora_b)]=module.lora_major_module
  elif isinstance(module,ConvLoRA):
   adapter_group[id(module.lora_a.weight)]=module.lora_major_module;adapter_group[id(module.lora_b.weight)]=module.lora_major_module
  elif getattr(module,'_sam3_lora_v2_qkv_injected',False):
   for parameter in iter_attention_adapter_parameters(module):adapter_group[id(parameter)]=module.lora_major_module
 grad_none_names=[]
 for name,p in model.named_parameters():
  if id(p) not in adapter_ids:continue
  group=adapter_group.get(id(p),'unclassified')
  row=groups.setdefault(group,{'total':0,'grad_non_none':0,'nonzero_grad':0,'nan_inf':0});row['total']+=1;row['grad_non_none']+=int(p.grad is not None);row['nonzero_grad']+=int(p.grad is not None and bool(torch.count_nonzero(p.grad)));row['nan_inf']+=int(p.grad is not None and not bool(torch.isfinite(p.grad).all()))
  if p.grad is None:grad_none_names.append(name)
 report={'phase':'complete','loss':float(loss['core_loss'].detach().cpu()),'base_grad_parameter_count':base_grad,'adapter_count':len(adapters),'adapter_grad_non_none':sum(p.grad is not None for p in adapters),'groups':groups,'grad_none_names':grad_none_names};report['gate_passed']=report['base_grad_parameter_count']==0 and report['adapter_grad_non_none']==len(adapters) and all(v['nan_inf']==0 for v in groups.values());(OUT/'gradient_census.json').write_text(json.dumps(report,indent=2),encoding='utf8');status.write_text(json.dumps(report,indent=2),encoding='utf8')
 if not report['gate_passed']:raise RuntimeError('gradient census gate failed')
if __name__=='__main__':main()
