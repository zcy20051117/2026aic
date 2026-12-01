"""One fresh-checkpoint real LoRA forward/loss/backward/AdamW validation."""
import json, os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3_lora_v1.lora import inject_lora
from sam3_lora_v1.loss import OfficialMaskedSemanticCriterion
from sam3_lora_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_lora_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_lora_v1.training import build_optimizer, configure_trainability, parameter_census

ROOT=Path('/root/autodl-tmp/aic'); CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt'; OUT=ROOT/'code2/lora_v1/outputs/sam3_lora_v1/preflight'
def sample():
    name=next(x.strip() for x in open(ROOT/'splits/v1/train.txt') if x.strip())
    image=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
    gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True)); return image,gt,name
def main():
    OUT.mkdir(parents=True,exist_ok=True); os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 is required')
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    patched=install_trainable_vit_mlp(model); targets=inject_lora(model); configure_trainability(model); opt=build_optimizer(model)
    batch=move_aic_batch_to_device(collate_aic_semantic_samples([sample()]),'cuda')
    criterion=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
       out=model(batch['aic'])[0]; losses=criterion(out,backconvert_aic_target(model,batch['aic'].find_targets[0]))
    losses['core_loss'].backward(); torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params']+opt.param_groups[1]['params']+opt.param_groups[2]['params'],.1); opt.step(); torch.cuda.synchronize()
    checks={'vision_base_grad_none':0,'vision_base_grad_present':0,'lora_grad_none':0,'lora_grad_present':0,'text_grad_present':0,'task_grad_present':0}
    for n,p in model.named_parameters():
       if n.startswith('backbone.vision_backbone.trunk.') and not (n.endswith('.lora_a') or n.endswith('.lora_b')): checks['vision_base_grad_none' if p.grad is None else 'vision_base_grad_present']+=1
       elif n.endswith('.lora_a') or n.endswith('.lora_b'): checks['lora_grad_none' if p.grad is None else 'lora_grad_present']+=1
       elif n.startswith('backbone.language_backbone.'):
          checks['text_grad_present'] += int(p.grad is not None)
       elif p.requires_grad: checks['task_grad_present'] += int(p.grad is not None)
    result={'pass':checks['vision_base_grad_present']==0 and checks['lora_grad_present']>0 and checks['text_grad_present']==0 and checks['task_grad_present']>0,'loss':float(losses['core_loss'].detach().cpu()),'semantic_shape':list(out['semantic_seg'].shape),'patched_vit_mlp_count':patched,'lora_targets':[t.__dict__ for t in targets],'parameter_census':parameter_census(model),'gradient_checks':checks,'peak_allocated_vram':torch.cuda.max_memory_allocated(),'peak_reserved_vram':torch.cuda.max_memory_reserved()}
    (OUT/'lora_real_step_preflight.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    (OUT/'LORA_REAL_STEP_PREFLIGHT.md').write_text('# LoRA real-step preflight\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n',encoding='utf8')
    print(json.dumps(result),flush=True)
    opt.zero_grad(set_to_none=True)
    if not result['pass']: raise RuntimeError('LoRA preflight gradient policy failed')
if __name__=='__main__': main()
