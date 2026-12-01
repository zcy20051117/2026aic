"""Mandatory 32-image full-FT sanity run; outputs stay under baseline_v1."""
import argparse, csv, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3_baseline_v1.loss import OfficialMaskedSemanticCriterion
from sam3_baseline_v1.official_adapter import backconvert_aic_target, collate_aic_semantic_samples, move_aic_batch_to_device
from sam3_baseline_v1.sam3_training_compat import install_trainable_vit_mlp
from sam3_baseline_v1.evaluator import AICMetricsAccumulator, scores_to_official_ids

ROOT=Path('/root/autodl-tmp/aic'); BASE=ROOT/'code2/baseline_v1'; OUT=BASE/'outputs/sam3_full_ft_baseline_v1/preflight/overfit32_batch1_accum4'; CKPT=ROOT/'code2/models/sam3_justin331_main/sam3.pt'
def sample(name):
    im=torch.from_numpy(np.array(Image.open(ROOT/'train/images'/name).convert('RGB'),dtype=np.float32,copy=True)).permute(2,0,1)/255
    gt=torch.from_numpy(np.array(Image.open(ROOT/'train/masks'/name),dtype=np.uint8,copy=True)); return im,gt,name
def optimizer(model):
    norm=set()
    for mn,m in model.named_modules():
        if isinstance(m,torch.nn.LayerNorm): norm.update(f'{mn}.{n}' if mn else n for n,_ in m.named_parameters(recurse=False))
    groups={}
    for n,p in model.named_parameters():
        if n.startswith('backbone.vision_backbone.'):
            lr=2.5e-5
            parts=n.split('.')
            if 'blocks' in parts:
                i=parts.index('blocks')
                if i+1<len(parts) and parts[i+1].isdigit(): lr*=0.9**max(0,31-int(parts[i+1]))
        elif n.startswith('backbone.language_backbone.'): lr=5e-6
        else: lr=8e-5
        wd=0.0 if n.endswith('bias') or n in norm else 0.1
        groups.setdefault((lr,wd),[]).append(p)
    return torch.optim.AdamW([{'params':ps,'lr':lr,'weight_decay':wd} for (lr,wd),ps in groups.items()])
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--batch-size',type=int,choices=(1,2),required=True); parser.add_argument('--accumulation',type=int,choices=(2,4),required=True); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    names=[x.strip() for x in open(ROOT/'splits/v1/train.txt',encoding='utf8') if x.strip()][:32]
    model=build_sam3_image_model(checkpoint_path=str(CKPT),load_from_HF=False,device='cuda',eval_mode=False,enable_segmentation=True,enable_inst_interactivity=False,compile=False)
    patched=install_trainable_vit_mlp(model); crit=OfficialMaskedSemanticCriterion({'loss_semantic_seg':20.,'loss_semantic_dice':30.,'loss_semantic_presence':1.},focal=True,focal_alpha=.6,focal_gamma=2.,downsample=False,presence_head=True,presence_loss=False).cuda(); opt=optimizer(model); hist=[]
    for epoch in range(1,21):
        model.train(); opt.zero_grad(set_to_none=True); losses=[]; metrics=AICMetricsAccumulator(); start=time.time()
        for start_i in range(0,32,args.batch_size):
            raw=[sample(n) for n in names[start_i:start_i+args.batch_size]]; batch=move_aic_batch_to_device(collate_aic_semantic_samples(raw),'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(batch['aic'])[0]; target=backconvert_aic_target(model,batch['aic'].find_targets[0]); loss=crit(out,target); scaled=loss['core_loss']/args.accumulation
            scaled.backward(); losses.append(float(loss['core_loss'].detach().cpu()))
            scores=out['semantic_seg'].detach().squeeze(1).reshape(len(raw),8,*out['semantic_seg'].shape[-2:])
            for k,(_,gt,_) in enumerate(raw): metrics.update(scores_to_official_ids(scores[k],(1024,1024)).cpu(),gt)
            if ((start_i//args.batch_size)+1)%args.accumulation==0: torch.nn.utils.clip_grad_norm_(model.parameters(),.1); opt.step(); opt.zero_grad(set_to_none=True)
        s=metrics.summary(); row={'epoch':epoch,'train_total_loss':sum(losses)/len(losses),'train_miou':s['miou'],'pixel_accuracy':s['pixel_accuracy'],'seconds':time.time()-start}; hist.append(row); print(row,flush=True)
        (OUT/'history.json').write_text(json.dumps(hist,indent=2),encoding='utf8')
    with open(OUT/'history.csv','w',newline='',encoding='utf8') as f: w=csv.DictWriter(f,fieldnames=hist[0].keys()); w.writeheader(); w.writerows(hist)
    first=np.median([x['train_total_loss'] for x in hist[:4]]); last=np.median([x['train_total_loss'] for x in hist[-4:]])
    (OUT/'summary.json').write_text(json.dumps({'patched_vit_mlp_count':patched,'physical_batch':args.batch_size,'gradient_accumulation':args.accumulation,'effective_batch':args.batch_size*args.accumulation,'first_20pct_loss_median':float(first),'last_20pct_loss_median':float(last),'pass_loss_trend':bool(last<first)},indent=2),encoding='utf8')
if __name__=='__main__': main()
