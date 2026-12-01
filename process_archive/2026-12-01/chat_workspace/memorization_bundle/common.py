import contextlib, hashlib, json, math, os, random, time, types
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import yaml
from aic_dual_m2f.runtime import build_model,build_criterion,seed_all
from aic_dual_m2f.data.dataset import AICDataset,targets_from_semantic
from aic_dual_m2f.engine.loop import make_loader
from aic_dual_m2f.engine.checkpoint import load_downstream,capture_rng,restore_rng
from aic_dual_m2f.metrics.confusion import ConfusionMatrix8
from aic_dual_m2f.models.postprocess import semantic_scores
from aic_dual_m2f.train import write_json,json_safe
ROOT=Path(__file__).resolve().parent

def load_config(path=None):
    c=yaml.safe_load(Path(path or ROOT/'configs/memorization.yaml').read_text())
    assert c['training']['max_epochs'] in (20,35,60) and c['training']['weight_decay']==0
    return c

def names(label='all'):
    return (ROOT/f'splits/{label}.txt').read_text().splitlines()

def records(c,selected):
    return [(str(Path(c['data']['images_dir'])/n),str(Path(c['data']['masks_dir'])/n),'original') for n in selected]

def loader(c,selected,training=False,epoch=0):
    return make_loader(AICDataset(records(c,selected),image_size=1024,augmentation=None),
        batch_size=c['training']['batch_size'] if training else c['evaluation']['batch_size'],
        workers=c['training']['num_workers'],seed=c['seed']+epoch,shuffle=training)

def amp(c,device):
    precision=c['training']['mixed_precision']
    return torch.autocast(device.type,dtype=torch.bfloat16 if precision=='bf16' else torch.float16,
                          enabled=device.type=='cuda' and precision in ('bf16','fp16'))

def build(c,initial=True):
    model=build_model(c)
    source={}
    if initial:
        path=Path(c['training']['initial_checkpoint']);p=torch.load(path,map_location='cpu',weights_only=False)
        assert p['format']=='aic_dual_m2f_v1'
        load_downstream(model,p['downstream'])
        source={'checkpoint':str(path),'source_epoch':p['epoch'],'downstream_tensors_loaded':len(p['downstream']),
                'backbone':c['model']['dino_weights'],'backbone_sha256':c['provenance']['backbone_sha256'],'checkpoint_sha256':c['provenance']['source_checkpoint_sha256']}
        del p
    model.requires_grad_(True)
    for module in model.modules():
        if isinstance(module,(nn.Dropout,nn.Dropout2d,nn.Dropout3d)):module.p=0.0
        if isinstance(module,nn.MultiheadAttention):module.dropout=0.0
        for attr in ('drop_prob','sample_drop_ratio'):
            if hasattr(module,attr):setattr(module,attr,0.0)
        if module.__class__.__name__=='RopePositionEmbedding':
            module.shift_coords=None;module.jitter_coords=None;module.rescale_coords=None
    # Recompute transformer blocks on backward, without changing model/state_dict keys.
    if c['training']['gradient_checkpointing']:
        for block in model.dino_adapter.backbone.blocks:
            original=block.forward
            def call(this,*args,_original=original,**kwargs):
                if this.training and torch.is_grad_enabled():
                    return checkpoint(_original,*args,use_reentrant=False,**kwargs)
                return _original(*args,**kwargs)
            block.forward=types.MethodType(call,block)
    source.update(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                  dropout_enabled=sum(isinstance(m,nn.Dropout) and m.p>0 for m in model.modules()),
                  batchnorm_modules=sum(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in model.modules()))
    assert source['frozen_parameters']==0
    return model,source

def setup_optim(c,model,steps):
    t=c['training'];backbone=[];head=[]
    for n,p in model.named_parameters():
        (backbone if n.startswith('dino_adapter.backbone.') else head).append(p)
    cls={'AdamW':torch.optim.AdamW,'Adam':torch.optim.Adam}[t['optimizer']]
    opt=cls([{'params':backbone,'lr':t['backbone_learning_rate'],'name':'backbone'},
             {'params':head,'lr':t['learning_rate'],'name':'adapter_decoder'}],weight_decay=0,foreach=False)
    total=steps*t['max_epochs']
    def multiplier(step):
        if t['scheduler']=='constant':return 1.
        if t['scheduler']=='cosine':return t['min_lr_ratio']+(1-t['min_lr_ratio'])*(1+math.cos(math.pi*min(step,total)/total))/2
        raise ValueError('Unknown scheduler')
    sch=torch.optim.lr_scheduler.LambdaLR(opt,multiplier)
    scaler=torch.amp.GradScaler('cuda',enabled=t['mixed_precision']=='fp16')
    return opt,sch,scaler

def signature(c):
    h=hashlib.sha256(json.dumps(c,sort_keys=True).encode())
    for path in sorted((ROOT/'splits').glob('*.txt')):h.update(path.read_bytes())
    h.update((ROOT/'reports/data_audit.json').read_bytes())
    return h.hexdigest()

def save(path,model,opt,sch,scaler,c,epoch,step,best,history):
    path=Path(path);temp=path.with_suffix('.tmp')
    state={'format':'aic_memorization_full_v1','model':model.state_dict(),'optimizer':opt.state_dict(),
        'scheduler':sch.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'global_step':step,'best':best,
        'history':history,'rng':capture_rng(),'config':c,'signature':signature(c)}
    torch.save(state,temp)
    with temp.open('rb') as f:os.fsync(f.fileno())
    os.replace(temp,path)

def link_snapshot(source,target):
    temp=Path(str(target)+'.linktmp');os.link(source,temp);os.replace(temp,target)

def restore(path,model,c,opt=None,sch=None,scaler=None):
    p=torch.load(path,map_location='cpu',weights_only=False)
    assert p['format']=='aic_memorization_full_v1' and p['signature']==signature(c)
    model.load_state_dict(p['model'],strict=True)
    if opt is not None:
        opt.load_state_dict(p['optimizer']);sch.load_state_dict(p['scheduler']);scaler.load_state_dict(p['scaler']);restore_rng(p['rng'])
    return p

@torch.inference_mode()
def evaluate(model,c,selected,device,outdir,*,epoch,scope,save_predictions=False,visualize=False):
    from PIL import Image,ImageDraw
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    model.eval();cm=ConfusionMatrix8();start=time.perf_counter();count=0
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    # Class colors are stable; black denotes ignore.
    palette=np.array([[0,0,0],[160,160,160],[220,60,60],[230,220,100],[40,110,230],[170,110,50],[30,150,70],[180,220,60],[210,60,210]],dtype=np.uint8)
    if save_predictions:(outdir/'masks').mkdir(exist_ok=True)
    if visualize:(outdir/'visualizations').mkdir(exist_ok=True)
    for b in loader(c,selected):
        with amp(c,device):output=model(b['image'].to(device))
        scores=semantic_scores(output['pred_logits'],output['pred_masks'],output_size=(1024,1024),query_chunk=c['evaluation']['query_chunk'])
        pred=scores.argmax(1).cpu().numpy();truth=b['semantic'].numpy()
        for i,n in enumerate(b['filename']):
            cm.update(truth[i],pred[i]);count+=1
            if save_predictions:Image.fromarray((pred[i]+1).astype('uint8')).save(outdir/'masks'/n)
            if visualize:
                gt=np.where(truth[i]==255,0,truth[i]+1).astype('uint8')
                rgb=(b['image'][i].permute(1,2,0).numpy()*255).round().astype('uint8')
                error=np.zeros_like(rgb);error[(truth[i]!=255)&(truth[i]!=pred[i])]=[255,40,40];error[truth[i]==255]=[100,100,100]
                side=c['evaluation']['visualization_side'];canvas=Image.new('RGB',(side*4,side+32),'white');draw=ImageDraw.Draw(canvas)
                for j,(label,a) in enumerate(zip(['RGB','Target mask','Prediction','Error (red); ignore (gray)'],[rgb,palette[gt],palette[pred[i]+1],error])):
                    draw.text((j*side+6,8),label,fill='black');canvas.paste(Image.fromarray(a).resize((side,side),Image.Resampling.NEAREST),(j*side,32))
                canvas.save(outdir/'visualizations'/Path(n).with_suffix('.jpg').name,quality=90)
        del output,scores
        if count%100==0:print(json.dumps({'event':'evaluation_progress','scope':scope,'count':count,'total':len(selected)}),flush=True)
    assert count==len(selected)
    result={**cm.compute(require_all_classes=False),'confusion_matrix':cm.matrix.tolist(),'epoch':epoch,
        'scope':scope,'sample_count':count,'sample_names':selected,'seconds':time.perf_counter()-start,
        'peak_memory_gib':torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else 0.,
        'classes_with_nonzero_union':int(np.count_nonzero(cm.matrix.sum(0)+cm.matrix.sum(1)-np.diag(cm.matrix))),
        'undefined_class_metrics':'null; absent union classes excluded from mean','ignore_official_id':0}
    write_json(outdir/'metrics.json',result)
    np.savetxt(outdir/'confusion_matrix.csv',cm.matrix,fmt='%d',delimiter=',')
    return json_safe(result)
