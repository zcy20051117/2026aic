"""Audit immutable inputs and prepare an independent experiment before training."""
import hashlib, json, random, time, shutil
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    config_path=ROOT/'configs/memorization.yaml'
    if config_path.exists(): raise FileExistsError('Prepared configuration already exists')
    old=yaml.safe_load((ROOT.parent/'configs/test3_continuation.yaml').read_text())
    images=Path('/root/test_3/images'); masks=ROOT.parent/'data/masks'
    names=sorted(p.name for p in images.glob('*.png'))
    assert len(names)==3594 and names==sorted(p.name for p in masks.glob('*.png'))
    records=[]; hist=np.zeros(9,np.int64); sizes={}; seen={}
    for i,n in enumerate(names):
        with Image.open(images/n) as f:
            f.load(); assert f.size==(1024,1024) and f.mode=='RGB',n
        with Image.open(masks/n) as f:
            a=np.array(f); assert f.mode=='L' and a.shape==(1024,1024) and a.max()<=8,n
        hist+=np.bincount(a.ravel(),minlength=9)
        ih=digest(images/n); mh=digest(masks/n)
        records.append({'name':n,'image_sha256':ih,'mask_sha256':mh})
        seen.setdefault(ih,[]).append(n)
        if (i+1)%500==0: print('audited',i+1,flush=True)
    perm=names.copy();random.Random(20261101).shuffle(perm)
    for label,selected in [('all',names),('sample300',sorted(perm[:300])),('sample1797',sorted(perm[:1797]))]:
        (ROOT/f'splits/{label}.txt').write_text('\n'.join(selected)+'\n')
    old['data']={'images_dir':str(images),'masks_dir':str(masks),'image_size':1024,'hard_source_weight':1.0}
    old['augmentation']={'enabled':False}
    old['model']['dropout']=0.0;old['model']['adapter_drop_path']=0.0
    old['training']={'initial_checkpoint':'/root/autodl-tmp/aic/code2/loveda/outputs/dino25_loveda15_w11/last.pt',
        'batch_size':1,'gradient_accumulation_steps':8,'learning_rate':0.0001,'backbone_learning_rate':0.00001,
        'max_epochs':20,'optimizer':'AdamW','scheduler':'cosine','min_lr_ratio':0.1,
        'weight_decay':0.0,'mixed_precision':'bf16','num_workers':4,'gradient_clip_norm':1.0,
        'checkpoint_every':5,'log_every_steps':20,'device':'cuda','gradient_checkpointing':True,
        'batchnorm_mode':'train_running_stats','label_smoothing':0.0,'ema':False,'early_stopping':False}
    old['evaluation']={'schedule':{13:'sample300',16:'sample300',19:'sample1797',20:'sample1797'},
        'batch_size':1,'query_chunk':20,'visualize_all':True,'visualization_side':512}
    old['seed']=42
    old['provenance']={'mask_zip':str(ROOT.parent/'test3_submission.zip'),'mask_zip_sha256':digest(ROOT.parent/'test3_submission.zip'),
        'target_description':'Prediction masks mixed with partially substituted LoveDA ground truth; not independent ground-truth validation.',
        'source_checkpoint_sha256':digest(old['training']['initial_checkpoint']),
        'backbone_sha256':digest(old['model']['dino_weights'])}
    config_path.write_text(yaml.safe_dump(old,sort_keys=False))
    report={'images':len(names),'pixel_histogram_official_ids':hist.tolist(),'records':records,
        'duplicate_image_groups':[v for v in seen.values() if len(v)>1],
        'official_classes':{'0':'Ignore','1':'Background','2':'Building','3':'Road','4':'Water','5':'Barren','6':'Vegetation','7':'Agricultural','8':'Vehicle'},
        'internal_mapping':'0=>255(ignore); 1..8=>0..7','training_all':3594,'validation_is_training_subset':True,
        'sample300_nested_in_sample1797':True,'split_sha256':{p.name:digest(p) for p in (ROOT/'splits').glob('*.txt')}}
    (ROOT/'reports/data_audit.json').write_text(json.dumps(report,indent=2))
    # Patch only the copied project's forward restrictions, retaining its tensor layout.
    path=ROOT/'aic_dual_m2f/models/adapter.py'
    text=path.read_text()
    text=text.replace('self.backbone.requires_grad_(False)','self.backbone.requires_grad_(True)')
    text=text.replace('self.backbone.eval()','self.backbone.train(mode)' if False else 'pass  # mode follows parent')
    text=text.replace('with torch.no_grad():','with nullcontext():')
    start=text.index('        autocast_context = (');end=text.index('        with autocast_context:',start)
    text=text[:start]+'        autocast_context = nullcontext()\n'+text[end:]
    path.write_text(text)
    path=ROOT/'aic_dual_m2f/models/model.py';text=path.read_text()
    text=text.replace('self.dino_adapter.backbone.eval()','self.dino_adapter.backbone.train(mode)')
    path.write_text(text)
    # Personal persistent storage holds complete full-parameter checkpoints.
    storage=Path('/autodl-fs/data')/('aic_train_memorization_v1_'+time.strftime('%Y%m%d_%H%M%S'))
    storage.mkdir(exist_ok=False)
    weights=ROOT/'weights'; assert not list(weights.iterdir());weights.rmdir();weights.symlink_to(storage,target_is_directory=True)
    (ROOT/'reports/storage.json').write_text(json.dumps({'weights':str(weights),'resolved_storage':str(storage),'free_bytes':shutil.disk_usage(storage).free},indent=2))
    print(json.dumps({'prepared':True,'images':len(names),'histogram':hist.tolist(),'weights_storage':str(storage)}),flush=True)

if __name__=='__main__':main()
