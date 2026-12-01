from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter,InterpolationMode
from torchvision.transforms import functional as TF
from .constants import map_official_to_internal

def read_names(path):
    names=[s.strip() for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not names or len(set(names))!=len(names) or any(Path(n).name!=n or not n.endswith('.png') for n in names):
        raise ValueError(f'Invalid data list: {path}')
    return names

def build_records(data):
    train,val=[read_names(data[k]) for k in ['train_list','val_list']]
    use_trainadd=data.get('use_trainadd',True)
    hard_list=read_names(data['hard_list']) if use_trainadd else []
    if not use_trainadd and data['hard_count']!=0:
        raise ValueError('Disabled trainadd requires hard_count=0')
    if set(train)&set(val) or set(hard_list)&set(val): raise ValueError('Train/validation overlap')
    hard=[n for n in hard_list if n in set(train)]
    actual=(len(train),len(hard),len(val))
    expected=tuple(data[k] for k in ['original_count','hard_count','val_count'])
    if actual!=expected: raise ValueError(f'Data counts changed: {actual}, expected {expected}')
    mode=data.get('split_mode','holdout')
    if mode=='full':
        train=sorted(set(train)|set(val))
        val=[]
    elif mode!='holdout':raise ValueError('Unknown split mode')
    images,masks=[Path(data[k]) for k in ['images_dir','masks_dir']]
    tr=[(str(images/n),str(masks/n),'original') for n in train]
    if use_trainadd:
        extra=Path(data['hard_images_dir'])
        tr.extend((str(extra/n),str(masks/n),'trainadd') for n in hard)
    va=[(str(images/n),str(masks/n),'original') for n in val]
    for image,mask,_ in tr+va:
        if not Path(image).is_file() or not Path(mask).is_file(): raise FileNotFoundError(f'Missing pair: {image}, {mask}')
    return tr,va

def diagnostic_subset(records,limit,seed):
    """Select diagnostic records inside an existing split; never repartition data."""
    if limit is None: return records
    limit=int(limit)
    if not 1<=limit<=len(records): raise ValueError('Diagnostic subset must be nonempty and bounded')
    rng=random.Random(seed)
    groups={s:[r for r in records if r[2]==s] for s in sorted({r[2] for r in records})}
    selected=[]; remaining=limit
    for i,(source,group) in enumerate(groups.items()):
        count=remaining if i==len(groups)-1 else round(limit*len(group)/len(records))
        selected.extend(rng.sample(group,count));remaining-=count
    return selected

class LightAugmentation:
    def __init__(self,config,size):
        self.c=config;self.size=size
        self.color=ColorJitter(**config['color_jitter'])

    def __call__(self,image,labels):
        c,s=self.c,self.size
        if random.random()<c['horizontal_flip_probability']: image,labels=TF.hflip(image),labels.flip(-1)
        if random.random()<c['vertical_flip_probability']: image,labels=TF.vflip(image),labels.flip(-2)
        if random.random()<c['rotation_probability']:
            k=random.randrange(4);image,labels=torch.rot90(image,k,(-2,-1)),torch.rot90(labels,k,(-2,-1))
        image=self.color(image)
        if random.random()<c['rare_crop_probability']:
            present=[class_id for class_id in c['rare_crop_classes_official'] if (labels==class_id).any()]
            if present:
                side=min(int(c['rare_crop_side']),s)
                pixels=(labels==random.choice(present)).nonzero()
                y,x=pixels[random.randrange(len(pixels))].tolist()
                top=min(max(y-random.randint(side//4,3*side//4),0),s-side)
                left=min(max(x-random.randint(side//4,3*side//4),0),s-side)
                image=TF.resize(image[:,top:top+side,left:left+side],[s,s],InterpolationMode.BILINEAR,antialias=True)
                labels=F.interpolate(labels[None,None,top:top+side,left:left+side].float(),size=(s,s),mode='nearest')[0,0].long()
        side=max(1,round(s*random.uniform(*c['scale_range'])))
        image=TF.resize(image,[side,side],InterpolationMode.BILINEAR,antialias=True)
        labels=F.interpolate(labels[None,None].float(),size=(side,side),mode='nearest')[0,0].long()
        if side>=s:
            top,left=random.randint(0,side-s),random.randint(0,side-s)
            image,labels=image[:,top:top+s,left:left+s],labels[top:top+s,left:left+s]
        else:
            top,left=random.randint(0,s-side),random.randint(0,s-side)
            bottom,right=s-side-top,s-side-left
            image=TF.pad(image,[left,top,right,bottom],fill=.5)
            labels=F.pad(labels,[left,right,top,bottom],value=0)
        return image,labels

class AICDataset(Dataset):
    def __init__(self,records,*,image_size=1024,augmentation=None):
        self.records=records;self.size=image_size
        self.augment=LightAugmentation(augmentation,image_size) if augmentation and augmentation['enabled'] else None
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        image_path,mask_path,source=self.records[index]
        with Image.open(image_path) as f: rgb=np.asarray(f.convert('RGB'),dtype=np.uint8).copy()
        with Image.open(mask_path) as f: mask=np.asarray(f).copy()
        if rgb.shape!=(self.size,self.size,3) or mask.shape!=(self.size,self.size):
            raise ValueError(f'Unexpected image/mask dimensions: {image_path}')
        if np.any((mask<0)|(mask>8)): raise ValueError(f'Invalid official mask IDs: {mask_path}')
        image=torch.from_numpy(rgb).permute(2,0,1).float().div_(255.)
        labels=torch.from_numpy(mask.astype(np.int64))
        if self.augment: image,labels=self.augment(image,labels)
        semantic=torch.from_numpy(map_official_to_internal(labels.numpy()).copy()).long()
        return {'image':image.contiguous(),'semantic':semantic,'source':source,'filename':Path(image_path).name}

def targets_from_semantic(semantic):
    targets=[]
    for mask in semantic:
        valid=mask!=255
        labels=torch.unique(mask[valid])
        if ((labels<0)|(labels>=8)).any(): raise ValueError('Invalid internal class IDs')
        targets.append({'labels':labels,'masks':(mask[None]==labels[:,None,None])&valid[None],
                        'valid_mask':valid,'skip_supervision':not bool(valid.any())})
    return targets
