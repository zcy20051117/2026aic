import random
import torch
import torch.nn.functional as F
from torchvision.transforms import ColorJitter, InterpolationMode
from torchvision.transforms import functional as TF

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

