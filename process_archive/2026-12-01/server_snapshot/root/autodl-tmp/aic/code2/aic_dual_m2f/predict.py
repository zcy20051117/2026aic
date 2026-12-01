from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .config import load_config
from .runtime import build_model
from .engine.checkpoint import load_downstream,sha256,frozen_weight_keys
from .models.postprocess import semantic_scores
from .prediction_output import MaskOutput

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--images',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-epoch',type=int,help='Reject a checkpoint from any other epoch')
    args=parser.parse_args();config=load_config(args.config)
    if args.output.exists():raise FileExistsError(args.output)
    files=sorted(args.images.glob('*.png'))
    if not files:raise ValueError('Input folder has no PNG images')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint.get('format')!='aic_dual_m2f_v1':raise ValueError('Unsupported checkpoint')
    if args.require_epoch is not None and checkpoint['epoch']!=args.require_epoch:
        raise ValueError(f"Expected epoch {args.require_epoch}; checkpoint is epoch {checkpoint['epoch']}")
    if checkpoint['config']['model']!=config['model']:raise ValueError('Model config differs from checkpoint')
    for key in frozen_weight_keys(config):
        if sha256(config['model'][key])!=checkpoint['signature']['file_sha256'][key]:raise ValueError('Pretrained weight checksum changed')
    torch.set_num_threads(4);model=build_model(config).cuda().eval();load_downstream(model,checkpoint['downstream'])
    print(f"Using checkpoint epoch {checkpoint['epoch']} for {len(files)} images",flush=True)
    with MaskOutput(args.output,[path.name for path in files]) as destination, torch.inference_mode():
        for index,path in enumerate(files):
            with Image.open(path) as f:rgb=np.array(f.convert('RGB'))
            if rgb.shape!=(1024,1024,3):raise ValueError(f'Expected 1024x1024: {path}')
            image=torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).float().cuda()/255.
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=config['training']['bf16']):outputs=model(image)
            scores=semantic_scores(outputs['pred_logits'],outputs['pred_masks'],output_size=(1024,1024),query_chunk=config['validation']['query_chunk'])
            official=(scores.argmax(1)[0]+1).byte().cpu().numpy()
            destination.write(path.name,official)
            if (index+1)%50==0:print(f'{index+1}/{len(files)}',flush=True)
    print(f'Saved {len(files)} official-ID masks to {args.output}')

if __name__=='__main__':main()
