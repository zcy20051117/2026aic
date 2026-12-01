from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from .config import load_config
from .runtime import build_model,build_criterion,seed_all
from .data.dataset import AICDataset
from .data.constants import CLASS_NAMES
from .train import prepare_records,write_json
from .engine.loop import make_loader,run_epoch
from .engine.checkpoint import run_signature,restore_checkpoint

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();config=load_config(args.config)
    if args.output.exists():raise FileExistsError(args.output)
    seed_all(config['seed']);torch.set_num_threads(4);device=torch.device('cuda')
    train,val=prepare_records(config);model=build_model(config).to(device)
    checkpoint=restore_checkpoint(args.checkpoint,model,signature=run_signature(config))
    criterion=build_criterion(config,train).to(device)
    loader=make_loader(AICDataset(val,image_size=config['data']['image_size']),batch_size=config['validation']['batch_size'],
        workers=config['training']['num_workers'],seed=config['seed']+100000,shuffle=False)
    metrics=run_epoch(model,loader,criterion,device,config=config,epoch=checkpoint['epoch'])
    write_json(args.output,metrics)
    np.savetxt(args.output.with_suffix('.confusion.csv'),metrics['confusion'],delimiter=',',fmt='%d',header=','.join(CLASS_NAMES),comments='')
    print('mIoU',metrics['miou'])

if __name__=='__main__':main()
