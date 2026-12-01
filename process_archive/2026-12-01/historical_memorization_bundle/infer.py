"""Separate process: reload best full checkpoint and score all original training images."""
import argparse,gc
from common import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--checkpoint',default=str(ROOT/'weights/best.pth'));a=p.parse_args()
    c=load_config(a.config);seed_all(c['seed']);torch.set_num_threads(4);device=torch.device(c['training']['device'])
    model,_=build(c,initial=False);payload=restore(a.checkpoint,model,c);epoch=payload['epoch'];selected=payload['best'];del payload;gc.collect();model.to(device)
    write_json(ROOT/'reports/status.json',{'state':'full_training_set_inference','checkpoint':a.checkpoint,'selected_epoch':epoch,'samples':3594})
    metrics=evaluate(model,c,names(),device,ROOT/'final_inference',epoch=epoch,scope='full_training_set_3594',save_predictions=True,visualize=True)
    assert metrics['sample_count']==3594 and len(list((ROOT/'final_inference/masks').glob('*.png')))==3594
    write_json(ROOT/'reports/final_full_training_metrics.json',metrics)
    from report import generate
    generate()
    write_json(ROOT/'reports/status.json',{'state':'complete_stopped_after_epoch20','trained_epochs':20,'best_sample_selection':selected,
        'full_training_miou':metrics['miou'],'full_training_pixel_accuracy':metrics['pixel_accuracy'],'predictions':3594,'next_action':'Await user instructions; no additional training or strategy changes.'})
    print(json.dumps({'event':'experiment_complete','full_training_miou':metrics['miou'],'samples':3594}),flush=True)

if __name__=='__main__':main()
