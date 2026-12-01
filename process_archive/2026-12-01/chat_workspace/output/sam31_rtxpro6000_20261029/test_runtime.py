"""Focused regression checks for changed data paths, mixing and batch collation."""
import json
from pathlib import Path
import sys
import tempfile
import torch
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
import train_sam31_aic as trainer
from aic_semantic_dataset import AICSemanticDataset,AICCombinedDataset,aic_collate

prompts=trainer.load_prompts(ROOT/'configs/aic_sam31_prompts_final.json')
with tempfile.TemporaryDirectory(dir=ROOT/'.tmp') as temporary:
    root=Path(temporary)
    for p in ('train/images','train/masks','trainadd'):(root/p).mkdir(parents=True)
    for name,color in [('a.png',(255,0,0)),('b.png',(0,0,255))]:
        Image.new('RGB',(1024,1024),color).save(root/'train/images'/name)
        Image.new('L',(1024,1024),2).save(root/'train/masks'/name)
    Image.new('RGB',(1024,1024),(0,255,0)).save(root/'trainadd/a.png')
    (root/'train.txt').write_text('a.png\nb.png\n')
    (root/'added.txt').write_text('a.png\n')
    original=AICSemanticDataset(root,root/'train.txt',prompts,training=True,augment=False)
    added=AICSemanticDataset(root,root/'added.txt',prompts,training=True,augment=False,image_dir=root/'trainadd')
    combined=AICCombinedDataset(original,added)
    assert len(combined)==3
    assert combined[2].source=='trainadd' and combined[2].name=='trainadd:a.png'
    assert torch.equal(combined[0].labels,combined[2].labels)
    assert not torch.equal(combined[0].datapoint.images[0].data,combined[2].datapoint.images[0].data)
    weights=combined.rare_sample_weights()
    assert weights.shape==(3,) and torch.isclose(weights.sum(),torch.tensor(1.,dtype=weights.dtype))
    assert torch.isclose(weights[:2].sum(),torch.tensor(2/3,dtype=weights.dtype))
    batch=aic_collate([combined[0],combined[2]])
    assert batch.aic_labels.shape==(2,1008,1008)
    assert batch.aic_sources==['aic','trainadd']
    assert len(batch.find_inputs[0].img_ids)==14
    assert batch.aic_loss_weights.tolist()==[1.,1.]
    # Check ignored profile saving does not produce checkpoints.
    import argparse
    trainer.save_checkpoint(root/'should_not_exist.pt',None,None,0,0,{},argparse.Namespace(profile_run=True))
    assert not (root/'should_not_exist.pt').exists()
print(json.dumps({'passed':['independent_trainadd_image_path','shared_original_mask','source_tags','sampler_mass','batch_two_collation_14_queries','profile_disables_checkpoint_writes']}))
