"""Real GPU updates, checkpoint resume, and legacy ZIP inference."""
from datetime import datetime
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import bootstrap
import numpy as np
from PIL import Image
import torch
import yaml

from bootstrap import HERE, BUNDLE
from runtime import sha256


def run(*args):
    subprocess.run([sys.executable, *map(str,args)], cwd=HERE, check=True)


def main():
    run(HERE/'test_training.py')
    run(HERE/'train.py','--prepare-only')
    config = yaml.safe_load((HERE/'config.yaml').read_text())
    directory = HERE/'checks'/('runtime_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
    directory.mkdir(parents=True)
    output = directory/'training'
    config['training'].update(output_dir=str(output), max_epochs=2, warmup_steps=1,
        diagnostic_steps_per_epoch=2, num_workers=0, log_every_steps=1)
    smoke = directory/'config.yaml'
    smoke.write_text(yaml.safe_dump(config, sort_keys=False))
    initial_hash = sha256(config['model']['initial_checkpoint'])
    run(HERE/'train.py','--config',smoke,'--stop-after-epoch',1)
    first = torch.load(output/'last.pt', map_location='cpu', weights_only=False)
    assert first['epoch'] == 1 and first['global_step'] == first['scheduler']['step_count'] == 2
    key = next(k for k in first['model'] if k.startswith('sam3.backbone.vision_backbone.trunk.blocks.20.') and k.endswith('weight'))
    first_weight = first['model'][key].clone()
    initial = torch.load(config['model']['initial_checkpoint'], map_location='cpu', weights_only=False)
    assert not torch.equal(first_weight, initial['model'][key]), 'Original Stage D backbone block did not update'
    assert set(first['trainable_names']) == set(initial['trainable_names'])
    del first, initial
    run(HERE/'train.py','--config',smoke,'--resume',output/'last.pt')
    last = torch.load(output/'last.pt', map_location='cpu', weights_only=False)
    assert last['epoch'] == 2 and last['global_step'] == last['scheduler']['step_count'] == 4
    assert not torch.equal(first_weight, last['model'][key]), 'Resume did not update the inherited backbone block'
    assert list(output.glob('*.pt')) == [output/'last.pt']
    assert not list(output.glob('*.pth'))
    peak = last['metrics_row']['peak_memory_gib']
    del last, first_weight
    run(BUNDLE/'code/infer_sam31_aic_test.py','--adapter',output/'last.pt',
        '--checkpoint',config['model']['base_checkpoint'],'--prompts-json',config['model']['prompts_json'],
        '--image-dir','/root/test_3/images','--output-dir',directory/'inference',
        '--max-images',2,'--num-workers',0,'--batch-size',1,'--archive-name','smoke_masks')
    archives = list((directory/'inference').glob('*.zip'))
    assert len(archives) == 1
    with zipfile.ZipFile(archives[0]) as archive:
        assert len(archive.namelist()) == 2 and archive.testzip() is None
        for name in archive.namelist():
            with Image.open(io.BytesIO(archive.read(name))) as image:
                mask = np.asarray(image)
            assert mask.shape == (1024,1024) and mask.dtype == np.uint8 and 1 <= mask.min() <= mask.max() <= 8
    assert sha256(config['model']['initial_checkpoint']) == initial_hash
    batch, accumulation = config['training']['physical_batch_size'], config['training']['accumulation_steps']
    report = {'status':'passed','physical_batch_size':batch,'gradient_accumulation':accumulation,'effective_batch':batch*accumulation,
        'gpu_optimizer_updates':4,'resumed_epoch':2,'original_stage_d_trainable_names_unchanged':True,
        'original_checkpoint_unchanged':True,'last_only':True,'zip_inference_masks':2,
        'peak_memory_gib':peak,'output':str(directory)}
    (HERE/'checks/latest_runtime_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
