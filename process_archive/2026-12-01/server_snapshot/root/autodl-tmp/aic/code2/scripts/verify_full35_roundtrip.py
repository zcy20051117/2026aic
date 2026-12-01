"""Small diagnostic run only: save/resume without validation, then predict a ZIP."""
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from io import BytesIO

import numpy as np
from PIL import Image
import torch

from aic_dual_m2f.config import PROJECT_ROOT
from aic_dual_m2f.train import write_json


def run(*args):
    subprocess.run([sys.executable,*args],cwd=PROJECT_ROOT,check=True)


def main():
    config='configs/dino_full35_smoke.yaml'
    output=PROJECT_ROOT/'outputs/diagnostic_dino_full35_20261028'
    if output.exists():raise FileExistsError(output)
    run('-m','aic_dual_m2f.train_full','--config',config,'--stop-after-epoch','1')
    first=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert first['epoch']==1 and first['global_step']==1
    assert first['best_miou'] is None and first['best_epoch'] is None
    first_step=first['global_step'];del first
    assert json.loads((output/'status.json').read_text())['state']=='paused'
    run('-m','aic_dual_m2f.train_full','--config',config,'--resume',str(output/'last.pth'))
    final=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert final['epoch']==2 and final['global_step']==2
    assert not any(k.startswith(('dino_adapter.backbone.','yolo_backbone.','fusion.')) for k in final['downstream'])
    assert 'yolo_weights' not in final['signature']['file_sha256']
    manifest=json.loads((output/'run_manifest.json').read_text())
    assert manifest['validation_count']==0 and manifest['validation_records']==[] and manifest['diagnostic_run']
    assert not (output/'best.pth').exists() and not (output/'validation').exists()
    assert json.loads((output/'status.json').read_text())['state']=='complete'
    del final
    image_dir=output/'test_inputs';image_dir.mkdir()
    images=sorted(Path('/root/test_3/images').glob('*.png'))[:2]
    assert len(images)==2
    for image in images:(image_dir/image.name).symlink_to(image)
    archive_path=output/'test3_diagnostic_masks.zip'
    run('-m','aic_dual_m2f.predict','--config',config,'--checkpoint',str(output/'last.pth'),
        '--require-epoch','2','--images',str(image_dir),'--output',str(archive_path))
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist())=={image.name for image in images}
        assert archive.testzip() is None
        for name in archive.namelist():
            image=Image.open(BytesIO(archive.read(name)))
            assert image.mode=='L' and image.size==(1024,1024)
            pixels=np.asarray(image)
            assert pixels.min()>=1 and pixels.max()<=8
    assert not (PROJECT_ROOT/'outputs/dino_single_full35').exists()
    report={'status':'passed','first_step':first_step,'resumed_last_epoch':2,'final_step':2,
            'validation_count':0,'zip_masks':2,'formal_training_started':False,
            'diagnostic_output':str(output)}
    write_json(PROJECT_ROOT/'outputs/dino_single_full35_roundtrip.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
