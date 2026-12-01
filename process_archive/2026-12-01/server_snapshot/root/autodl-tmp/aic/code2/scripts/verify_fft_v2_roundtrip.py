"""Exercise FFT train/validate/checkpoint/resume/evaluate/ZIP on a tiny split subset."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import torch

from aic_dual_m2f.config import PROJECT_ROOT
from aic_dual_m2f.train import write_json


def run(*args):
    subprocess.run([sys.executable,*args],cwd=PROJECT_ROOT,check=True)


def main():
    config='configs/dino_fft_v2_smoke.yaml'
    output=PROJECT_ROOT/'outputs/diagnostic_dino_fft_v2'
    if output.exists():raise FileExistsError(output)
    run('-m','aic_dual_m2f.train','--config',config,'--stop-after-epoch','1')
    first=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert first['epoch']==1 and first['global_step']==1
    initial_bands=first['downstream']['spectral.band_logits'].clone()
    assert initial_bands.abs().sum()>0
    del first
    assert json.loads((output/'status.json').read_text())['state']=='paused'
    run('-m','aic_dual_m2f.train','--config',config,'--resume',str(output/'last.pth'))
    final=torch.load(output/'last.pth',map_location='cpu',weights_only=False)
    assert final['epoch']==2 and final['global_step']==2
    assert not torch.equal(initial_bands,final['downstream']['spectral.band_logits'])
    assert not any(k.startswith(('dino_adapter.backbone.','yolo_backbone.')) for k in final['downstream'])
    assert set(final['signature']['file_sha256'])=={'train_list','val_list','dino_weights'}
    assert final['metrics_row']['trainadd_count']==0 and final['metrics_row']['original_count']==8
    del final
    manifest=json.loads((output/'run_manifest.json').read_text())
    assert manifest['validation_count']==4 and manifest['diagnostic_run'] and manifest['warm_start'] is None
    assert manifest['training_record_counts']=={'original':8}
    assert json.loads((output/'status.json').read_text())['state']=='complete'
    run('-m','aic_dual_m2f.evaluate','--config',config,'--checkpoint',str(output/'best.pth'),
        '--output',str(output/'recheck.json'))
    saved=json.loads((output/'best_metrics.json').read_text())
    rechecked=json.loads((output/'recheck.json').read_text())
    assert saved['confusion']==rechecked['confusion']
    image_dir=output/'test_inputs';image_dir.mkdir()
    images=sorted(Path('/root/test_3/images').glob('*.png'))[:2]
    for image in images:(image_dir/image.name).symlink_to(image)
    archive_path=output/'test3_diagnostic_masks.zip'
    run('-m','aic_dual_m2f.predict','--config',config,'--checkpoint',str(output/'best.pth'),
        '--images',str(image_dir),'--output',str(archive_path))
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist())=={image.name for image in images} and archive.testzip() is None
        for name in archive.namelist():
            image=Image.open(BytesIO(archive.read(name)));pixels=np.asarray(image)
            assert image.mode=='L' and image.size==(1024,1024) and pixels.min()>=1 and pixels.max()<=8
    report={'status':'passed','last_epoch':2,'last_step':2,'train_count':8,'validation_count':4,
            'trainadd_count':0,'fft_weights_updated':True,'best_reload_confusion_exact':True,
            'zip_masks':2,'formal_training_started':False}
    write_json(PROJECT_ROOT/'outputs/dino_fft_v2_roundtrip.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
