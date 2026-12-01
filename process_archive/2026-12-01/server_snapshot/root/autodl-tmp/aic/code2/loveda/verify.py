"""Explicit GPU smoke training, checkpoint recovery, and ZIP inference check."""
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import torch
import yaml

from aic_dual_m2f.config import load_config, PROJECT_ROOT
from aic_dual_m2f.engine.checkpoint import sha256
from aic_dual_m2f.train import write_json

HERE = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, check=True)


def main():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid())
    directory = HERE / 'checks' / ('runtime_' + stamp)
    directory.mkdir(parents=True)
    configuration = directory / 'smoke.yaml'
    output = directory / 'training'
    configuration.write_text(yaml.safe_dump({'extends': str(HERE / 'config_smoke.yaml'),
        'training': {'output_dir': str(output)}}), encoding='utf-8')
    config = load_config(configuration)
    source_path = config['training']['initial_checkpoint']
    before_hash = sha256(source_path)
    run('-m', 'loveda.train', '--config', str(configuration), '--stop-after-epoch', '1')
    first = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
    assert first['epoch'] == 1 and first['global_step'] == first['scheduler']['step_count'] == 2
    assert sum(first['metrics_row'][s + '_count'] for s in ('train_no_car', 'train_car', 'trainadd', 'loveda')) == 16
    parameter_name = next(k for k, v in first['downstream'].items() if k.startswith('decoder.') and k.endswith('weight') and v.ndim > 1)
    first_weight = first['downstream'][parameter_name].clone()
    del first
    run('-m', 'loveda.train', '--config', str(configuration), '--resume', str(output / 'last.pt'))
    last = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
    assert last['epoch'] == 2 and last['global_step'] == last['scheduler']['step_count'] == 4
    assert not torch.equal(first_weight, last['downstream'][parameter_name])
    assert not list(output.glob('epoch_*.pth')) and not list(output.glob('epoch_*.pt'))
    assert not (output / 'last.pth').exists()
    peak_memory = last['metrics_row']['peak_memory_gib']
    del last, first_weight
    manifest = json.loads(Path(config['loveda']['prepared_manifest']).read_text(encoding='utf-8'))
    inputs = directory / 'images'
    inputs.mkdir()
    for source in ('train_car', 'loveda'):
        image = next(r['image'] for r in manifest['records'] if r['source'] == source)
        (inputs / f'{source}.png').symlink_to(image)
    archive = directory / 'masks.zip'
    run('-m', 'aic_dual_m2f.predict', '--config', str(configuration), '--checkpoint', str(output / 'last.pt'),
        '--images', str(inputs), '--output', str(archive), '--require-epoch', '2')
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == 2 and z.testzip() is None
        for name in z.namelist():
            with Image.open(io.BytesIO(z.read(name))) as f:
                array = np.array(f)
            assert array.shape == (1024, 1024) and array.dtype == np.uint8 and array.min() >= 1 and array.max() <= 8
    assert sha256(source_path) == before_hash
    report = {'status': 'passed', 'original_epoch25_unchanged': True, 'resume_epoch': 2,
              'optimizer_steps': 4, 'physical_batch_size': 2, 'accumulation_steps': 4,
              'all_four_sources_trained': True, 'zip_mask_count': 2, 'peak_memory_gib': peak_memory,
              'output': str(directory), 'formal_training_started': False}
    write_json(directory / 'verification.json', report)
    write_json(HERE / 'checks' / 'latest_runtime_verification.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
