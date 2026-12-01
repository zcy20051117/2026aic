"""Run the final LoveDA checkpoint on test_3 and record the submission ZIP."""
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile
from zoneinfo import ZoneInfo

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'loveda/outputs/dino25_loveda10'
CHECKPOINT = RUN / 'last.pt'
IMAGES = Path('/root/test_3/images')
OUTPUT = RUN / 'test3_dino25_loveda10_last.zip'
STATUS = RUN / 'test3_status.json'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write_status(record):
    record['updated_at'] = now()
    temp = STATUS.with_suffix('.json.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
    os.replace(temp, STATUS)


def main():
    record = {'state': 'starting', 'started_at': now(), 'pid': os.getpid(),
              'checkpoint': str(CHECKPOINT), 'input_dir': str(IMAGES),
              'output': str(OUTPUT)}
    write_status(record)
    try:
        checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
        record.update(checkpoint_epoch=checkpoint['epoch'], global_step=checkpoint['global_step'])
        del checkpoint
        with CHECKPOINT.open('rb') as handle:
            record['checkpoint_sha256'] = hashlib.file_digest(handle, 'sha256').hexdigest()
        files = sorted(IMAGES.glob('*.png'))
        expected = {p.name for p in files}
        record['input_count'] = len(files)
        command = [sys.executable, '-m', 'aic_dual_m2f.predict',
                   '--config', str(ROOT / 'loveda/config.yaml'),
                   '--checkpoint', str(CHECKPOINT), '--require-epoch', '10',
                   '--images', str(IMAGES), '--output', str(OUTPUT)]
        record.update(state='running', command=command)
        write_status(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode != 0:
            raise RuntimeError(f'Inference exited with code {result.returncode}')
        record['state'] = 'verifying'
        write_status(record)
        with zipfile.ZipFile(OUTPUT) as archive:
            names = archive.namelist()
            if len(names) != len(expected) or set(names) != expected:
                raise RuntimeError('ZIP mask filenames do not match test_3 inputs')
            for name in names:
                with Image.open(io.BytesIO(archive.read(name))) as image:
                    if image.size != (1024, 1024) or image.mode != 'L':
                        raise RuntimeError(f'Unexpected output format: {name}')
        with OUTPUT.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        record.update(state='complete', completed_at=now(), mask_count=len(names),
                      zip_bytes=OUTPUT.stat().st_size, zip_sha256=digest,
                      filenames_match=True, image_size=[1024, 1024], image_mode='L',
                      class_ids='1..8 (validated for every mask by MaskOutput)',
                      zip_integrity='verified by MaskOutput and all members read successfully')
        write_status(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    except BaseException as error:
        record.update(state='failed', error=f'{type(error).__name__}: {error}')
        write_status(record)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
