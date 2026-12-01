"""Preserve the old run's exact records; append all labelled LoveDA Val pairs."""
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import numpy as np
from PIL import Image

from aic_dual_m2f.engine.checkpoint import sha256
from aic_dual_m2f.data.dataset import AICDataset
from aic_dual_m2f.train import write_json
from .sampler import FourSourceSampler


def prepare_manifest(config, *, rebuild=False):
    c = config['loveda']
    output = Path(c['prepared_manifest'])
    origin = Path(c['original_manifest'])
    root = Path(c['root'])
    provenance = {'original_manifest': str(origin.resolve()),
                  'original_manifest_sha256': sha256(origin), 'loveda_root': str(root.resolve())}
    if output.is_file() and not rebuild:
        manifest = json.loads(output.read_text(encoding='utf-8'))
        if manifest.get('provenance') != provenance:
            raise ValueError('Data inputs changed: rebuild the data manifest before starting a new run')
        return manifest
    old = json.loads(origin.read_text(encoding='utf-8'))
    metadata = {}

    def mask_metadata(path):
        path = Path(path)
        if str(path) not in metadata:
            contents = path.read_bytes()
            with Image.open(io.BytesIO(contents)) as f:
                array = np.array(f)
            if array.shape != (1024, 1024) or array.min() < 0 or array.max() > 8:
                raise ValueError(f'Invalid semantic mask: {path}')
            metadata[str(path)] = {'vehicle_pixels': int(np.count_nonzero(array == 8)),
                                   'mask_sha256': hashlib.sha256(contents).hexdigest()}
        return metadata[str(path)]

    records = []
    def add(image, mask, source, key):
        image, mask = Path(image), Path(mask)
        with Image.open(image) as f:
            if f.size != (1024, 1024):
                raise ValueError(f'Expected 1024x1024 image: {image}')
        records.append({'image': str(image), 'mask': str(mask), 'source': source,
                        'id': key, **mask_metadata(mask)})

    for image, mask, source in old['training_records']:
        if source == 'original':
            group = 'train_car' if mask_metadata(mask)['vehicle_pixels'] else 'train_no_car'
        elif source == 'trainadd':
            group = 'trainadd'
        else:
            raise ValueError(f'Unknown source in the old run: {source}')
        add(image, mask, group, f'{group}/{Path(image).name}')
    for area in ('Rural', 'Urban'):
        images = sorted((root / area / 'images_png').glob('*.png'))
        if not images:
            raise FileNotFoundError(f'No LoveDA images under {root / area}')
        for image in images:
            add(image, root / area / 'masks_png' / image.name, 'loveda', f'loveda/{area}/{image.name}')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('Duplicate record identifiers')
    counts = dict(Counter(r['source'] for r in records))
    manifest = {'version': 1, 'provenance': provenance, 'counts': counts, 'records': records,
                'vehicle_group_rule': 'original unaugmented mask contains official label 8',
                'supervision': 'ordinary eight-class Mask2Former on every source; official 0 ignored',
                'validation': 'none; all listed images are training data'}
    write_json(output, manifest)
    return manifest


def make_sampler(config, manifest, epoch):
    return FourSourceSampler([r['source'] for r in manifest['records']],
        seed=int(config['seed']) + epoch, window_size=config['training']['target_effective_batch'],
        limit_steps=config['loveda'].get('diagnostic_steps_per_epoch'))


class MixedDataset(AICDataset):
    def __init__(self, manifest, *, augmentation=None):
        self.entries = manifest['records']
        records = [(r['image'], r['mask'], r['source']) for r in self.entries]
        super().__init__(records, image_size=1024, augmentation=augmentation)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        sample['record_id'] = self.entries[index]['id']
        sample['vehicle_after_augmentation'] = bool((sample['semantic'] == 7).any())
        return sample
