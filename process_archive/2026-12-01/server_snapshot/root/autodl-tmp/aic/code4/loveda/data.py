from collections import Counter
import json
from pathlib import Path

import bootstrap
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from aic_semantic_dataset import _make_sample, aic_collate
from augmentation import LightAugmentation
from sampler import FourSourceSampler


def prepare_manifest(config):
    source = Path(config['data']['reference_manifest'])
    manifest = json.loads(source.read_text())
    # Reuse exactly the audited DINO records, including the original car groups.
    if dict(Counter(r['source'] for r in manifest['records'])) != manifest['counts']:
        raise ValueError('Manifest source counts are inconsistent')
    destination = Path(config['data']['prepared_manifest'])
    if destination.exists():
        existing = json.loads(destination.read_text())
        if existing['records'] != manifest['records']:
            raise ValueError('The saved data manifest differs from the DINO reference')
        return existing
    for record in manifest['records']:
        for key in ('image', 'mask'):
            if not Path(record[key]).is_file():
                raise FileNotFoundError(record[key])
    manifest = {**manifest, 'reference_manifest': str(source),
        'supervision': 'ordinary eight-class SAM closed-set supervision; all classes enabled; official 0 ignored'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def make_sampler(config, manifest, epoch):
    return FourSourceSampler([r['source'] for r in manifest['records']],
        seed=config['seed'] + epoch,
        window_size=config['training']['physical_batch_size'] * config['training']['accumulation_steps'],
        limit_steps=config['training']['diagnostic_steps_per_epoch'])


class MixedSAMDataset(Dataset):
    def __init__(self, manifest, prompts, augmentation=None):
        self.records = manifest['records']
        self.prompts = prompts
        self.augmentation = LightAugmentation(augmentation, 1024) if augmentation and augmentation['enabled'] else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record['image']) as handle:
            image = TF.to_tensor(handle.convert('RGB'))
        with Image.open(record['mask']) as handle:
            labels = torch.from_numpy(np.asarray(handle, dtype=np.uint8).copy()).long()
        if image.shape != (3, 1024, 1024) or labels.shape != (1024, 1024):
            raise ValueError(f'Invalid image/label size: {record["id"]}')
        if self.augmentation is not None:
            image, labels = self.augmentation(image, labels)
        # SAM has a 14-pixel patch embedding and was trained at 1008 pixels.
        image = TF.resize(image, [1008, 1008], InterpolationMode.BILINEAR, antialias=True)
        labels = F.interpolate(labels[None, None].float(), (1008, 1008), mode='nearest')[0, 0].long()
        return _make_sample(image=(image - 0.5) / 0.5, labels=labels,
            prompts=self.prompts, index=index, name=record['id'], metric_labels=None,
            supervised_classes=torch.ones(8, dtype=torch.bool),
            source=record['source'], loss_weight=1.0)
