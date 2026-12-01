from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from torch.utils.data import Dataset

from common.custom_semantic import BaselineSemanticTrainer
from common.hard_mining import CoverageHardSampler, names_sha
from common.improvements import PairedRandomRotate90
from common.paths import TRAIN_IMAGES, TRAIN_MASKS
from common.target_crop import summarize_visits


class FullVisitDataset(Dataset):
    def __init__(self, dataset, rotate90_p=0.0):
        self.dataset = dataset
        self.rotate90_p = float(rotate90_p)

    def __getattr__(self, name):
        if name == 'dataset':
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.dataset)

    def close_mosaic(self, hyp):
        self.dataset.close_mosaic(hyp)
        if self.rotate90_p:
            self.dataset.transforms.insert(-1, PairedRandomRotate90(self.rotate90_p))

    def __getitem__(self, visit):
        index, kind = visit if isinstance(visit, tuple) else (visit, 'base')
        result = self.dataset.transforms(deepcopy(self.dataset.get_image_and_label(index)))
        result['crop_audit'] = {'index': index, 'extra': kind != 'base', 'kind': kind,
                                'cropped': False, 'before': 0., 'after': 0., 'reason': 'full_image'}
        return result


class StageCTrainer(BaselineSemanticTrainer):
    def __init__(self, *args, stage_c, **kwargs):
        self.stage_c = stage_c
        self.partition = json.loads(Path(stage_c['partition']).read_text())
        self.hard_names = stage_c.get('hard_names', [])
        super().__init__(*args, **kwargs)
        if stage_c['role'] == 'final':
            self.add_callback('on_train_epoch_end', self.write_visits)

    def build_dataset(self, img_path, mode='train', batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        names = sorted(Path(p).name for p in dataset.im_files)
        expected = (self.partition['fit'] if self.stage_c['role'] == 'auxiliary'
                    else self.partition['train'] if mode == 'train' else self.partition['validation'])
        if names != sorted(expected) or names_sha(names) != names_sha(expected):
            raise RuntimeError(f'Stage C {mode} dataset does not match its authorized partition')
        for image, label in zip(dataset.im_files, dataset.labels):
            name = Path(image).name
            if Path(image).resolve() != (TRAIN_IMAGES / name).resolve():
                raise RuntimeError('Unexpected image link target')
            if Path(label['mask_file']).resolve() != (TRAIN_MASKS / name).resolve():
                raise RuntimeError('Unexpected mask link target')
        return (FullVisitDataset(dataset, self.experiment_options['augmentation']['rotate90_p'])
                if mode == 'train' and self.stage_c['role'] == 'final' else dataset)

    def _coverage_extra_sampler(self, dataset):
        sampler = super()._coverage_extra_sampler(dataset)
        if self.stage_c['role'] == 'auxiliary':
            return sampler
        lookup = {Path(p).name: i for i, p in enumerate(dataset.im_files)}
        if not set(self.hard_names).issubset(self.partition['candidate']):
            raise RuntimeError('Hard pool contains non-candidate images')
        mixed = CoverageHardSampler(len(dataset), sampler.class_pools['Barren'],
                                    [lookup[n] for n in self.hard_names], sampler.generator,
                                    quota=self.stage_c.get('quota', 280))
        self.sampling_summary.update(strategy='coverage_hard', extra_samples_per_epoch=mixed.extra_count,
                                     samples_per_epoch=len(mixed), hard_pool_size=len(self.hard_names),
                                     target_extra_allocations={'barren_first': mixed.quota,
                                         'hard_maximum': min(mixed.quota, len(self.hard_names)),
                                         'barren_fill_minimum': max(0, mixed.quota - len(self.hard_names))})
        return mixed

    @staticmethod
    def write_visits(trainer):
        summary = summarize_visits(trainer.crop_records, len(trainer.partition['train']),
                                   trainer.sampling_summary['extra_samples_per_epoch'])
        summary = {k: summary[k] for k in ('samples', 'base_full_images', 'extra_visits', 'actual_crops',
                                          'unique_original_images', 'repeated_images', 'max_occurrences')}
        summary.update(epoch=trainer.epoch + 1, visit_kinds=dict(Counter(r['kind'] for r in trainer.crop_records)))
        with (Path(trainer.save_dir) / 'hard_epoch_stats.jsonl').open('a') as handle:
            handle.write(json.dumps(summary) + '\n')
        with (Path(trainer.save_dir) / 'hard_extra_visits.jsonl').open('a') as handle:
            for r in trainer.crop_records:
                if r['extra']:
                    handle.write(json.dumps({'epoch': trainer.epoch + 1, **r}) + '\n')
        trainer.crop_records.clear()

    def validate(self):
        if self.stage_c['role'] == 'auxiliary':
            return {}, 0.0
        return super().validate()

    def final_eval(self):
        if self.stage_c['role'] != 'auxiliary':
            return super().final_eval()
