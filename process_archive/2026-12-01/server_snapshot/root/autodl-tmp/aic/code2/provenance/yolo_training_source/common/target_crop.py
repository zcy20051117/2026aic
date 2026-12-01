from __future__ import annotations

from collections import Counter
from copy import deepcopy
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from common.improvements import PairedRandomRotate90


def target_fraction(mask, class_index: int) -> float:
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    valid = np.count_nonzero(mask != 255)
    return float(np.count_nonzero(mask == class_index) / valid) if valid else 0.0


def crop_around_target(labels: dict, class_index: int, size: int, output_size: int) -> dict:
    """Sample a target pixel uniformly; copy before touching any cached image."""
    labels = deepcopy(labels)
    mask = labels['semantic_mask']
    h, w = mask.shape
    if min(h, w) < size:
        raise ValueError('Image is smaller than the fixed target crop')
    positions = np.flatnonzero(mask == class_index)
    if not len(positions):
        raise ValueError('Target class absent')
    y, x = divmod(int(positions[random.randrange(len(positions))]), w)
    top, left = min(max(y - size // 2, 0), h - size), min(max(x - size // 2, 0), w - size)
    labels['img'] = cv2.resize(labels['img'][top:top + size, left:left + size],
                               (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    labels['semantic_mask'] = cv2.resize(mask[top:top + size, left:left + size],
                                         (output_size, output_size), interpolation=cv2.INTER_NEAREST)
    labels['ori_shape'] = labels['resized_shape'] = (output_size, output_size)
    labels['ratio_pad'] = (1.0, 1.0)
    return labels


class TargetCropDataset(Dataset):
    """Only explicitly marked extra visits are cropped. Metadata travels with consumed batches."""

    def __init__(self, dataset, options: dict, class_index: int, rotate90_p: float = 0.0):
        self.dataset = dataset
        self.options = dict(options)
        self.class_index = class_index
        self.rotate90_p = rotate90_p

    def close_mosaic(self, hyp):
        # Ultralytics rebuilds transforms near the end even when mosaic is already off.
        self.dataset.close_mosaic(hyp)
        if self.rotate90_p:
            self.dataset.transforms.insert(-1, PairedRandomRotate90(self.rotate90_p))

    def __getattr__(self, name):
        if name == 'dataset':
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, visit):
        index, extra = visit if isinstance(visit, tuple) else (visit, False)
        raw = self.dataset.get_image_and_label(index)
        before = target_fraction(raw['semantic_mask'], self.class_index)
        record = {'index': int(index), 'extra': bool(extra), 'cropped': False,
                  'attempts': 0, 'before': before, 'after': 0.0, 'reason': ''}
        result = None
        if extra:
            reason = ('target_absent' if before == 0 else
                      'image_too_small' if min(raw['semantic_mask'].shape) < self.options['size'] else '')
            if not reason:
                for attempt in range(1, self.options['max_attempts'] + 1):
                    labels = crop_around_target(raw, self.class_index, self.options['size'], self.dataset.imgsz)
                    candidate = self.dataset.transforms(labels)
                    record['attempts'] = attempt
                    fraction = target_fraction(candidate['semantic_mask'], self.class_index)
                    if fraction >= self.options['min_fraction']:
                        result = candidate
                        record['cropped'] = True
                        break
                reason = 'post_augmentation_fraction_below_minimum' if result is None else ''
            record['reason'] = reason
        if result is None:
            result = self.dataset.transforms(deepcopy(raw))
        record['after'] = target_fraction(result['semantic_mask'], self.class_index)
        result['crop_audit'] = record
        return result


def summarize_visits(records: list[dict], size: int, extra_count: int) -> dict:
    base = [r['index'] for r in records if not r['extra']]
    extra = [r for r in records if r['extra']]
    extra_indices = [r['index'] for r in extra]
    counts = Counter(r['index'] for r in records)
    if sorted(base) != list(range(size)) or len(extra) != extra_count or len(set(extra_indices)) != extra_count:
        raise RuntimeError('Consumed epoch violates base coverage or unique extra count')
    if not set(extra_indices).issubset(set(base)) or max(counts.values()) > 2:
        raise RuntimeError('Invalid extra indices or repeated visits')
    cropped = [r for r in extra if r['cropped']]
    fallback = [r for r in extra if not r['cropped']]
    return {'samples': len(records), 'base_full_images': len(base), 'extra_visits': len(extra),
            'actual_crops': len(cropped), 'fallbacks': len(fallback),
            'fallback_rate': len(fallback) / max(len(extra), 1),
            'fallback_reasons': dict(Counter(r['reason'] for r in fallback)),
            'unique_original_images': len(counts), 'repeated_images': sum(v == 2 for v in counts.values()),
            'max_occurrences': max(counts.values()),
            'extra_mean_fraction_before': float(np.mean([r['before'] for r in extra])) if extra else 0.0,
            'extra_mean_fraction_after': float(np.mean([r['after'] for r in extra])) if extra else 0.0,
            'crop_mean_fraction_after': float(np.mean([r['after'] for r in cropped])) if cropped else None}
