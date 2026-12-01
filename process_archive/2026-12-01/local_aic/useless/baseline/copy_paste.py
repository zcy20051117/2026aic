"""Train-only barren-pixel Copy-Paste without modifying source files."""

import random

import torch
from torch.utils.data import Dataset


def paste_barren_patch(recipient_image, recipient_target, donor_image, donor_target,
                       source_top_left, dest_top_left, patch_size=256, min_pixels=256):
    """Paste donor class-4 pixels only over recipient class 0/6 pixels."""
    if (recipient_image.ndim != 3 or donor_image.shape != recipient_image.shape
            or recipient_target.shape != donor_target.shape
            or recipient_target.shape != (1, *recipient_image.shape[1:])):
        raise ValueError("image/target tensor shapes do not match")
    height, width = recipient_target.shape[1:]
    sy, sx = source_top_left
    dy, dx = dest_top_left
    if (patch_size < 1 or min_pixels < 1 or sy < 0 or sx < 0 or dy < 0 or dx < 0
            or sy + patch_size > height or sx + patch_size > width
            or dy + patch_size > height or dx + patch_size > width):
        raise ValueError("invalid Copy-Paste patch size or position")
    donor_region = donor_target[0, sy:sy + patch_size, sx:sx + patch_size]
    recipient_region = recipient_target[0, dy:dy + patch_size, dx:dx + patch_size]
    paste_mask = (donor_region == 4) & ((recipient_region == 0) | (recipient_region == 6))
    count = int(paste_mask.sum())
    if count < min_pixels:
        return recipient_image, recipient_target, 0
    image = recipient_image.clone()
    target = recipient_target.clone()
    image_region = image[:, dy:dy + patch_size, dx:dx + patch_size]
    donor_image_region = donor_image[:, sy:sy + patch_size, sx:sx + patch_size]
    image_region[:, paste_mask] = donor_image_region[:, paste_mask]
    target_region = target[0, dy:dy + patch_size, dx:dx + patch_size]
    target_region[paste_mask] = 4
    return image, target, count


class BarrenCopyPasteDataset(Dataset):
    def __init__(self, base, barren_indices, probability=0.5, patch_size=256,
                 min_pixels=256, rng=None):
        self.base = base
        self.barren_indices = tuple(barren_indices)
        self.probability = float(probability)
        self.patch_size = int(patch_size)
        self.min_pixels = int(min_pixels)
        self.rng = rng
        if not self.barren_indices or not 0 <= self.probability <= 1:
            raise ValueError("need a nonempty training donor pool and probability in [0,1]")
        if any(index < 0 or index >= len(base) for index in self.barren_indices):
            raise ValueError("donor index is outside the training split")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, target, name = self.base[index]
        rng = self.rng if self.rng is not None else random
        if rng.random() >= self.probability:
            return image, target, name
        donor_index = rng.choice(self.barren_indices)
        if donor_index == index and len(self.barren_indices) > 1:
            donor_index = self.barren_indices[
                (self.barren_indices.index(donor_index) + 1) % len(self.barren_indices)
            ]
        donor_image, donor_target, _ = self.base[donor_index]
        height, width = target.shape[1:]
        patch = min(self.patch_size, height, width)
        barren_positions = torch.nonzero(donor_target[0] == 4)
        if len(barren_positions) == 0:
            raise RuntimeError("donor pool contains a mask without barren pixels")
        for _ in range(12):
            center = barren_positions[rng.randrange(len(barren_positions))]
            sy = min(max(int(center[0]) - patch // 2, 0), height - patch)
            sx = min(max(int(center[1]) - patch // 2, 0), width - patch)
            dy = rng.randrange(height - patch + 1)
            dx = rng.randrange(width - patch + 1)
            result_image, result_target, count = paste_barren_patch(
                image, target, donor_image, donor_target, (sy, sx), (dy, dx),
                patch, self.min_pixels,
            )
            if count:
                return result_image, result_target, name
        return image, target, name
