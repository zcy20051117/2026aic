"""Probability fusion and checked, atomic artifact I/O (no model imports)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import warnings
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def safe_names(names):
    if not names or len(set(names)) != len(names):
        raise ValueError('Expected nonempty, unique image names')
    if any(Path(n).name != n or '/' in n or '\\' in n or not n.endswith('.png') for n in names):
        raise ValueError('Expected PNG basenames only')


def check_probability(prob):
    if prob.shape != (8, 1024, 1024) or prob.dtype != np.float32:
        raise ValueError(f'Expected float32 [8,1024,1024], got {prob.shape} {prob.dtype}')
    if not np.isfinite(prob).all() or prob.min() < -1e-6 or prob.max() > 1.000001:
        raise ValueError('Invalid probability values')
    error = float(np.max(np.abs(prob.sum(axis=0) - 1)))
    if error > 1e-3:
        raise ValueError(f'Probabilities are materially unnormalized: max sum error {error}')
    if error > 2e-6 or prob.min() < 0 or prob.max() > 1:
        warnings.warn(f'Minor probability roundoff recorded; max sum error={error:.3g}. Values are unchanged.',
                      RuntimeWarning, stacklevel=2)


def fuse_probabilities(sam, dino, sam_weight=0.6):
    check_probability(sam)
    check_probability(dino)
    if not 0 <= sam_weight <= 1:
        raise ValueError('Invalid SAM weight')
    return np.float32(sam_weight) * sam + np.float32(1 - sam_weight) * dino


def official_mask(prob):
    return (prob.argmax(axis=0) + 1).astype(np.uint8)


def encode_mask(mask):
    if mask.shape != (1024, 1024) or mask.dtype != np.uint8 or mask.min() < 1 or mask.max() > 8:
        raise ValueError('Expected uint8 [1024,1024] with official IDs 1..8')
    out = io.BytesIO()
    Image.fromarray(mask).save(out, format='PNG')
    return out.getvalue()


def verify_zip(path, names):
    safe_names(names)
    with zipfile.ZipFile(path) as z:
        actual = z.namelist()
        if len(actual) != len(names) or len(set(actual)) != len(actual) or set(actual) != set(names):
            raise ValueError(f'Wrong mask names or duplicates in {path}')
        for name in names:
            payload = z.read(name)  # also verifies CRC
            with Image.open(io.BytesIO(payload)) as im:
                if im.mode != 'L' or im.size != (1024, 1024):
                    raise ValueError(f'Wrong mask format: {name}')
                mask = np.asarray(im)
                if mask.min() < 1 or mask.max() > 8:
                    raise ValueError(f'Wrong official IDs: {name}')
    return len(names)


def merge_shards(shards, destination, names):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_name(destination.name + '.part')
    # An interrupted final assembly is reconstructed from verified shards.
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as out:
        seen = set()
        for shard, expected in shards:
            verify_zip(shard, expected)
            with zipfile.ZipFile(shard) as src:
                for name in expected:
                    if name in seen:
                        raise ValueError(f'Duplicate mask {name}')
                    out.writestr(name, src.read(name))
                    seen.add(name)
    verify_zip(partial, names)
    os.replace(partial, destination)
