import unittest
from pathlib import Path
import random

import numpy as np
import torch

from baseline.launch import candidate_batches
from baseline.preflight import validate_memory_limit
from baseline.smoke import gradient_report
from baseline.train import dataset_paths, make_epoch_row, restore_rng, rng_snapshot


class EntrypointTests(unittest.TestCase):
    def test_candidate_batches_only_divide_effective_eight(self):
        self.assertEqual(candidate_batches(), (4, 2, 1))

    def test_fixed_fold_paths(self):
        train, val = dataset_paths()
        self.assertEqual(train[2], Path('/root/autodl-tmp/aic/splits/v1/train.txt'))
        self.assertEqual(val[2], Path('/root/autodl-tmp/aic/splits/v1/val.txt'))
        self.assertEqual(train[0], val[0])
        self.assertEqual(train[1], val[1])

    def test_epoch_row_includes_each_class(self):
        row = make_epoch_row(1, 0.7, {'mIoU': 0.2, 'pixel_accuracy': 0.4,
                                      'per_class_iou': [0.1] * 8}, 0.0001,
                             1000, 1200, 2.0, 3.0)
        self.assertEqual(row['val_mIoU'], 0.2)
        self.assertEqual(row['iou_agricultural_land'], 0.1)
        self.assertEqual(row['peak_reserved_mib'], 1200)

    def test_rng_and_loader_generator_resume_exactly(self):
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        generator = torch.Generator().manual_seed(5)
        state = rng_snapshot(generator)
        expected = (random.random(), np.random.rand(), torch.rand(1).item(),
                    torch.rand(1, generator=generator).item())
        restore_rng(state, generator)
        actual = (random.random(), np.random.rand(), torch.rand(1).item(),
                  torch.rand(1, generator=generator).item())
        self.assertEqual(expected, actual)

    def test_smoke_rejects_nonfinite_gradients(self):
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.full_like(model.weight, float('nan'))
        with self.assertRaises(FloatingPointError):
            gradient_report(model)

    def test_two_gib_container_memory_is_rejected_before_model_build(self):
        with self.assertRaises(RuntimeError):
            validate_memory_limit(2 * 2**30)
        validate_memory_limit(3 * 2**30)


if __name__ == '__main__':
    unittest.main()
