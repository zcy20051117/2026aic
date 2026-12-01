import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from baseline.rare_sampling import BarrenQuotaSampler, classify_barren_indices


class RareSamplingTests(unittest.TestCase):
    def test_classification_uses_raw_barren_id_and_only_training_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, label in (("train_a.png", 5), ("train_b.png", 4),
                                ("val.png", 5)):
                ok, encoded = cv2.imencode(".png", np.full((4, 4), label, np.uint8))
                self.assertTrue(ok)
                (root / name).write_bytes(encoded.tobytes())
            barren, other = classify_barren_indices(root, ["train_a.png", "train_b.png"])
            self.assertEqual(barren, (0,))
            self.assertEqual(other, (1,))

    def test_exact_quota_replacement_and_reproducibility(self):
        sampler = BarrenQuotaSampler(tuple(range(2)), tuple(range(2, 10)),
                                     total=10, barren_fraction=0.3, seed=42)
        sampler.set_epoch(0)
        first = list(sampler)
        self.assertEqual(len(first), 10)
        self.assertEqual(sum(index < 2 for index in first), 3)
        self.assertEqual(first, list(sampler))
        twin = BarrenQuotaSampler((0, 1), tuple(range(2, 10)), 10, 0.3, 42)
        twin.set_epoch(0)
        self.assertEqual(first, list(twin))
        sampler.set_epoch(1)
        self.assertNotEqual(first, list(sampler))
        self.assertLess(len(set(index for index in first if index < 2)), 3)

    def test_rejects_overlapping_pools(self):
        with self.assertRaises(ValueError):
            BarrenQuotaSampler((0, 1), (1, 2), 3, 0.3, 42)


if __name__ == "__main__":
    unittest.main()
