"""Focused checks for fusion semantics and competition ZIP constraints."""
import tempfile
import unittest
from pathlib import Path
import zipfile

import numpy as np

from fusion_common import encode_mask, fuse_probabilities, merge_shards, official_mask, verify_zip


class FusionTests(unittest.TestCase):
    def test_model_weight_orientation_and_endpoints(self):
        sam = np.zeros((8, 1024, 1024), np.float32)
        dino = np.zeros_like(sam)
        sam[0], sam[1] = .8, .2
        dino[0], dino[1] = .1, .9
        # Correct 60% SAM selects class 1; accidentally reversing weights selects 2.
        self.assertTrue((official_mask(fuse_probabilities(sam, dino, .6)) == 1).all())
        self.assertTrue((official_mask(fuse_probabilities(sam, dino, .4)) == 2).all())
        np.testing.assert_array_equal(official_mask(fuse_probabilities(sam, dino, 1)), official_mask(sam))
        np.testing.assert_array_equal(official_mask(fuse_probabilities(sam, dino, 0)), official_mask(dino))

    def test_non_probability_scores_rejected(self):
        raw = np.ones((8, 1024, 1024), np.float32)
        with self.assertRaises(ValueError):
            fuse_probabilities(raw, raw)

    def test_zip_names_ids_and_merging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = []
            for i, label in enumerate([1, 8]):
                path, name = root / f'{i}.zip', f'image_{i}.png'
                with zipfile.ZipFile(path, 'w') as z:
                    z.writestr(name, encode_mask(np.full((1024, 1024), label, np.uint8)))
                shards.append((path, [name]))
            names = ['image_0.png', 'image_1.png']
            merge_shards(shards, root / 'submission.zip', names)
            self.assertEqual(verify_zip(root / 'submission.zip', names), 2)
            with self.assertRaises(ValueError):
                verify_zip(root / 'submission.zip', ['wrong.png', 'image_1.png'])
            with self.assertRaises(ValueError):
                encode_mask(np.zeros((1024, 1024), np.uint8))


if __name__ == '__main__':
    unittest.main()
