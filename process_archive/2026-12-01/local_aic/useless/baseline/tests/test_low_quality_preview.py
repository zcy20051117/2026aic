import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from baseline.low_quality_preview import degrade_image, select_samples


class LowQualityPreviewTests(unittest.TestCase):
    def test_degradation_preserves_geometry_and_is_repeatable(self):
        image = np.full((128, 128, 3), 160, dtype=np.uint8)
        image[32:96, 32:96] = (80, 130, 210)
        original = image.copy()
        medium = degrade_image(image, "medium", seed=12)
        heavy = degrade_image(image, "heavy", seed=12)

        self.assertEqual(medium.shape, image.shape)
        self.assertEqual(heavy.shape, image.shape)
        self.assertEqual(medium.dtype, np.uint8)
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(heavy, degrade_image(image, "heavy", seed=12))
        self.assertLess(float(heavy.mean()), float(medium.mean()))
        self.assertLess(float(medium.mean()), float(image.mean()))

    def test_v2_is_darker_and_softer_than_v1(self):
        rng = np.random.default_rng(4)
        image = rng.integers(70, 220, (256, 256, 3), dtype=np.uint8)
        old = degrade_image(image, "heavy", seed=8, profile="v1")
        stronger = degrade_image(image, "heavy", seed=8, profile="v2")
        old_gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY)
        stronger_gray = cv2.cvtColor(stronger, cv2.COLOR_BGR2GRAY)
        self.assertLess(float(stronger_gray.mean()), float(old_gray.mean()))
        self.assertLess(float(cv2.Laplacian(stronger_gray, cv2.CV_64F).var()),
                        float(cv2.Laplacian(old_gray, cv2.CV_64F).var()))

    def test_selection_covers_scenes_and_balances_severity(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            mask_dir = Path(temporary)
            names = []
            for index, class_id in enumerate((5, 7, 4, 2, 8)):
                for variant in range(2):
                    name = f"{index}_{variant}.png"
                    names.append(name)
                    mask = np.full((32, 32), class_id, dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(mask_dir / name), mask))

            samples = select_samples(names, mask_dir, per_group=2)
            self.assertEqual(len(samples), 10)
            self.assertEqual({sample["name"] for sample in samples}, set(names))
            self.assertEqual({sample["category"] for sample in samples},
                             {"barren", "agricultural", "water", "building", "vehicle"})
            for category in {sample["category"] for sample in samples}:
                self.assertEqual(
                    {sample["severity"] for sample in samples if sample["category"] == category},
                    {"medium", "heavy"},
                )


if __name__ == "__main__":
    unittest.main()
