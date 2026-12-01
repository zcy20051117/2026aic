import sys
import unittest
from pathlib import Path

import numpy as np


STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT))

from metrics_adapter import per_image_metrics


class MetricsAdapterTest(unittest.TestCase):
    def test_per_image_metrics_ignores_gt_zero_and_uses_nan_for_absent_gt_class(self):
        gt = np.array([[0, 1], [2, 2]], dtype=np.uint8)
        pred = np.array([[8, 1], [2, 1]], dtype=np.uint8)
        row = per_image_metrics("example.png", gt, pred)
        self.assertEqual(row["filename"], "example.png")
        self.assertAlmostEqual(row["pixel_accuracy"], 2 / 3)
        self.assertAlmostEqual(row["background_iou"], 0.5)
        self.assertAlmostEqual(row["building_iou"], 0.5)
        self.assertTrue(np.isnan(row["road_iou"]))
        self.assertAlmostEqual(row["mean_present_class_iou"], 0.5)


if __name__ == "__main__":
    unittest.main()
