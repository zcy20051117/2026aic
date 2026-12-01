import unittest

import torch

from baseline.metrics import update_confusion, summarize_confusion


class MetricsTests(unittest.TestCase):
    def test_ignore_does_not_enter_confusion(self):
        confusion = torch.zeros((8, 8), dtype=torch.int64)
        prediction = torch.tensor([[[0, 7], [1, 2]]])
        target = torch.tensor([[[0, 255], [1, 3]]])
        update_confusion(confusion, prediction, target)
        result = summarize_confusion(confusion)
        self.assertEqual(result["valid_pixels"], 3)
        self.assertAlmostEqual(result["pixel_accuracy"], 2 / 3)
        self.assertEqual(int(confusion[3, 2]), 1)


if __name__ == "__main__":
    unittest.main()
