import unittest

from baseline.rare_train import barren_selection_score, validate_split_pools


class RareTrainTests(unittest.TestCase):
    def test_selects_by_barren_not_mean_iou(self):
        self.assertEqual(barren_selection_score({"mIoU": 0.80,
            "per_class_iou": [0.8, 0.8, 0.8, 0.8, 0.49, 0.8, 0.8, 0.8]}), 0.49)
        with self.assertRaises(ValueError):
            barren_selection_score({"per_class_iou": [0.8] * 4 + [None] * 4})

    def test_fixed_split_never_overlaps_validation(self):
        self.assertEqual(validate_split_pools(["a", "b"], ["c"],
                         (0,), (1,)), None)
        with self.assertRaises(ValueError):
            validate_split_pools(["a", "b"], ["b"], (0,), (1,))


if __name__ == "__main__":
    unittest.main()
