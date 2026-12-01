import unittest

import numpy as np

from baseline.scene_shortlist import candidate_group, feature_distance, diverse_top


class SceneShortlistTests(unittest.TestCase):
    def test_scene_gate_uses_training_mask_content(self):
        ratios = np.zeros(9, dtype=np.float32)
        ratios[7] = 0.21
        self.assertEqual(candidate_group(ratios), "agricultural")
        ratios[7], ratios[5] = 0.0, 0.06
        self.assertEqual(candidate_group(ratios), "barren")
        ratios[5] = 0.04
        self.assertIsNone(candidate_group(ratios))

    def test_identical_feature_is_closer_than_distinct_scene(self):
        base = {"mask": np.array([0.8, 0.2], np.float32),
                "hist": np.array([1.0, 0.0], np.float32),
                "brightness": 80.0, "sharpness": 600.0}
        other = {"mask": np.array([0.1, 0.9], np.float32),
                 "hist": np.array([0.0, 1.0], np.float32),
                 "brightness": 150.0, "sharpness": 2400.0}
        self.assertEqual(feature_distance(base, base), 0.0)
        self.assertGreater(feature_distance(base, other), 0.3)

    def test_contact_sheet_selection_avoids_adjacent_patches(self):
        ranked = [{"name": f"{number:04d}.png"} for number in (10, 11, 12, 40, 80)]
        self.assertEqual([row["name"] for row in diverse_top(ranked, 3, gap=8)],
                         ["0010.png", "0040.png", "0080.png"])


if __name__ == "__main__":
    unittest.main()
