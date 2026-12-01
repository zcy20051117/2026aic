import sys
import unittest
from pathlib import Path


STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT))

from smoke_test_sam3 import select_uniform_smoke_names


class SmokeSelectionTest(unittest.TestCase):
    def test_select_uniform_smoke_names_is_ordered_distinct_and_deterministic(self):
        names = [f"{index:04d}.png" for index in range(1399)]
        selected = select_uniform_smoke_names(names, 16)
        self.assertEqual(len(selected), 16)
        self.assertEqual(selected, sorted(selected))
        self.assertEqual(len(set(selected)), 16)
        self.assertEqual(selected, select_uniform_smoke_names(names, 16))
        self.assertEqual(selected[0], "0000.png")
        self.assertEqual(selected[-1], "1398.png")

    def test_selection_rejects_test1_paths(self):
        with self.assertRaisesRegex(ValueError, "Test1"):
            select_uniform_smoke_names(["test_1/images/0001.png"], 1)


if __name__ == "__main__":
    unittest.main()
