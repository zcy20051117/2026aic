import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from baseline.data import AICDataset, raw_mask_to_target


class DataTests(unittest.TestCase):
    def test_raw_labels_map_to_eight_classes_and_ignore(self):
        raw = np.array([[0, 1, 7, 8]], dtype=np.uint8)
        np.testing.assert_array_equal(
            raw_mask_to_target(raw),
            np.array([[255, 0, 6, 7]], dtype=np.uint8),
        )
        with self.assertRaises(ValueError):
            raw_mask_to_target(np.array([[9]], dtype=np.uint8))

    def test_dataset_uses_split_names_and_preserves_resolution(self):
        # OpenCV on Windows cannot reliably read/write a non-ASCII temp path.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
            root = Path(temporary)
            images, masks = root / "images", root / "masks"
            images.mkdir()
            masks.mkdir()
            name = "0002.png"
            cv2.imwrite(str(images / name), np.zeros((1024, 1024, 3), np.uint8))
            cv2.imwrite(str(masks / name), np.full((1024, 1024), 7, np.uint8))
            split = root / "val.txt"
            split.write_text(name + "\n", encoding="utf-8")
            dataset = AICDataset(images, masks, split)
            image, target, returned_name = dataset[0]
            self.assertEqual(returned_name, name)
            self.assertEqual(tuple(image.shape), (3, 1024, 1024))
            self.assertEqual(tuple(target.shape), (1, 1024, 1024))
            self.assertEqual(int(target[0, 0, 0]), 6)


if __name__ == "__main__":
    unittest.main()
