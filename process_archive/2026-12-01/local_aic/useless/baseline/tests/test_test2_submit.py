import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from baseline.test2_submit import expected_test2_names, prediction_to_official, validate_and_zip


class Test2SubmitTests(unittest.TestCase):
    def test_names_are_exactly_the_official_1300(self):
        names = expected_test2_names()
        self.assertEqual(len(names), 1300)
        self.assertEqual(names[0], "test2_1.png")
        self.assertIn("test2_1300.png", names)

    def test_prediction_ids_are_shifted_to_official_one_to_eight(self):
        result = prediction_to_official(np.array([[0, 4, 7]], dtype=np.uint8))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.tolist(), [[1, 5, 8]])
        with self.assertRaises(ValueError):
            prediction_to_official(np.array([[255]], dtype=np.uint8))

    def test_zip_is_flat_and_rejects_wrong_mask_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            masks = root / "masks"
            masks.mkdir()
            for name in ("test2_1.png", "test2_2.png"):
                Image.fromarray(np.full((4, 4), 5, np.uint8), mode="L").save(masks / name)
            result = validate_and_zip(masks, root / "submission.zip",
                                      ("test2_1.png", "test2_2.png"), (4, 4))
            self.assertEqual(result["entries"], 2)
            with zipfile.ZipFile(root / "submission.zip") as archive:
                self.assertEqual(set(archive.namelist()), {"test2_1.png", "test2_2.png"})
            Image.fromarray(np.zeros((4, 4), np.uint8), mode="L").save(masks / "test2_1.png")
            with self.assertRaises(ValueError):
                validate_and_zip(masks, root / "other.zip",
                                 ("test2_1.png", "test2_2.png"), (4, 4))


if __name__ == "__main__":
    unittest.main()
