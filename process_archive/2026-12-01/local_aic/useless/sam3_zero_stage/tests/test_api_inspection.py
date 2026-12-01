import sys
import unittest
from pathlib import Path


STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT))

from inspect_sam3_api import summarize_value


class NestedValue:
    def __init__(self):
        self.logits = FakeTensor([[0.0, 1.0], [2.0, 3.0]])
        self.score_semantics = "mask logits"


class FakeTensor:
    def __init__(self, values):
        self.values = values
        self.shape = (2, 2)
        self.dtype = "float32"

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        import numpy as np

        return np.asarray(self.values, dtype=np.float32)


class InspectApiTest(unittest.TestCase):
    def test_summarize_value_records_nested_tensor_shape_range_and_semantics(self):
        summary = summarize_value(NestedValue())
        self.assertEqual(summary["type"], "NestedValue")
        self.assertEqual(summary["attributes"]["logits"]["shape"], [2, 2])
        self.assertEqual(summary["attributes"]["logits"]["dtype"], "float32")
        self.assertEqual(summary["attributes"]["logits"]["min"], 0.0)
        self.assertEqual(summary["attributes"]["logits"]["max"], 3.0)
        self.assertEqual(summary["attributes"]["score_semantics"], "mask logits")


if __name__ == "__main__":
    unittest.main()
