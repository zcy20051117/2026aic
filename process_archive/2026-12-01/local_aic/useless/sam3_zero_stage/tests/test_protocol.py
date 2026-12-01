import sys
import unittest
from pathlib import Path

import numpy as np


STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT))

from evaluate_sam3_zero import (
    FIXED_PROMPTS,
    select_run_names,
    fuse_score_maps,
    same_identity,
    validated_cached_prediction,
    validate_prediction,
    validate_runtime_settings,
)


class ProtocolTest(unittest.TestCase):
    def test_select_run_names_uses_uniform_smoke_and_all_formal(self):
        names = [f"{index:04d}.png" for index in range(1399)]
        smoke = select_run_names(names, "smoke", 16)
        self.assertEqual(len(smoke), 16)
        self.assertEqual(smoke[0], "0000.png")
        self.assertEqual(smoke[-1], "1398.png")
        self.assertEqual(select_run_names(names, "formal", 16), names)

    def test_select_run_names_rejects_wrong_formal_count(self):
        with self.assertRaisesRegex(ValueError, "1399"):
            select_run_names(["0000.png"], "formal", 16)

    def test_validated_cached_prediction_accepts_only_1024_official_uint8_png(self):
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prediction.png"
            Image.fromarray(np.ones((1024, 1024), dtype=np.uint8)).save(path)
            loaded = validated_cached_prediction(path)
            self.assertEqual(loaded.shape, (1024, 1024))
            Image.fromarray(np.zeros((1024, 1024), dtype=np.uint8)).save(path)
            self.assertIsNone(validated_cached_prediction(path))

    def test_runtime_settings_match_official_cuda_inference(self):
        validate_runtime_settings("bfloat16", "enabled", 0.0, "one_batched_call_8_concepts")
        with self.assertRaises(ValueError):
            validate_runtime_settings("float32", "disabled", 0.5, "sequential_single_concept_calls")

    def test_fixed_prompt_order_is_the_frozen_eight_class_protocol(self):
        self.assertEqual(
            [entry["prompt"] for entry in FIXED_PROMPTS],
            [
                "background",
                "building",
                "road",
                "water",
                "barren land",
                "vegetation",
                "agricultural land",
                "vehicle",
            ],
        )
        self.assertEqual([entry["official_id"] for entry in FIXED_PROMPTS], list(range(1, 9)))

    def test_fuse_score_maps_uses_argmax_and_converts_internal_ids_to_official_ids(self):
        scores = np.zeros((8, 2, 2), dtype=np.float32)
        scores[3, 0, 0] = 2.0
        scores[7, 0, 1] = 4.0
        scores[1, 1, 0] = 3.0
        prediction = fuse_score_maps(scores)
        np.testing.assert_array_equal(prediction, np.array([[4, 8], [2, 1]], dtype=np.uint8))

    def test_prediction_validation_rejects_non_official_ids(self):
        with self.assertRaisesRegex(ValueError, "1..8"):
            validate_prediction(np.array([[0, 9]], dtype=np.uint8), (1, 2))

    def test_changed_identity_disallows_resume(self):
        expected = {
            "model_sha": "m",
            "prompt_sha": "p",
            "fusion_sha": "f",
            "runtime_sha": "r",
            "split_sha": "s",
        }
        self.assertTrue(same_identity(expected, dict(expected)))
        changed = dict(expected, runtime_sha="different")
        self.assertFalse(same_identity(expected, changed))


if __name__ == "__main__":
    unittest.main()
