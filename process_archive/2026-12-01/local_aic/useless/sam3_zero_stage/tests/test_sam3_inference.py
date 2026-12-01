import sys
import unittest
from pathlib import Path

import numpy as np


STAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_ROOT))

from sam3_inference import _to_numpy, aggregate_batched_prompt_outputs, prompt_score_maps


class FakeBFloat16Tensor:
    def detach(self):
        return self

    def float(self):
        return np.array([0.25, 0.75], dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        raise TypeError("Got unsupported ScalarType BFloat16")


class FakeProcessor:
    def __init__(self):
        self.set_image_calls = 0
        self.prompts = []

    def set_image(self, image):
        self.set_image_calls += 1
        return {"image": image}

    def set_text_prompt(self, prompt, state):
        self.prompts.append(prompt)
        if prompt == "background":
            # Official Sam3Processor returns N x 1 x H x W masks.
            state["masks_logits"] = np.array([[[[0.3, 0.8]]], [[[0.9, 0.1]]]], dtype=np.float32)
            state["scores"] = np.array([0.5, 0.2], dtype=np.float32)
        else:
            state["masks_logits"] = np.empty((0, 1, 1, 2), dtype=np.float32)
            state["scores"] = np.empty((0,), dtype=np.float32)
        return state


class Sam3InferenceTest(unittest.TestCase):
    def test_aggregate_batched_prompt_outputs_keeps_class_axis(self):
        masks = np.array(
            [
                [[[0.3, 0.8]], [[0.9, 0.1]]],
                [[[0.4, 0.2]], [[0.1, 0.7]]],
            ],
            dtype=np.float32,
        )
        scores = np.array([[0.5, 0.2], [0.25, 0.5]], dtype=np.float32)
        maps = aggregate_batched_prompt_outputs(masks, scores)
        np.testing.assert_allclose(maps[0], np.array([[0.18, 0.4]], dtype=np.float32))
        np.testing.assert_allclose(maps[1], np.array([[0.1, 0.35]], dtype=np.float32))

    def test_aggregate_batched_prompt_outputs_rejects_class_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Class/candidate mismatch"):
            aggregate_batched_prompt_outputs(
                np.zeros((2, 1, 1, 1), dtype=np.float32),
                np.zeros((1, 1), dtype=np.float32),
            )

    def test_to_numpy_converts_bfloat16_like_tensor_to_float_first(self):
        np.testing.assert_array_equal(
            _to_numpy(FakeBFloat16Tensor()), np.array([0.25, 0.75], dtype=np.float32)
        )

    def test_prompt_score_maps_encodes_once_and_uses_native_probability_times_score(self):
        processor = FakeProcessor()
        maps = prompt_score_maps(processor, image="image", prompts=["background", "building"])
        self.assertEqual(processor.set_image_calls, 1)
        self.assertEqual(processor.prompts, ["background", "building"])
        np.testing.assert_allclose(maps[0], np.array([[0.18, 0.4]], dtype=np.float32))
        np.testing.assert_array_equal(maps[1], np.zeros((1, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
