import unittest

import torch

from baseline.tta import brightness_normalized, predict_all_modes


class EquivariantSegmentor:
    def encode_decode(self, images, metas):
        return torch.cat((images[:, :1], -images[:, :1]), dim=1)


class TTATests(unittest.TestCase):
    def test_brightness_is_applied_before_normalization(self):
        image = torch.zeros(1, 3, 2, 2)
        actual = brightness_normalized(image, 0.9)
        means = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        stds = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        expected = (means * 0.9 - means) / stds
        self.assertTrue(torch.allclose(actual, expected.expand_as(actual), atol=1e-6))

    def test_flip_predictions_are_inverted_before_averaging(self):
        image = torch.tensor([[[[-2., -1., 1.], [2., 3., -3.]]]])
        results = predict_all_modes(EquivariantSegmentor(), image, [{}])
        expected = (image[:, 0] < 0).long()
        self.assertTrue(torch.equal(results["plain"], expected))
        self.assertTrue(torch.equal(results["flips"], expected))

    def test_all_modes_preserve_shape_and_class_range(self):
        image = torch.zeros(2, 3, 3, 4)
        results = predict_all_modes(EquivariantSegmentor(), image, [{}, {}])
        self.assertEqual(set(results), {"plain", "flips", "flips_brightness"})
        for value in results.values():
            self.assertEqual(tuple(value.shape), (2, 3, 4))
            self.assertTrue(((value == 0) | (value == 1)).all())


if __name__ == "__main__":
    unittest.main()
