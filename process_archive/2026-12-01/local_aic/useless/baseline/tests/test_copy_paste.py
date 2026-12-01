import random
import unittest

import torch

from baseline.copy_paste import BarrenCopyPasteDataset, paste_barren_patch


class CopyPasteTests(unittest.TestCase):
    def test_pastes_only_barren_on_background_or_agriculture(self):
        recipient_image = torch.zeros((3, 4, 4))
        recipient_mask = torch.tensor([[[0, 6, 255, 1], [2, 0, 6, 3],
                                        [0, 0, 0, 0], [0, 0, 0, 0]]])
        donor_image = torch.ones((3, 4, 4))
        donor_mask = torch.tensor([[[4, 4, 4, 4], [4, 5, 4, 4],
                                    [0, 0, 0, 0], [0, 0, 0, 0]]])
        image, mask, count = paste_barren_patch(
            recipient_image, recipient_mask, donor_image, donor_mask,
            source_top_left=(0, 0), dest_top_left=(0, 0), patch_size=4,
            min_pixels=1,
        )
        self.assertEqual(count, 3)
        self.assertEqual(mask[0, 0].tolist(), [4, 4, 255, 1])
        self.assertEqual(mask[0, 1].tolist(), [2, 0, 4, 3])
        self.assertEqual(recipient_mask[0, 0].tolist(), [0, 6, 255, 1])
        self.assertTrue(torch.all(image[:, 0, :2] == 1))
        self.assertTrue(torch.all(image[:, 0, 2:] == 0))

    def test_fails_closed_when_too_few_pixels_fit(self):
        image = torch.zeros((3, 2, 2))
        mask = torch.full((1, 2, 2), 255)
        donor = torch.ones((3, 2, 2))
        donor_mask = torch.full((1, 2, 2), 4)
        result_image, result_mask, count = paste_barren_patch(
            image, mask, donor, donor_mask, (0, 0), (0, 0), 2, 1,
        )
        self.assertEqual(count, 0)
        self.assertTrue(torch.equal(result_image, image))
        self.assertTrue(torch.equal(result_mask, mask))

    def test_dataset_uses_only_supplied_train_donor_pool(self):
        class TinyDataset:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                image = torch.full((3, 4, 4), float(index))
                mask = torch.full((1, 4, 4), 4 if index else 0)
                return image, mask, f"train_{index}.png"

        data = BarrenCopyPasteDataset(TinyDataset(), barren_indices=(1,),
                                      probability=1, patch_size=2, min_pixels=1,
                                      rng=random.Random(42))
        image, mask, name = data[0]
        self.assertEqual(name, "train_0.png")
        self.assertGreater(int((mask == 4).sum()), 0)
        self.assertGreater(float(image.sum()), 0)


if __name__ == "__main__":
    unittest.main()
