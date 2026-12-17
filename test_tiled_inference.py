import unittest

import numpy as np
from tiled_inference import run_tiled_inference


def red_channel(batch):
    return batch[:, :1] - 0.5


class TileCoverageTests(unittest.TestCase):
    def test_preserves_edges_and_alignment(self):
        for h, w in [(10, 20), (256, 256), (385, 429), (384, 192)]:
            with self.subTest(shape=(h, w)):
                image = np.zeros((h, w, 3), dtype=np.uint8)
                image[::3, :, 2] = 255
                image[-1, :, 2] = image[:, -1, 2] = 255
                mask = run_tiled_inference(image, red_channel, "cpu", batch_size=2)
                np.testing.assert_array_equal(mask, image[:, :, 2])

    def test_rejects_empty_tile_interior(self):
        with self.assertRaises(ValueError):
            run_tiled_inference(np.zeros((8, 8, 3), np.uint8), red_channel, "cpu", overlap=128)
