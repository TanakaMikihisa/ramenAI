import unittest

import numpy as np
from PIL import Image
from dataset import load, photo, samples
from evaluate import score
from compact import LABELS, predict
from train import fit


class RotationTests(unittest.TestCase):
    def test_quarter_turns(self):
        rows = load()
        weights = fit(samples([r for r in rows if r["fold"] != 1]))
        row = next(r for r in rows if r["fold"] == 1)
        matrices, times = score([row], weights, (0, 90, 180, 270))
        self.assertEqual(len(times), 4)
        image = photo(row)
        for matrix in matrices:
            expected = np.zeros((3, 3), dtype=int)
            expected[LABELS.index(row["label"]), LABELS.index(predict(image, weights))] = 1
            np.testing.assert_array_equal(matrix, expected)
            image = image.transpose(Image.Transpose.ROTATE_90)
