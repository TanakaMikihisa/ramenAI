import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from dataset import load, photo, samples
from compact import LABELS, predict
from test import holdout
from train import fit


class ModelTests(unittest.TestCase):
    def test_public_training(self):
        rows = load()
        weights = fit(samples(rows))
        self.assertEqual(len(weights), 22)
        self.assertEqual(weights, fit(samples(rows)))
        image = photo(rows[0])
        self.assertIn(predict(image, weights), LABELS)
        for length in (0, 21, 23, 89, 248):
            with self.assertRaises(ValueError):
                predict(image, bytes(length))

    def test_regrouping(self):
        from repeat import splits
        rows = load()
        for folds in splits(rows):
            self.assertEqual(len(set(folds)), 5)
            seen = {}
            for row, fold in zip(rows, folds):
                self.assertEqual(seen.setdefault(row["group"], fold), fold)

    def test_holdout(self):
        rows = load()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                holdout(root, rows)
            for label in LABELS:
                (root / label).mkdir()
                row = next(r for r in rows if r["label"] == label)
                (root / label / "1.jpg").write_bytes(row["path"].read_bytes())
            self.assertEqual(len(holdout(root, [])), 3)
            with self.assertRaisesRegex(ValueError, "重複"):
                holdout(root, rows)
            (root / "jiro/2.jpg").write_bytes((root / "jiro/1.jpg").read_bytes())
            with self.assertRaisesRegex(ValueError, "重複"):
                holdout(root, [])
