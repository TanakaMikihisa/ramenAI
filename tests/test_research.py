import unittest
from hashlib import sha256
from pathlib import Path

from PIL import Image
import main as research


class ResearchTests(unittest.TestCase):
    def test_v3(self):
        root = Path(research.__file__).parent
        weights = (root / "research-v3.bin").read_bytes()
        self.assertEqual(len(weights), 89)
        self.assertEqual(sha256(weights).hexdigest(),
                         "9018a74e45d197a1c600e02f1ca6fae9285ec1216304c1890fa74c435ab0856b")
        for name, label in [("02", "jiro"), ("03", "iekei"), ("06", "tonkotsu")]:
            with Image.open(root / "challenge/data/photos" / (name + ".jpg")) as im:
                self.assertEqual(research.predict(im, weights), label)
                with self.assertRaises(ValueError):
                    research.predict(im, bytes(22))
