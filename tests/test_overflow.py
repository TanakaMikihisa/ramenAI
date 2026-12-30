import unittest

import numpy as np
from compact import decode


class OverflowTests(unittest.TestCase):
    def test_all_seeds(self):
        # Pythonの多倍長整数で下位64ビットを求め、符号付きに変換する。
        expected = [[(i**n + 2**63) % 2**64 - 2**63 for n in range(11, 19)]
                    for i in range(256)]
        np.testing.assert_array_equal(decode(range(256)),
                                      np.array(expected).reshape(-1, 2) / 2.**63)
