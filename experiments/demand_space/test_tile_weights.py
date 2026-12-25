"""Independent checks of the exact minor filter and rational fallback."""
from itertools import permutations
from math import prod
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None,"requires NumPy")
class ScreenTest(unittest.TestCase):
    def test_determinants(self):
        from tile_weights import det4, P
        values = np.random.default_rng(127).integers(-50,51,size=(32,4,4))
        bits = (values.astype("<f4").view("<u4")>>16).astype("<u2")
        expected = []
        for block in values.tolist():
            det = 0
            for order in permutations(range(4)):
                inv = sum(x>y for i,x in enumerate(order) for y in order[i+1:])
                det += (-1)**inv*prod(block[i][j] for i,j in enumerate(order))
            expected.append(det % P)
        self.assertEqual(list(det4(bits)),expected)

    def test_later_and_exact(self):
        from tile_weights import screen
        w = np.zeros((8,128),dtype=np.float32)
        w[:4,:4] = np.eye(4)
        w[:4,72:76] = np.eye(4)
        w[4:,:4] = 1
        w[4:,64::16] = np.eye(4)  # every disjoint minor fails, rank is four
        bits = (w.view("<u4")>>16).astype("<u2")
        self.assertEqual(screen(bits),[4,1,1,0,1,0,0,1])
        bits[5,100] = 0x7f80
        with self.assertRaises(ValueError):
            screen(bits)


if __name__=="__main__":
    unittest.main()
