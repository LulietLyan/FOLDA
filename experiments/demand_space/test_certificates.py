"""Check the modular shortcuts against small exact examples."""
import unittest
from attention import prove, residue, PRIME

try:
    import numpy as np
except ImportError:
    np = None


class QueryTest(unittest.TestCase):
    def test_prefix(self):
        self.assertEqual((residue(-0.25)*4) % PRIME, PRIME-1)
        self.assertEqual(prove([(0,0),(1,0),(0,1),(2,3)], [(1,),(0,),(1,),(0,)]), (6,2))

    def test_shortcut_must_decline(self):
        k = [(0,0),(1,0),(0,1),(1,1)]
        v = [(0,),(1,),(0,),(1,)]
        with self.assertRaises(ArithmeticError):
            prove(k,v)
        with self.assertRaises(ArithmeticError):
            prove(k[:3],v[:3],1)
        with self.assertRaises(ArithmeticError):
            prove(k[:3],[(1,)]*3)
        with self.assertRaises(ArithmeticError):
            prove([(0,0),(1,0),(2,0)],v[:3])
        with self.assertRaises(ValueError):
            prove(k[:2],[(0,),(float("nan"),)])


@unittest.skipUnless(np is not None, "requires NumPy")
class WeightTest(unittest.TestCase):
    def test_bf16(self):
        from weights import residues
        bits = np.array([0,1,127,128,0x8000,0x8001,0x3f80,0xbf80,0x7f7f],np.uint16)
        exact = [residue(float(x)) for x in (bits.astype(np.uint32)<<16).view(np.float32)]
        self.assertEqual(residues(bits,PRIME).tolist(),exact)
        with self.assertRaises(ValueError):
            residues(np.array([0x7f80],np.uint16),PRIME)

    def test_minor(self):
        from weights import certificate
        bits = np.eye(65,dtype=np.uint16)*0x3f80
        bits[0,1] = bits[60,0] = bits[10,64] = 0xbf00
        self.assertEqual(certificate(bits)[0],PRIME)
        bits[31] = bits[0]
        with self.assertRaises(ArithmeticError):
            certificate(bits)


if __name__=="__main__":
    unittest.main()
