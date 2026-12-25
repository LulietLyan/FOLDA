import unittest

from supplement import coverage, crossover


class SupplementTests(unittest.TestCase):
    def test_equal_latency(self):
        self.assertEqual(crossover(0,1,1,1),(None,None))
        self.assertEqual(crossover(2,1,1,1),(1,None))
        self.assertEqual(crossover(1,1,1,1),(1,None))

    def test_lower_latency(self):
        self.assertEqual(crossover(4,0,3,1),(1,None))
        self.assertEqual(crossover(0,7,3,1),(4,None))
        self.assertEqual(crossover(0,8,3,1),(4,None))

    def test_higher_latency(self):
        self.assertEqual(crossover(7,0,1,3),(1,3))
        self.assertEqual(crossover(8,0,1,3),(1,4))
        self.assertEqual(crossover(1,0,1,3),(None,None))
        self.assertEqual(crossover(0,3,1,3),(None,None))

    def test_catalog(self):
        self.assertEqual(len(coverage()),100)


if __name__ == "__main__":
    unittest.main()
