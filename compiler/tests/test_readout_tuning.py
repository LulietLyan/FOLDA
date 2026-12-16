"""The tuner shares a mode across modules, never weights or reconstructions."""
from statistics import median
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None,"requires PyTorch")
class TunerTest(unittest.TestCase):
    def test_transfer(self):
        from folda.demand import Statistics
        from folda.demand_groups import ReadoutSearch
        from folda.readout_tuning import ReadoutTuner
        with torch.inference_mode():
            x = torch.arange(32).float().view(8,4)
            def search(rows):
                module = Statistics(torch.tensor(rows,dtype=torch.double),(False,)*3,None).eval()
                return ReadoutSearch(module,vector_plans=True)
            a = search([[1,0,0,0,2],[0,1,0,0,4],[1,1,0,0,5]])
            b = search([[0,0,1,0,0],[0,0,2,0,2],[0,0,0,1,4]])
            c = search([[1,0,0,0,2],[0,1,0,0,4],[0,0,1,0,5]])
            tuner = ReadoutTuner()
            mode,times = tuner.select(a,x)
            self.assertEqual(set(times),{"direct","basis","vectors","split"})
            self.assertEqual(mode,min(times,key=lambda k:median(times[k][5:])))
            self.assertEqual(tuner.select(b,x),(mode,{}))
            torch.testing.assert_close(tuner.build(b,x)(x),b.module(x),atol=0,rtol=0)
            self.assertEqual(set(tuner.select(c,x)[1]),{"direct","vectors"})
            # A change to the allowed kernels must invalidate even a usable cached mode.
            matrix_only = ReadoutSearch(c.module,share=False)
            self.assertEqual(set(tuner.select(matrix_only,x)[1]),{"direct"})
            self.assertEqual(tuner.select(matrix_only,x),("direct",{}))
            self.assertTrue(tuner.select(b,x[:4])[1])
            with self.assertRaises(ValueError):
                tuner.select(b,x.double())


if __name__=="__main__":
    unittest.main()
