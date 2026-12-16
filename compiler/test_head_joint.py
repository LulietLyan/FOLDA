import unittest
from fractions import Fraction
from unittest.mock import patch

from folda.head_cost import schedules,policies,tile_frontier

try:
    import numpy as np
    import torch
    from folda.head_joint import extract,HeadCache,compile_heads
    from folda.head_space import certificate,alternatives
except ImportError:
    torch = None


class HeadPrices(unittest.TestCase):
    def test_joint_and_staged(self):
        samples = {"2.sme1":[100,2,2],"3.sme1":[100,3,3],"4.sme1":[100,4,4],
                   "2.panel4":[100,5,5],"3.panel4":[100,1,1],"4.panel4":[100,3,3]}
        picked = policies(samples,samples,4)
        self.assertEqual(picked,dict(joint="3.panel4",staged="2.sme1",rank="2.sme1",
                                     endpoints="2.sme1",independent="4.panel4"))
        valid = {k for k in samples if not k.startswith("3.")}
        self.assertEqual(policies(samples,valid,4)["joint"],"2.sme1")
        self.assertFalse(policies(samples,(),4))

    def test_frontier(self):
        self.assertEqual(tile_frontier(range(3,7),16,32),(4,6))
        self.assertEqual(tile_frontier(range(3,7),32,32),(3,4,5,6))
        self.assertEqual(tile_frontier(range(3,7),16,64),(4,6))
        self.assertEqual(tile_frontier(range(3,7),16,128),(6,))
        with self.assertRaises(ValueError):
            tile_frontier([1,2],1,0)

    def test_tile_guards(self):
        self.assertEqual(schedules(3,3,32,False,4),{"cpu1":(1,0,0,0)})
        for width in (8,16,32,64):
            p = schedules(3*width,4*width,width,True,4)
            self.assertIn("panel2",p)
            self.assertNotIn("panel4",p)
            self.assertIn("queue",p)


@unittest.skipIf(torch is None,"requires NumPy and PyTorch")
class BlockProof(unittest.TestCase):
    def test_late_counterexample(self):
        weights = np.zeros((3,5,120),dtype="f")
        weights[0,0,0] = weights[1,-1,-2] = 1
        weights[2] = weights[0]-weights[1]
        self.assertEqual(certificate(weights).width,2)
        weights[2,-1,-1] = 2.**-20
        self.assertEqual(certificate(weights).width,3)

    def test_non_dyadic_and_zero(self):
        w = np.zeros((3,2,17),dtype="f")
        self.assertEqual(certificate(w).width,0)
        self.assertEqual([p.width for p in alternatives(3,certificate(w))],[3])
        w[:,0,:] = np.array([3,1,-2],dtype="f")[:,None]
        self.assertEqual(certificate(w).decoder[1][0],Fraction(1,3))
        w[2,1,-1] = 2.**-90
        with self.assertRaises(ArithmeticError):
            certificate(w)
        self.assertEqual([p.width for p in alternatives(3,None)],[3])
        w[2,1,-1] = np.nan
        with self.assertRaises(ValueError):
            certificate(w)

    def test_redundant_layouts(self):
        rng = np.random.default_rng(912)
        a,b,c = rng.integers(-8,8,(3,16,64)).astype("f")
        w = np.stack([a,b,c,a+b,a+b+c,b-c])
        plans = list(alternatives(6,certificate(w)))
        self.assertEqual([p.width for p in plans],[3,4,5,6])
        self.assertEqual(plans[1].selected,(0,1,2,4))
        for p in plans:
            y = np.asarray(p.decoder,dtype="d")@w[list(p.selected)].reshape(p.width,-1)
            np.testing.assert_array_equal(w,y.reshape(w.shape))

    def test_siblings_only(self):
        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Linear(7,3)
                self.b = torch.nn.Linear(7,3,bias=False)

            def forward(self,x):
                return self.b(x),self.a(x)

        with torch.inference_mode():
            gm = torch.fx.symbolic_trace(Pair()).eval()
            w,b = extract(gm)
            torch.testing.assert_close(w[0],gm.b.weight)
            self.assertEqual(float(b[0].abs().max()),0.)
            self.assertEqual(tuple(w.shape),(2,3,7))
            handle = gm.a.register_forward_hook(lambda *a:None)
            with self.assertRaises(ValueError):
                extract(gm)
            handle.remove()
            output = list(gm.graph.nodes)[-1]
            output.args = ((output.args[0][0],)*2,)
            with self.assertRaises(ValueError):
                extract(gm)

    def test_cache_rechecks_even_first_choice(self):
        calls = []
        class Search:
            def __init__(self,*a,**kw):
                self.meta = {}
            def signature(self,path):
                return path
            def materialize(self,key=None):
                return key
            def tune(self,x):
                calls.append("pilot")
                self.meta["pilot"] = {"small":[9,1,1],"direct":[9,2,2]}
        def check(fn,gm,x,meta):
            calls.append(fn)
            reject = x and fn=="small"
            return fn,dict(status="rejected" if reject else "validated",fp32=1. if reject else 0.,fp64=0.)
        with patch("folda.head_joint.HeadSearch",Search),patch("folda.head_joint.validate_graph",check):
            cache = HeadCache()
            self.assertEqual(compile_heads(None,None,False,"same",cache=cache)[0],"small")
            fn,meta = compile_heads(None,None,True,"same",cache=cache)
            self.assertTrue(meta["cache_hit"])
            self.assertEqual(fn,"direct")
            self.assertIn("small",meta["rejected"])
            self.assertEqual(calls,["pilot","small","small","direct"])


if __name__=="__main__":
    unittest.main()
