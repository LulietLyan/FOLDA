"""The lower bound is a certificate about predicted costs, not machine time."""
from random import Random
from types import SimpleNamespace
import unittest

from folda.physical_cost import Kernel,Surface,interaction,split_bound

try:
    import torch
except ImportError:
    torch = None


class PriceTest(unittest.TestCase):
    def test_surface(self):
        data = dict(signature=dict(kernels=[dict(name="mm")]),warm=1,
                    points=[dict(m=m,k=k,q=4,ns={"2.mm":[10000,11+m+k+m*k]})
                            for m in (2,8) for k in (4,16)])
        prices = Surface(data)
        self.assertEqual(prices.prices(5,10,4,2),{"mm":76.})
        self.assertEqual(prices.prices(5,10,4,4),{})
        self.assertFalse(prices.prices(5,20,4,2))
        self.assertFalse(prices.prices(1,10,4,2))
        self.assertEqual(interaction(30,31,23,19),-5)
        self.assertEqual(interaction(30,31,23,24),0)

    def test_width_and_lane_contract(self):
        # Scalable streaming vector lengths in FP64 lanes.
        for v in (2,4,8,16):
            rule = Kernel("pack4",4,2*v,4*v,8,True)
            self.assertTrue(rule.accepts(16,4*v,8,v//2))
            self.assertFalse(rule.accepts(16,4*v,8,v//2+1))
            self.assertFalse(rule.accepts(16,4*v-1,8,1))
            self.assertFalse(rule.accepts(15,4*v,8,1))
        self.assertTrue(Kernel("sve2",2,0,1,8).accepts(15,33,8,7))

    def test_relaxation(self):
        # Enumerate ordered integer compositions independently.
        rng = Random(19)
        def brute(n,d,limit):
            if n==0:
                return 0 if d<=0 else float("inf")
            return min((cost[a,w]+brute(n-a,d-w,limit) for a in range(1,min(n,limit)+1)
                        for w in range(1,a+1)),default=float("inf"))
        for n in range(1,7):
            cost = {(a,w):rng.randint(1,100) for a in range(1,n+1) for w in range(1,a+1)}
            for d in range(n+1):
                self.assertEqual(split_bound(n,d,lambda a,w:{"a":cost[a,w]}),brute(n,d,n-1))


@unittest.skipUnless(torch is not None,"requires PyTorch")
class SolverTest(unittest.TestCase):
    def planner(self,cost):
        from folda.demand import Statistics
        from folda.demand_groups import ReadoutSearch
        from folda.readout_joint import Engines,Planner
        engines = Engines("test-serial")
        p = torch.tensor([[1,0,3],[0,1,5],[-1,0,6],[0,2,9]],dtype=torch.double)
        mod = Statistics(p,(False,True,True,False),None).eval()
        search = ReadoutSearch(mod,vector_plans=True)
        surface = SimpleNamespace(signature=engines.signature(),prices=lambda m,k,q,w:cost(q,w))
        return Planner(search,torch.zeros(4,2),engines,surface)

    def test_native_prices(self):
        from folda.readout_joint import Planner
        with torch.inference_mode():
            base = self.planner(lambda q,w:{"mm":1,"mv":2,"neon1":10})
            base.engines.native["neon1"] = object()
            costs = SimpleNamespace(signature=base.engines.signature(),
                                    prices=lambda m,k,q,w:base.prices(q,w))
            p = Planner(base.search,torch.zeros(4,2),base.engines,costs,native_only=True)
            self.assertEqual(p.prices(4,2),{"neon1":10})
            self.assertEqual(p.certified()[0],10)
            with self.assertRaises(ValueError):
                p.build(base.solve()[1])

    def test_prepare_no_blas(self):
        from folda.demand import prepare
        with torch.inference_mode():
            for bias in (False,True):
                layer = torch.nn.Linear(19,275,bias)
                coeff = torch.randn(6,275,dtype=torch.double)
                offset = torch.randn(6,dtype=torch.double)
                expected = prepare(layer,coeff,offset.clone())
                native = prepare(layer,coeff,offset.clone(),no_blas=True)
                torch.testing.assert_close(expected,native,rtol=1e-12,atol=1e-12)

    def test_noncontiguous_best(self):
        with torch.inference_mode():
            planner = self.planner(lambda q,w:{"mm":1 if (q,w)==(2,1) else 10})
            t,plan,info = planner.certified()
            self.assertFalse(info["pruned"])
            self.assertEqual(t,2)
            self.assertEqual(plan,(((0,2),(1,"mm")),((1,3),(1,"mm"))))
            x = torch.randn(4,2)
            torch.testing.assert_close(planner.build(plan)(x),planner.search.module(x))
            with self.assertRaises(ValueError):
                planner.build(plan[:1])

    def test_safe_pruning(self):
        rng = Random(521)
        with torch.inference_mode():
            for _ in range(50):
                costs = {(q,w):{"mm":rng.randint(1,30)} for q in range(1,5) for w in range(1,q+1)}
                planner = self.planner(lambda q,w:costs[q,w])
                t,_,meta = planner.certified()
                self.assertEqual(t,planner.solve()[0])
            planner = self.planner(lambda q,w:{"mm":1 if w==4 else 10})
            t,plan,meta = planner.certified()
            self.assertTrue(meta["pruned"])
            self.assertEqual((t,plan[0][1]),(1,(4,"mm")))
            self.assertEqual(planner.search.subspace.cache_info().misses,0)

    def test_fallback(self):
        from folda.readout_joint import Engines,compile_joint
        class Affine(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(4,4)
                self.fc.weight.copy_(torch.eye(4))
                self.fc.bias.fill_(2**24)

            def forward(self,x):
                h = self.fc(x)-2**24
                return torch.sum(h,dim=1),torch.mean(h,dim=1)

        with torch.inference_mode():
            x = torch.ones(2,4)
            gm = torch.fx.symbolic_trace(Affine().eval())
            engines = Engines("test")
            surface = SimpleNamespace(signature=engines.signature(),prices=lambda m,k,q,w:{"mm":10})
            _,status = compile_joint(gm,x,engines=engines,surface=surface,native_only=True)
            self.assertEqual(status["status"],"native_unavailable")
            fn,meta = compile_joint(gm,x,engines=engines,surface=surface)
            self.assertIs(fn,gm)
            self.assertEqual(meta["status"],"rejected")
            self.assertEqual(compile_joint(gm,x,engines=Engines("other"),surface=surface)[1]["status"],
                             "profile_mismatch")
            surface.prices = lambda *args:{}
            self.assertEqual(compile_joint(gm,x,engines=engines,surface=surface)[1]["status"],
                             "unprofiled_shape")


if __name__=="__main__":
    unittest.main()
