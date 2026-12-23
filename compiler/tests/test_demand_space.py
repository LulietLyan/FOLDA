"""Small exact witnesses and end-to-end readout rewrites."""
from fractions import Fraction
from itertools import product
import unittest

from folda.demand_space import attention_observations, factor, observations, partition

try:
    import torch
except ImportError:
    torch = None


class SpaceTest(unittest.TestCase):
    def check(self, rows, rank, side=()):
        f = factor(rows, side)
        self.assertEqual(f.width, rank)
        sources = tuple(side)+tuple(rows[i] for i in f.selected)
        self.assertEqual(len(f.decoder), len(rows))
        for row, coeff in zip(rows, f.decoder):
            self.assertEqual(len(coeff), len(sources))
            self.assertEqual(tuple(row), tuple(sum(w*r[j] for w, r in zip(coeff, sources))
                                                for j in range(len(row))))
        return f

    def test_joint_and_side(self):
        rows = [(1,1,0),(0,1,1),(1,2,1),(1,0,-1)]
        f = self.check(rows, 2)
        self.assertEqual(f.decoder[2:], ((1,1),(1,-1)))
        self.check(rows, 1, [(0,1,1),(0,2,2)])
        self.check(rows, 0, rows[:2])
        self.check([(0,0)], 0)
        rows[2] = (1,2,1+Fraction(1,2**23))
        self.check(rows, 3)
        with self.assertRaises(ValueError):
            factor([(1,), (1,2)])

    def test_small_matrices(self):
        for a,b,c,d in product((-1,0,1), repeat=4):
            rank = 2 if a*d != b*c else int(any((a,b,c,d)))
            self.check([(a,b),(c,d)], rank)
            self.check([(c,d)], rank-int(bool(a or b)), [(a,b)])

    def test_observable_endpoints(self):
        q = [(1,2,0),(-2,0,0),(0,0,0)]
        logits = [(2,0,1),(2,1,1),(2,3,1)]
        r = observations(3, affine=[(1,1,0)], quadratic=[(q,(0,1,0))], softmax=[logits])
        self.check(r, 2)
        self.check(r, 1, [(1,0,0)])
        self.check(observations(3,softmax=[logits[:1]]), 0)
        with self.assertRaises(ValueError):
            observations(3, quadratic=[(q[:2],(0,1,0))])

    def test_final_attention(self):
        k = [(0,0),(1,0),(0,1),(1,1)]
        v = [(0,),(1,),(0,),(1,)]
        w = [(0,),(0,),(1,),(1,)]
        a = attention_observations(k,v)
        b = attention_observations(k,w)
        self.check(observations(2,softmax=[k]), 2)
        self.check(a, 1)
        self.check(a, 0, [(1,0)])
        self.check(b, 0, [(0,1)])
        self.check(a+b, 2)
        self.check(attention_observations(k,[(1,2)]*4), 0)
        self.check(attention_observations(k[:3],v[:3]), 2)
        self.check(attention_observations([(1,0)]*4,v), 0)
        self.check(attention_observations(k,list(zip(range(4),range(4)))), 2)
        with self.assertRaises(ValueError):
            attention_observations(k,w[1:])

    def test_partition(self):
        def options(ids):
            yield 10, "standard"
            if ids in ((0,2),(1,3)):
                yield 3, "share"
        self.assertEqual(partition(4,options), (6, (((0,2),"share"),((1,3),"share"))))
        with self.assertRaises(ValueError):
            partition(2, lambda ids: [])
        with self.assertRaises(ValueError):
            partition(1, lambda ids: [(float("nan"), "bad")])


@unittest.skipUnless(torch is not None, "requires PyTorch")
class ReadoutTest(unittest.TestCase):
    def test_fx(self):
        from folda.demand import compile_demands
        from folda.demand_groups import ReadoutSearch

        class Graph(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(5,8)
                self.fc.weight.copy_(torch.eye(8,5))
                self.fc.bias.fill_(0.125)
                self.register_buffer("a", torch.eye(8)[0])
                self.register_buffer("b", torch.eye(8)[1])

            def forward(self,x):
                h = self.fc(x)
                v = torch.mean(h*self.a, dim=-1)
                w = torch.mean(h*self.b, dim=-1, keepdim=True)
                z = torch.mean(h*(self.a+self.b)+0.5, dim=-1)
                return v,w,z,torch.sin(v-z)

        with torch.inference_mode():
            graph = torch.fx.symbolic_trace(Graph().eval())
            x = torch.arange(15).float().reshape(3,5)
            ref = graph(x)
            gm = compile_demands(graph)
            initial = gm.folda_statistics
            search = ReadoutSearch(initial)
            self.assertEqual(search.space.width, 2)
            plans = list(search.schedules())
            self.assertEqual(len(plans), 6)
            price, plan = search.choose(search.macs)
            self.assertIn(plan, plans)
            self.assertEqual(price,min(sum(search.macs(*p) for p in s) for s in plans))
            gemm_price, gemm_plan = search.choose(search.gemm(x.size(0)))
            self.assertIn(gemm_plan, plans)
            self.assertEqual(gemm_price, min(sum(search.gemm(x.size(0))(*p)
                                                 for p in s) for s in plans))
            search = ReadoutSearch(initial, vector_plans=True)
            expanded = list(search.schedules())
            self.assertTrue(set(plans) < set(expanded))
            self.assertIn((((0,1,2),"split"),), expanded)
            self.assertIn((((0,1,2),"vectors"),), expanded)
            for p in expanded:
                gm.folda_statistics = search.build(p)
                for y,z in zip(ref, gm(x)):
                    self.assertTrue(z.is_contiguous())
                    torch.testing.assert_close(y,z,rtol=0,atol=0)
            with self.assertRaises(ValueError):
                search.build((((0,1),"direct"),))
            with self.assertRaises(ValueError):
                gm(x.t().contiguous().t())
            with self.assertRaises(ValueError):
                gm(x.double())
        with self.assertRaises(ValueError):
            gm(x)

    def test_separate_evidence(self):
        from folda.demand import compile_demands
        from folda.demand_groups import ReadoutSearch

        class Graph(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(3,4,bias=False)
                self.fc.weight.copy_(torch.eye(4,3))
                self.register_buffer("a", torch.tensor([1.,0.,0.,0.]))
                self.register_buffer("b", torch.tensor([0.,1.,0.,0.]))
                self.register_buffer("c", torch.tensor([1.,1.,0.,1.]))

            def forward(self, x):
                h = self.fc(x)
                return (torch.sum(h*self.a,dim=-1), torch.sum(h*self.b,dim=-1),
                        torch.sum(h*self.c,dim=-1))

        with torch.inference_mode():
            g = torch.fx.symbolic_trace(Graph().eval())
            stats = {}
            lowered = compile_demands(g,timings=stats,certify_masks=True)
            self.assertEqual(set(stats), {"analysis","weights","rewrite"})
            m = lowered.folda_statistics
            self.assertEqual(ReadoutSearch(m,proof="masks").space.width,3)
            self.assertEqual(ReadoutSearch(m).space.width,2)
            solo = ReadoutSearch(m,vector_plans=True,share=False)
            self.assertIsNone(solo.space)
            self.assertEqual(list(solo.options(solo.full)),["direct","vectors"])
            with self.assertRaises(ValueError):
                solo.build(((solo.full,"basis"),))
            with self.assertRaises(ValueError):
                ReadoutSearch(compile_demands(g).folda_statistics, proof="masks")
            x = torch.eye(3)
            from folda.readout_tuning import ReadoutTuner
            tuned = ReadoutTuner().build(solo,x)
            torch.testing.assert_close(tuned(x),g(x),atol=0,rtol=0)
            for plan in solo.schedules():
                lowered.folda_statistics = solo.build(plan)
                torch.testing.assert_close(lowered(x),g(x),atol=0,rtol=0)
            g.c[3] = 0
            mod = compile_demands(g,certify_masks=True).folda_statistics
            mask = ReadoutSearch(mod,proof="masks")
            self.assertEqual(mask.space.width,2)
            lowered.folda_statistics = mask.build(((mask.full,"basis"),))
            torch.testing.assert_close(lowered(x),g(x),atol=0,rtol=0)

    def test_constant(self):
        from folda.demand import Statistics
        from folda.demand_groups import ReadoutSearch
        with torch.inference_mode():
            s = Statistics(torch.tensor([[0.,0.,2.],[0.,0.,-1.]],dtype=torch.double),
                           (True,False),None).eval()
            r = ReadoutSearch(s)
            self.assertEqual(r.space.width, 0)
            mod = r.build(r.choose(r.macs)[1])
            x = torch.ones(5,2)
            torch.testing.assert_close(mod(x),s(x),atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
