import itertools
import random
import unittest
from unittest.mock import patch

from folda.graph_bound import split_floor,proven,validate_prices
from folda.graph_cost import Shape,Option,solve,options,fit
from folda.price import gemm_model, price_heads, price_linear

try:
    import numpy
    import torch
    from torch import nn,fx
    from folda.graph_plan import compile_graph,CompileError,_regions,activation_peak
except ImportError:
    torch = None


def price(tile=8):
    return dict(tile=tile,workers=2,sme=False,pack=[100,0,0,0],
                rates={"cpu1":[100,0,1,0,0,0,0,0,0]})


class Covers(unittest.TestCase):
    def test_horizon_and_scratch(self):
        table = [(1,[Option("fast",1,5,30,100,2),Option("cheap",1,4,33,0,10)]),
                 (1,[Option("tail",1,6,31,0,5)])]
        self.assertEqual(solve(table,1).keys,("cheap","tail"))
        self.assertEqual(solve(table,20).keys,("fast","tail"))
        self.assertIsNone(solve(table,20,41))
        ans = solve(table,1,42)
        self.assertEqual((ans.keys,ans.bank,ans.arena),(("fast","tail"),11,31))

    def test_split_and_budget(self):
        a = Option("A",1,2,8,0,3)
        b = Option("B",2,2,7,0,4)
        c = Option("AB",3,5,1,0,9)
        tab = [(2,[a,b,c])]
        self.assertEqual(solve(tab,1).keys,("A","B"))
        self.assertEqual(solve(tab,1,11).keys,("AB",))
        self.assertIsNone(solve([(2,[a])],1))
        for n in (0,True,1.2):
            with self.assertRaises(ValueError):
                solve(tab,n)
        with self.assertRaises(ValueError):
            solve([(1,[c])],1)

    def test_exhaustive_resource_oracle(self):
        rng = random.Random(2351)
        def all_covers(q,choices):
            for n in range(1,q+1):
                for group in itertools.combinations(choices,n):
                    if sum(bin(a.mask).count("1") for a in group)!=q:
                        continue
                    mask = 0
                    for a in group:
                        mask |= a.mask
                    if mask==(1<<q)-1:
                        yield group
        for _ in range(15):
            table = [(q,[Option(str((i,m,j)),m,*(rng.randint(1,21) for _ in range(4)))
                         for m in range(1,2**q) for j in range(2)]) for i,q in enumerate([3,2])]
            covers = [x+y for x,y in itertools.product(*(all_covers(*r) for r in table))]
            for budget in (10,30,50,90,None):
                for calls in (1,137):
                    best = min((sum(a.cost(calls) for a in seq) for seq in covers
                                if budget is None or sum(a.bank for a in seq)+max(a.arena for a in seq)<=budget),
                               default=None)
                    got = solve(table,calls,budget)
                    self.assertEqual(None if got is None else got.ns,best)

    def test_rank_floor_all_widths(self):
        rng = random.Random(233)
        for tile in (8,16,32,64,128):
            for q in range(2,9):
                model = price(tile)
                model.update(sme=True,workers=4)
                rank = rng.randrange(1,q+1)
                full = Shape(193,507,q,rng.randint(7,67),q,0,0)
                for key in full.modes(tile,True,4):
                    model["rates"][key] = [rng.random() for _ in range(9)]
                floor = split_floor(full,rank,model,173)
                choices = []
                for mask in range(1,2**q-1):
                    h = bin(mask).count("1")
                    for w in range(max(1,h+rank-q),h+1):
                        sub = Shape(full.m,full.k,h,full.d,w,h-w,h-w)
                        choices.extend(options("test",mask,sub,model))
                self.assertLessEqual(floor,solve([(q,choices)],173).ns+1.e-6)
        self.assertFalse(proven(10.,10.+1.e-12))

    def test_calibration_and_guards(self):
        self.assertEqual(fit([((1,0),10),((0,1),5)])[0],10.)
        for bad in (-1,float("inf"),float("nan")):
            m = price()
            m["pack"][0] = bad
            with self.assertRaises(ValueError):
                validate_prices(m)

    def test_tile_storage(self):
        s = Shape(193,512,5,16,3,4,2)
        modes = s.modes(32,True,4)
        self.assertEqual(s.size(32,modes["stream"]),(4*(64*512+80)+8*15,4*128*560))
        self.assertEqual(s.size(32,modes["shared"])[1],4*(224*512+193*48))
        self.assertEqual(set(s.modes(8,False,1)),{"cpu1"})

    def test_gemm_price_replaces_calibrated_modes(self):
        shape = Shape(32, 64, 2, 16, 2, 0, 0)
        priced = list(options("head", 3, shape, gemm_model(tile=32, workers=2)))
        heads = price_heads(shape.m, shape.k, shape.d, shape.w, shape.q,
                            shape.terms, worker_budget=2)
        self.assertEqual(len(priced), 1)
        self.assertEqual(priced[0].key, "head.gemm")
        self.assertEqual(priced[0].prepare, heads.prepare_ns)
        self.assertEqual(priced[0].forward, heads.forward_ns)
        reduced = list(options("head", 3, Shape(32, 64, 2, 16, 1, 2, 1),
                               gemm_model(tile=32, workers=2)))
        thinner = price_heads(32, 64, 16, 1, 2, 2, worker_budget=2)
        self.assertEqual(reduced[0].forward, thinner.forward_ns)
        self.assertGreater(thinner.forward_ns, thinner.compute.forward_ns)
        self.assertIsNotNone(thinner.schedule)
        floor = split_floor(Shape(32, 64, 3, 16, 3, 0, 0), 2,
                            gemm_model(tile=32, workers=2), 8)
        whole = price_heads(32, 64, 16, 3, 3, 0, calls=8, worker_budget=2)
        self.assertGreater(floor, 0)
        self.assertTrue(proven(whole.total_ns, floor) or whole.total_ns >= floor)
        additive = list(options("head", 3, Shape(32, 64, 2, 16, 1, 2, 1),
                                gemm_model(tile=32, workers=2, composed=False)))
        thinner = price_heads(32, 64, 16, 1, 2, 2, worker_budget=2, composed=False)
        self.assertEqual(additive[0].forward, thinner.forward_ns)
        self.assertGreater(additive[0].forward, reduced[0].forward)


class Target:
    tile,workers,sme = 8,2,False

    def signature(self):
        return dict(tile=8,sme=False,workers=2)

    def check(self):
        pass


class FakeBank:
    def __init__(self,device,m,weights,bias,ids,plan):
        self.weights = weights[[ids[i] for i in plan.selected]]
        self.bias = bias[list(ids)]
        self.decoder = torch.tensor([[float(v) for v in row] for row in plan.decoder])

    def run(self,x,arena,args):
        raw = torch.stack([x@w.T for w in self.weights])
        y = torch.einsum("ab,bmk->amk",self.decoder,raw)
        return tuple(y[i]+b for i,b in enumerate(self.bias))


@unittest.skipIf(torch is None,"requires torch and numpy")
class GraphLowering(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(257)
        class Join(nn.Module):
            def __init__(self):
                super().__init__()
                self.ops = nn.ModuleList([nn.Linear(16,8) for _ in range(3)])
                self.ops[2].weight.data.copy_(self.ops[0].weight)
                self.act = nn.ReLU()
                self.tail = nn.Linear(8,3,bias=False)

            def forward(self,x,skip):
                t = self.act(self.ops[0](x)+skip)
                y = self.ops[1](x)*torch.sigmoid(t)+self.ops[2](x)
                return {"out":self.tail(y),"skip":(skip,torch.mean(t,1))}
        self.gm = fx.symbolic_trace(Join().eval()).eval()
        self.inputs = (torch.randn(32,16),torch.randn(32,8))

    @patch("folda.graph_plan.Bank",FakeBank)
    def test_multi_input_snapshot(self):
        p = compile_graph(self.gm,self.inputs,Target(),price(),calls=100)
        self.assertEqual(p.stats["ranks"],[2,None])
        direct = compile_graph(self.gm,self.inputs,Target(),price(),calls=100,policy="independent_bounded")
        self.assertEqual(direct.stats["ranks"],[None,None])
        self.assertTrue(all(s[2]==s[4] for _,_,s in direct.stats["attempts"][0]["specs"]))
        self.assertEqual(len(p.stats["attempts"][0]["keys"]),2)
        self.assertFalse(any(type(n)==nn.Linear for n in p._gm.modules()))
        self.assertEqual(len({id(n.arena) for n in p._gm.modules() if hasattr(n,"arena")}),1)
        ref = self.gm(*self.inputs)
        gemm = compile_graph(self.gm,self.inputs,Target(),
                             gemm_model(tile=8, workers=2),calls=100)
        self.assertTrue(all(key.endswith(".gemm")
                            for key in gemm.stats["attempts"][0]["keys"]))
        torch.testing.assert_close(gemm(*self.inputs),ref)
        for param in self.gm.parameters():
            param.data.zero_()
        torch.testing.assert_close(p(*self.inputs),ref)
        with self.assertRaises(ValueError):
            p(*self.inputs[:1])
        with self.assertRaises(ValueError):
            p(self.inputs[0][:2],self.inputs[1])

    def test_liveness(self):
        groups = _regions(self.gm)
        self.assertEqual(list(map(len,groups)),[3,1])
        g = fx.Graph()
        x = g.placeholder("x")
        a = g.call_function(torch.relu,(x,))
        aa = g.call_function(torch.relu,(a,))
        b = g.call_function(torch.relu,(x,))
        bb = g.call_function(torch.relu,(b,))
        g.output((aa,bb))
        shapes = {n:(1,10) for n in (x,a,aa,b,bb)}
        self.assertEqual(activation_peak(g.nodes,[],shapes),160)
        self.assertEqual(activation_peak(g.nodes,[[a,b]],shapes),200)

    def test_budget_and_guard(self):
        with self.assertRaises(CompileError):
            compile_graph(self.gm,self.inputs,Target(),price(),calls=10,budget_bytes=0)
        with self.assertRaises(ValueError):
            compile_graph(self.gm,self.inputs,Target(),price(32),calls=10)
        self.gm.act.inplace = True
        with self.assertRaises(ValueError):
            compile_graph(self.gm,self.inputs,Target(),price(),calls=10)

    @patch.object(FakeBank,"run",lambda self,x,arena,args:
                  tuple(torch.zeros(x.shape[0],len(b)) for b in self.bias))
    @patch("folda.graph_plan.Bank",FakeBank)
    def test_closed_on_failure(self):
        with self.assertRaises(CompileError) as error:
            compile_graph(self.gm,self.inputs,Target(),price(),calls=100)
        self.assertEqual(len(error.exception.stats["attempts"]),2)

    def test_unsupported_effects(self):
        for op in (nn.Dropout(),nn.Softmax(dim=-1).train()):
            gm = fx.symbolic_trace(nn.Sequential(nn.Linear(16,8),op)).eval()
            if type(op)==nn.Softmax:
                gm.get_submodule("1").train()
            with self.assertRaises(ValueError):
                _regions(gm)
