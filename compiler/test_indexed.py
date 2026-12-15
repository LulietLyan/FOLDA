import unittest

try:
    import torch
    from torch import nn
    from folda.indexed import factor, compose, Projection
    from folda.indexed_graph import infer
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class IndexedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(511)
        self.tables = (torch.randn(7,8),torch.randn(5,8),torch.randn(3,8))
        self.gamma,self.beta = torch.randn(2,8)
        self.p = Projection(torch.randn(8,10),torch.randn(10))
        self.opts = dict(frozen=True,reassociate=True)

    def test_cartesian_product(self):
        plan = factor(self.tables,self.gamma,self.beta,self.p,**self.opts)
        indices = torch.cartesian_prod(torch.arange(7),torch.arange(5),torch.arange(3)).T
        raw = sum(t[i].double() for t,i in zip(self.tables,indices))
        scale = torch.rsqrt(raw.var(-1,unbiased=False,keepdim=True)+1.e-5)
        exact = nn.functional.layer_norm(raw,(8,),self.gamma.double(),self.beta.double())
        expected = exact @ self.p.weight.double() + self.p.bias.double()
        torch.testing.assert_close(plan.read(indices,scale),expected,rtol=0.,atol=1.e-5)
        self.assertEqual(sum(t.size(0) for t in plan.tables),15)

    def test_sparse_slots(self):
        small = factor(self.tables,self.gamma,self.beta,self.p,selected=[5,0],**self.opts)
        full = factor(self.tables,self.gamma,self.beta,self.p,**self.opts)
        ids = tuple(torch.tensor(i) for i in ([5,0],[2,4],[1,2]))
        torch.testing.assert_close(small.read(ids,torch.ones(2,1)),full.read(ids,torch.ones(2,1)))
        with self.assertRaises(KeyError):
            small.read((torch.tensor([1,2]),*ids[1:]),torch.ones(2,1))
        with self.assertRaises(ValueError):
            full.read((torch.tensor([-1,2]),*ids[1:]),torch.ones(2,1))

    def test_reject(self):
        for opts in ({},dict(frozen=True),dict(reassociate=True),dict(selected=[1,1],**self.opts),
                     dict(selected=[.5],**self.opts)):
            with self.assertRaises(ValueError):
                factor(self.tables,self.gamma,self.beta,self.p,**opts)
        with self.assertRaises(ValueError):
            compose([(self.p,self.p)])
        self.gamma[0]=float("inf")
        with self.assertRaises(ValueError):
            factor(self.tables,self.gamma,self.beta,self.p,**self.opts)

    def test_fanout_and_residual(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Embedding(7,8)
                self.b = nn.Embedding(4,8)
                self.center = nn.LayerNorm(8)
                self.m = nn.Linear(8,6)
                self.one = nn.Linear(6,2,bias=False)
                self.two = nn.Linear(8,9)

            def forward(self,u,v):
                x = self.center(self.a(u)+self.b(v))
                y = self.m(x)
                return self.one(y),y,self.two(x),x

        block = Block().eval()
        graph = torch.fx.symbolic_trace(block)
        with self.assertRaises(ValueError):
            infer(graph)
        result = infer(graph,**self.opts)
        self.assertEqual(result.preserved,(1,3))
        self.assertEqual(result.projected,(0,2))
        self.assertEqual(result.widths,(2,9))
        ids = torch.arange(4),torch.arange(3,-1,-1)
        a,_,b,x = block(*ids)
        y = x.double() @ result.linear.weight+result.linear.bias
        torch.testing.assert_close(y,torch.cat((a,b),1).double(),rtol=0.,atol=1.e-6)

    def test_no_illegal_paths(self):
        for op in [nn.GELU(),nn.ReLU(),nn.Sigmoid()]:
            model = nn.Sequential(nn.Embedding(8,4),nn.LayerNorm(4),op,nn.Linear(4,3)).eval()
            with self.assertRaises(ValueError):
                infer(torch.fx.symbolic_trace(model),**self.opts)
        model = nn.Sequential(nn.Embedding(8,4,max_norm=1.),nn.LayerNorm(4),nn.Linear(4,3)).eval()
        with self.assertRaises(ValueError):
            infer(torch.fx.symbolic_trace(model),**self.opts)


if __name__=="__main__":
    unittest.main()
