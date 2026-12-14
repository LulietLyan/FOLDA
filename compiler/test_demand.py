"""CPU semantic tests for the opt-in multi-consumer transform."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch")
class DemandTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.mode = torch.inference_mode()
        self.mode.__enter__()
        self.addCleanup(self.mode.__exit__, None, None, None)

    def graph(self, use, sparse=False, n=11):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(7, n)
                self.s = torch.nn.Parameter(torch.rand(n))
                if sparse:
                    w = self.fc.weight * (torch.rand(n, 7) < .2)
                    self.fc.weight = torch.nn.Parameter(w.to_sparse_csr(), requires_grad=False)

            def forward(self, x):
                return use(self.fc(x), self.s, x)

        return torch.fx.symbolic_trace(Model().eval())

    def test_branch_join_and_repeated_edges(self):
        from folda.demand import compile_demands
        def use(y, s, x):
            z = (s-y) * s
            return torch.sum(z+y+y, dim=1), torch.mean(z-y/2, dim=-1, keepdim=True)
        for sparse in [False, True]:
            gm = self.graph(use, sparse)
            before = str(gm.graph)
            compiled = compile_demands(gm)
            self.assertEqual(str(gm.graph), before)
            self.assertEqual(compiled.folda_statistics.packed.shape, (2, 8))
            for m in (1, 3, 19):
                x = torch.randn(m, 7)
                for got, ref in zip(compiled(x), gm(x)):
                    torch.testing.assert_close(got, ref, atol=1e-5, rtol=0)

    def test_nonlinear_after_reduction(self):
        from folda.demand import compile_demands
        gm = self.graph(lambda y,s,x: x+torch.sigmoid(torch.mean(s*y+2, dim=1, keepdim=True)))
        opt = compile_demands(gm)
        x = torch.rand(3, 7)
        torch.testing.assert_close(opt(x), gm(x))
        with self.assertRaises(ValueError):
            opt(x.double())

    def test_reject_incomplete_or_nonlinear_region(self):
        from folda.demand import compile_demands
        for use in (lambda y,s,x: (y, torch.mean(y, dim=1)),
                    lambda y,s,x: torch.sum(torch.relu(y), dim=1),
                    lambda y,s,x: torch.sum(y*y, dim=1),
                    lambda y,s,x: torch.mean(y, dim=0),
                    lambda y,s,x: torch.mean(y, dim=1, dtype=torch.double),
                    lambda y,s,x: torch.mean(y/0, dim=1),
                    lambda y,s,x: torch.sum(y+x, dim=1)):
            self.assertIsNone(compile_demands(self.graph(use, n=7)))
        self.assertIsNone(compile_demands(self.graph(lambda y,s,x: torch.mean(y, dim=1), n=1)))

    def test_reject_hooks_and_training(self):
        from folda.demand import compile_demands
        gm = self.graph(lambda y,s,x: torch.sum(y, dim=1))
        gm.fc.register_forward_hook(lambda m,args,out: out+1)
        self.assertIsNone(compile_demands(gm))
        with self.assertRaises(ValueError):
            compile_demands(gm.train())
