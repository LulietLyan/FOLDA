"""Check the copy-removal control independently from demand propagation."""
import unittest
import torch
from residual import reuse_residual


class TestResidual(unittest.TestCase):
    @torch.inference_mode()
    def test_reuse(self):
        g = torch.fx.symbolic_trace(lambda x: x.clone().detach()+x).eval()
        h = reuse_residual(g)
        self.assertNotIn("clone", str(h.graph))
        self.assertIn("clone", str(g.graph))
        x = torch.randn(2, 5)
        torch.testing.assert_close(h(x), g(x))

    @torch.inference_mode()
    def test_unsafe(self):
        def mutate(x):
            y = x.clone()
            x.add_(1)
            return x+y
        def escape(x):
            y = x.clone()
            return x+y, y
        for fn in (mutate, escape, lambda x: x.clone()):
            g = torch.fx.symbolic_trace(fn).eval()
            self.assertIn("clone", str(reuse_residual(g).graph))
