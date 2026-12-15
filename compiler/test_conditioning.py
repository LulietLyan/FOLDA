"""Semantic, rounding-bound and rejection tests for the experimental coordinate pass."""
from fractions import Fraction
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch")
class CoordinatesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(121)
        self.basis = torch.randn(4, 192) / 2
        self.reader = torch.randn(192, 7) / (192**.5)
        self.basis[3] = 1.375 * self.basis[0] + 1.e-4 * self.basis[3]
        self.basis[2] = -.5 * self.basis[1] + 1.e-4 * self.basis[2]

    def test_pair_identity(self):
        from folda.conditioning import match, change_weights
        pairs = match(self.basis)
        self.assertEqual({frozenset((edge.anchor, edge.detail)) for edge in pairs},
                         {frozenset((0, 3)), frozenset((1, 2))})
        self.assertEqual(match(self.basis), pairs)
        inputs = torch.randn(31, 4, dtype=torch.double)
        moved = inputs.clone()
        for edge in pairs:
            moved[:, edge.anchor] += edge.coefficient * moved[:, edge.detail]
        actual = moved @ change_weights(self.basis, pairs)
        torch.testing.assert_close(actual, inputs @ self.basis.double(), atol=1.e-13, rtol=0.)

    def test_disjoint(self):
        from folda.conditioning import Pair, change_weights
        for pairs in [(Pair(0, 1, .5), Pair(1, 2, .5)), (Pair(3, 3, 1.),),
                      (Pair(-1, 1, 1.),), (Pair(1, 5, .5),), (Pair(0, 2, .1),)]:
            with self.assertRaises(ValueError):
                change_weights(self.basis, pairs)

    def test_scope_and_rejection(self):
        from folda.conditioning import select
        self.assertEqual(select(self.basis, self.reader), ("before", ()))
        self.assertEqual(select(self.basis, self.reader, immutable=True), ("before", ()))
        self.assertEqual(select(self.basis, self.reader, allow_reassociation=True), ("before", ()))
        args = dict(immutable=True, allow_reassociation=True)
        self.assertEqual(select(self.basis, self.reader, max_check_width=3, **args), ("before", ()))
        self.assertEqual(select(torch.eye(2), torch.eye(2), **args), ("before", ()))
        self.basis[3] = self.basis[1]
        self.assertEqual(select(self.basis, self.reader, **args)[0], "before")

    def test_conditioned_bound(self):
        from folda.conditioning import select, rms_bound
        choice, tried = select(self.basis, self.reader, immutable=True, allow_reassociation=True)
        self.assertEqual(choice, "paired")
        self.assertFalse(tried[0][3].passes)
        _, packed, pairs, bound = tried[-1]
        self.assertTrue(bound.passes)
        self.assertGreater(bound.margin, 0)
        self.assertIsInstance(bound.error, Fraction)
        bad_metric = packed.clone()
        bad_metric[:, 7:] = 0.
        self.assertFalse(rms_bound(self.basis, self.reader, bad_metric, pairs).passes)
        bad_linear = packed.clone()
        bad_linear[0, 0] += 1.
        self.assertFalse(rms_bound(self.basis, self.reader, bad_linear, pairs).passes)
        bad_linear[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            rms_bound(self.basis, self.reader, bad_linear, pairs)

    def test_rounding_bound_against_samples(self):
        from folda.conditioning import match, pack, rms_bound
        pairs = match(self.basis)
        packed = pack(self.basis, self.reader, pairs)
        bound = rms_bound(self.basis, self.reader, packed, pairs)
        inputs = torch.randn(47, 4)
        for edge in pairs:
            inputs[:23, edge.anchor] = -edge.coefficient * inputs[:23, edge.detail]
        inputs *= torch.logspace(-6, 6, len(inputs))[:, None]
        hidden = inputs.double() @ self.basis.double()
        exact = (hidden @ self.reader.double()) / torch.sqrt(hidden.square().mean(1, True) + 1.e-6)
        shifted = inputs.clone()
        for edge in pairs:
            shifted[:, edge.anchor] = (inputs[:, edge.anchor].double() +
                                       edge.coefficient * inputs[:, edge.detail].double()).float()
        output = shifted @ packed
        estimated = output[:, :7] / torch.sqrt((output[:, 7:] * shifted).sum(1, True) / 192 + 1.e-6)
        self.assertLess(float((estimated - exact).abs().max()), float(bound.error))

    def test_round_up(self):
        from folda.conditioning import _upper_root
        for ratio in (Fraction(0), Fraction(1, 7), Fraction(21, 25), Fraction(1, 1 << 120),
                      Fraction(87343, 947)):
            self.assertGreaterEqual(_upper_root(ratio)**2, ratio)

    def test_disjoint_error_budgets(self):
        from folda.conditioning import calibrated_choice
        candidates = [("fast", 10, 7.e-5, 2.e-5), ("safe_sample", 12, 1.e-5, 6.e-5)]
        self.assertEqual(calibrated_choice(candidates, 5.e-5, separate=False), "fast")
        self.assertEqual(calibrated_choice(candidates, 5.e-5), "safe_sample")
        self.assertIsNone(calibrated_choice(candidates, 1.e-4))
        self.assertIsNone(calibrated_choice([("none", 8, 5.e-5, 1.e-4)], 0.))
        self.assertIsNone(calibrated_choice([("bad", 1, None, None)], 0.))
        self.assertIsNone(calibrated_choice([("bad", 1, float("nan"), 0.)], 0.))

    def test_probes_preserve_source(self):
        from folda.conditioning import inverse_probe, match
        values = torch.randn(5, 4)
        original = values.clone()
        for split in (1, 2, 4):
            parts = inverse_probe(self.basis, (values[:, :split], values[:, split:]))
            self.assertEqual(parts[0].shape, (5, split))
            changed = torch.cat(parts, dim=1)
            for pair in match(self.basis):
                self.assertTrue(torch.equal(changed[:, pair.detail], values[:, pair.detail]))
                self.assertTrue(torch.equal(changed[:, pair.anchor], -pair.coefficient * values[:, pair.detail]))
            self.assertTrue(torch.equal(values, original))
        with self.assertRaises(ValueError):
            inverse_probe(self.basis, (values[:, :2], values[:, :1]))


if __name__ == "__main__":
    unittest.main()
