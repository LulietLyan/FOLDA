import math
import unittest

from folda.forms import Graph, choose, enumerate_plans

try:
    import torch
except ImportError:
    torch = None


STATIC = ("basis", "reader", "second")


def plans(graph, fixed=STATIC):
    return {plan.name: plan for plan in enumerate_plans(graph, reassociate=True, immutable=fixed)}


class PlanTests(unittest.TestCase):
    def test_default_and_lifetime(self):
        graph = Graph(128, 256, 2048, 64, rms=True)
        self.assertEqual([plan.name for plan in enumerate_plans(graph, immutable=STATIC)], ["keep_before"])
        self.assertEqual(set(plans(graph, ("reader",))), {"keep_before", "keep_direct"})
        self.assertEqual(set(plans(graph, ("basis",))), {"keep_before", "keep_direct", "keep_left"})
        self.assertEqual(choose(plans(graph).values(), 1).name, "keep_direct")
        self.assertEqual(choose(plans(graph).values(), 1024).name, "fold_left_joined")

    def test_shared_projection_and_constraints(self):
        graph = Graph(130, 16, 512, 4, 8, rectify=True)
        options = plans(graph)
        self.assertEqual(set(options), {"keep_direct", "keep_left", "keep_right"})
        self.assertEqual(sum(step.result == "hidden" for step in options["keep_left"].execute), 1)
        self.assertEqual(choose(options.values(), 1024, setup_limit=0).name, "keep_direct")
        tiled = list(enumerate_plans(graph, tiles=(64, 64, 0, 150)))
        self.assertEqual(len(tiled), 2)
        self.assertEqual(choose(tiled, 1, scratch_limit=tiled[1].scratch_bytes).block, 64)
        with self.assertRaises(ValueError):
            choose(tiled, 1, scratch_limit=1)

    def test_orientation(self):
        graph = Graph(96, 64, 1024, 48, 256)
        self.assertEqual(choose(plans(graph).values(), 1024).name, "fold_right")
        self.assertEqual(set(plans(graph, ("basis", "reader"))), {"keep_direct", "fold_direct"})
        with self.assertRaises(ValueError):
            Graph(1, 2, 3, 4, 5, rms=True)


@unittest.skipIf(torch is None, "requires torch")
class GraphTests(unittest.TestCase):
    def model(self, kind):
        class Sample(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("basis", torch.randn(7, 17))
                self.register_buffer("reader", torch.randn(17, 5))
                self.register_buffer("second", torch.randn(9, 17))

            def forward(self, data, side):
                hidden = data @ self.basis
                if kind == "bad":
                    return torch.sigmoid(hidden) @ self.reader
                if kind == "extra":
                    return hidden @ self.reader, hidden
                if kind == "norm":
                    return (hidden * torch.rsqrt((hidden * hidden).mean(dim=1, keepdim=True) + 1.e-6)) @ self.reader
                value = torch.relu(hidden) if kind == "branch" else hidden
                projected = value @ self.reader
                if kind == "chain":
                    return projected
                dot = (hidden * (side @ self.second)).sum(dim=1, keepdim=True)
                return projected * (dot / math.sqrt(17))

        return torch.fx.symbolic_trace(Sample().eval())

    def test_reject_unknown_readers(self):
        from folda.form_graph import infer_observations, UnsupportedObservation
        for kind in ("bad", "extra"):
            with self.assertRaises(UnsupportedObservation):
                infer_observations(self.model(kind), {"data": torch.randn(3, 7)})

    def test_all_derived_forms(self):
        from folda.form_graph import infer_observations
        torch.manual_seed(8)
        examples = {"data": torch.randn(3, 7), "side": torch.randn(3, 9)}
        for kind in ("chain", "cross", "norm", "branch"):
            model = self.model(kind)
            graph, inputs = infer_observations(model, examples)
            self.assertEqual(graph.rms, kind == "norm")
            self.assertEqual(graph.rectify, kind == "branch")
            reference = model.double()(**{key: value.double() for key, value in examples.items()})
            for plan in plans(graph).values():
                values = {key: value.double() for key, value in inputs.items()}
                for op, lhs, rhs, target in plan.prepare + plan.execute:
                    left, right = values[lhs], values.get(rhs)
                    if op == "mm":
                        result = left @ right
                    elif op == "mmt":
                        result = left @ right.T
                    elif op == "gate":
                        result = (left * right).sum(1, True) / math.sqrt(graph.hidden)
                    elif op == "rms":
                        result = torch.rsqrt((left * right).sum(1, True) / graph.hidden + 1.e-6)
                    elif op == "scale":
                        result = left * right
                    elif op == "concat":
                        result = torch.cat((left, right), 1)
                    elif op == "relu":
                        result = left.relu()
                    else:
                        self.fail(op)
                    values[target] = result
                    if target == "both":
                        values["projected"], values["partial"] = result[:, :5], result[:, 5:]
                torch.testing.assert_close(values["output"], reference, atol=1.e-10, rtol=0.)


if __name__ == "__main__":
    unittest.main()
