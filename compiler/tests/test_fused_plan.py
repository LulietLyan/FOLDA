import unittest

from folda.fused_plan import ChainCandidate, ChainOp, gemm_candidate, solve_chain
from folda.price import price_linear


class FusedPlanTests(unittest.TestCase):
    def test_small_m_can_use_a_rectangular_self_hosted_plan(self):
        op = ChainOp("q", (
            ChainCandidate("rect_za", "raw", "rect_za", 30.0,
                           self_hosted=True),
            ChainCandidate("rect_scalar", "raw", "raw", 8.0,
                           self_hosted=True),
        ))
        plan = solve_chain((op,))
        self.assertEqual(plan.choices, ("rect_scalar",))

    def test_shared_packed_weight_is_prepared_once(self):
        ops = tuple(ChainOp(str(i), (ChainCandidate(
            "sme" + str(i), "raw", "panel", 10.0,
            pack_key="W", pack_ns=100.0, bank_bytes=4096,
        ),)) for i in range(2))
        plan = solve_chain(ops, calls=8)
        self.assertEqual(plan.prepare_ns, 100.0)
        self.assertEqual(plan.bank_bytes, 4096)

    def test_layout_and_fusion_are_jointly_priced(self):
        first = ChainOp("up", (
            ChainCandidate("up_panel", "raw", "panel", 20.0,
                           launch_ns=5.0, fusion_group="swiglu"),
            ChainCandidate("up_raw", "raw", "raw", 24.0,
                           launch_ns=5.0),
        ))
        second = ChainOp("gate", (
            ChainCandidate("gate_panel", "panel", "panel", 8.0,
                           launch_ns=5.0, fusion_group="swiglu",
                           fusion_saving_ns=5.0),
            ChainCandidate("gate_raw", "raw", "raw", 12.0,
                           launch_ns=5.0),
        ))
        plan = solve_chain((first, second))
        self.assertEqual(plan.choices, ("up_panel", "gate_panel"))
        self.assertEqual(plan.transitions, 0)
        self.assertEqual(plan.fusion_savings_ns, 5.0)

    def test_memory_budget_can_select_transient_layout(self):
        op = ChainOp("projection", (
            ChainCandidate("persistent", "raw", "panel", 5.0,
                           pack_key="W", pack_ns=10.0, bank_bytes=100,
                           arena_bytes=10),
            ChainCandidate("transient", "raw", "raw", 9.0,
                           arena_bytes=20),
        ))
        plan = solve_chain((op,), calls=1, memory_limit=50)
        self.assertEqual(plan.choices, ("transient",))

    def test_external_candidate_is_reference_only(self):
        op = ChainOp("q", (
            ChainCandidate("accelerate", "raw", "raw", 1.0,
                           self_hosted=False),
            ChainCandidate("self", "raw", "raw", 2.0),
        ))
        self.assertEqual(solve_chain((op,)).choices, ("self",))
        self.assertEqual(solve_chain((op,), allow_external=True).choices,
                         ("accelerate",))

    def test_fusion_byte_saving_scales_with_shape(self):
        first = ChainOp("up", (ChainCandidate(
            "up", "raw", "swiglu", 20.0, fusion_group="swiglu"),))
        second = ChainOp("gate", (ChainCandidate(
            "gate", "swiglu", "swiglu", 20.0, fusion_group="swiglu",
            fusion_saved_bytes=400, fusion_bandwidth_bytes_per_ns=100.0),))
        plan = solve_chain((first, second))
        self.assertEqual(plan.fusion_savings_ns, 4.0)
        self.assertEqual(plan.steady_ns, 36.0)

    def test_gemm_candidate_uses_the_shared_linear_price(self):
        priced = price_linear(32, 128, 256)
        cand = gemm_candidate("proj", 32, 128, 256, layout_in="raw",
                              layout_out="panel", pack_key="W")
        self.assertEqual(cand.run_ns, priced.forward_ns)
        self.assertEqual(cand.pack_ns, priced.prepare_ns)
        self.assertEqual(cand.bank_bytes, priced.compute.pack_b_bytes)
        plan = solve_chain((ChainOp("proj", (cand,)),), calls=4)
        self.assertEqual(plan.choices, ("proj",))
        self.assertEqual(plan.prepare_ns, priced.prepare_ns)


if __name__ == "__main__":
    unittest.main()
