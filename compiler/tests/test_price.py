import unittest

from folda.gemm_plan import GemmShape, price_shape
from folda.price import (choose_head_schedule, choose_readout, gemm_model,
                         price_heads, price_linear, price_readout)


class PriceTests(unittest.TestCase):
    def test_linear_price_matches_gemm_selector(self):
        plan, estimate = price_shape(GemmShape(128, 4096, 4096))
        priced = price_linear(128, 4096, 4096)
        self.assertEqual(priced.compute_plan, plan)
        self.assertEqual(priced.total_ns, estimate.total_ns)
        self.assertEqual(priced.kind, "linear")

    def test_full_rank_readout_is_the_original_map(self):
        full = price_linear(64, 4, 1024)
        readout = price_readout(64, 1024, 4, 4)
        self.assertEqual(readout.kind, "direct")
        self.assertEqual(readout.total_ns, full.total_ns)
        self.assertIsNone(readout.restore)

    def test_reduced_readout_adds_restoration_price(self):
        reduced = price_readout(128, 4096, 2, 4)
        compute = price_linear(128, 2, 4096)
        restore = price_linear(128, 4, 2)
        self.assertEqual(reduced.kind, "reduced")
        self.assertIsNotNone(reduced.restore)
        self.assertLessEqual(reduced.prepare_ns,
                             compute.prepare_ns + restore.prepare_ns)
        self.assertLess(reduced.forward_ns,
                        compute.forward_ns + restore.forward_ns)
        self.assertLess(reduced.total_ns, compute.total_ns + restore.total_ns)

    def test_spilled_readout_keeps_independent_gemm_prices(self):
        # 4096 x 64 FP32 values occupy 1 MiB and exceed the 512 KiB cache.
        reduced = price_readout(4096, 4096, 64, 128)
        compute = price_linear(4096, 64, 4096)
        restore = price_linear(4096, 128, 64)
        self.assertEqual(reduced.kind, "reduced")
        self.assertEqual(reduced.prepare_ns,
                         compute.prepare_ns + restore.prepare_ns)
        self.assertEqual(reduced.forward_ns,
                         compute.forward_ns + restore.forward_ns)

    def test_choose_readout_keeps_the_cheaper_map(self):
        full = price_linear(128, 4, 4096)
        reduced = price_readout(128, 4096, 2, 4)
        chosen = choose_readout(128, 4096, 2, 4)
        cheaper = reduced if reduced.total_ns < full.total_ns else full
        self.assertEqual(chosen.kind, cheaper.kind)
        self.assertEqual(chosen.total_ns, cheaper.total_ns)

    def test_invalid_rank_is_rejected(self):
        with self.assertRaises(ValueError):
            price_readout(8, 16, 0, 4)
        with self.assertRaises(ValueError):
            price_readout(8, 16, 5, 4)

    def test_identity_heads_add_copy_traffic(self):
        compute = price_linear(32, 32, 64)
        heads = price_heads(32, 64, 16, 2, 2, 0)
        self.assertEqual(heads.kind, "heads")
        self.assertEqual(heads.prepare_ns, compute.prepare_ns)
        self.assertGreater(heads.forward_ns, heads.compute.forward_ns)
        self.assertIsNone(heads.restore)

    def test_reduced_heads_add_block_decode(self):
        compute = price_linear(32, 16, 64)
        dense_restore = price_linear(32, 32, 16)
        heads = price_heads(32, 64, 16, 1, 2, 2)
        self.assertEqual(heads.kind, "reduced")
        self.assertIsNone(heads.restore)
        self.assertIsNotNone(heads.schedule)
        self.assertGreater(heads.forward_ns, heads.compute.forward_ns)
        self.assertLess(heads.forward_ns, dense_restore.forward_ns * 8)

    def test_private_axis5_packs_a_per_worker(self):
        schedule = choose_head_schedule(128, 2560, 128, 8, 8, 0, 10)
        self.assertEqual(schedule[2], 2)
        swiglu = price_heads(128, 2560, 9728, 1, 2, 2, worker_budget=10)
        full = price_heads(128, 2560, 9728, 2, 2, 0, worker_budget=10)
        self.assertLess(swiglu.forward_ns, full.forward_ns)

    def test_gemv_peak_uses_flops_per_nanosecond(self):
        # apple_m4_rates stores 1/80 ns per flop. Treating that value as
        # flops per nanosecond prices GEMV thousands of times too slowly.
        schedule = choose_head_schedule(1, 4096, 4096, 1, 1, 0, 4)
        self.assertEqual(schedule[2], 6)
        self.assertGreaterEqual(schedule[0], 1)

    def test_fp16_decode_row_selects_packed_gemv(self):
        schedule = choose_head_schedule(1, 4096, 4096, 1, 1, 0, 4, item_bytes=2)
        self.assertEqual(schedule[2], 6)
        prefill = choose_head_schedule(128, 4096, 4096, 1, 1, 0, 4, item_bytes=2)
        self.assertIn(prefill[2], (2, 5))
        self.assertGreater(prefill[1], 0)

    def test_gemm_model_marks_the_shared_price(self):
        self.assertEqual(gemm_model(tile=8, workers=2),
                         {"gemm": True, "tile": 8, "workers": 2,
                          "composed": True, "calls": 1})

    def test_additive_price_charges_the_intermediate_twice(self):
        composed = price_readout(128, 4096, 2, 4)
        additive = price_readout(128, 4096, 2, 4, composed=False)
        compute = price_linear(128, 2, 4096)
        restore = price_linear(128, 4, 2)
        self.assertEqual(additive.prepare_ns,
                         compute.prepare_ns + restore.prepare_ns)
        self.assertEqual(additive.forward_ns,
                         compute.forward_ns + restore.forward_ns)
        self.assertLess(composed.forward_ns, additive.forward_ns)
        composed_heads = price_heads(128, 2560, 128, 4, 8, 16, worker_budget=10)
        additive_heads = price_heads(128, 2560, 128, 4, 8, 16, worker_budget=10,
                                     composed=False)
        self.assertLess(composed_heads.forward_ns, additive_heads.forward_ns)


if __name__ == "__main__":
    unittest.main()
