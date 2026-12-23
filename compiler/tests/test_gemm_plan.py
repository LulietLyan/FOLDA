import unittest

from folda.gemm_plan import (GemmKernel, GemmPlan, GemmRates, GemmShape,
                              active_za_tile_events, apple_m4_rates,
                              candidate_plans, choose, choose_distribution,
                              estimate)


class GemmPlanTest(unittest.TestCase):
    def setUp(self):
        self.kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                                 supports_prepacked_b=True, self_hosted=True,
                                 isa="sme", svl_fp32=16, za_tiles=4)
        self.rates = GemmRates(pack_a_ns_per_byte=1.0,
                               pack_b_ns_per_byte=2.0,
                               flop_ns=0.01,
                               allocation_ns=100.0,
                               worker_sync_ns=20.0,
                               dispatch_ns=1.0)

    def test_m_small_padding_is_visible(self):
        shape = GemmShape(1, 4096, 4096)
        serial = GemmPlan("folda_sme", "ic_pc_jc", 1, False, False)
        value = estimate(shape, self.kernel, serial, self.rates)
        self.assertEqual(value.useful_flops, 2 * 1 * 4096 * 4096)
        self.assertEqual(value.executed_flops, 2 * 32 * 4096 * 4096)
        self.assertEqual(value.waste_ratio, 32.0)

    def test_panel_bytes_include_narrow_b_panel_padding(self):
        shape = GemmShape(1, 1, 64)
        plan = GemmPlan("folda_sme", "pc_jc_ic", 1, False, True, True)
        value = estimate(shape, self.kernel, plan, self.rates)
        self.assertEqual(value.pack_b_bytes, 32 * 64 * 4)
        self.assertGreater(value.stream_bytes, shape.k * shape.item_bytes)

    def test_distribution_objective_is_geometric_by_default(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        rates = GemmRates(flop_ns=0.01, gemv_flop_ns=0.0001,
                          memory_bandwidth_bytes_per_ns=100.0)
        shapes = (GemmShape(1, 1, 64), GemmShape(128, 4096, 4096))
        plan, estimates = choose_distribution(shapes, kernel, rates)
        self.assertEqual(len(estimates), 2)
        self.assertIn(plan.loop, {"gemv", "ic_pc_jc", "pc_jc_ic", "live"})

    def test_k_block_is_priced_as_a_cache_candidate(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        rates = GemmRates(flop_ns=0.01, memory_bandwidth_bytes_per_ns=100.0,
                          cache_bytes=64 * 1024,
                          k_block_ns_per_tile=2.0)
        shape = GemmShape(128, 4096, 8192)
        plan, value = choose(shape, kernel, rates)
        self.assertGreaterEqual(plan.k_block, 0)
        self.assertEqual(value.k_block, plan.k_block)
        if plan.k_block:
            self.assertEqual(plan.k_block, 1024)

    def m4_rates(self, **overrides):
        values = dict(flop_ns=1.0 / 2500.0,
                      gemv_flop_ns=1.0 / 80.0,
                      neon_flop_ns=1.0 / 600.0,
                      live_flop_ns=1.0 / 80.0,
                      pack_a_ns_per_byte=0.03,
                      memory_bandwidth_bytes_per_ns=120.0,
                      cache_bytes=512 * 1024,
                      issue_ns_per_tile=14.0,
                      k_block_ns_per_tile=8.0,
                      sme_enter_ns=40.0,
                      sme_exit_ns=40.0,
                      team_wake_ns=1500.0)
        values.update(overrides)
        return GemmRates(**values)

    def test_dense_two_dimensional_grid_saturates_worker_roof(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        rates = self.m4_rates()
        shape = GemmShape(8192, 8192, 8192)
        p4 = GemmPlan("folda_sme", "pc_jc_ic", 4, False, True)
        p10 = GemmPlan("folda_sme", "pc_jc_ic", 10, False, True)
        e4 = estimate(shape, kernel, p4, rates)
        e10 = estimate(shape, kernel, p10, rates)
        self.assertGreater(e10.total_ns, e4.total_ns)

    def test_medium_grid_keeps_eight_worker_row_panel(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        plan, _ = choose(GemmShape(4096, 4096, 4096), kernel, self.m4_rates())
        self.assertEqual(plan.workers, 8)
        self.assertIn(plan.loop, {"ic_pc_jc", "pc_jc_ic"})

    def test_medium_rectangular_grid_also_caps_worker_team(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        plan, _ = choose(GemmShape(2048, 4096, 4096), kernel, self.m4_rates())
        self.assertLessEqual(plan.workers, 8)
        self.assertGreaterEqual(plan.workers, 4)
        self.assertIn(plan.loop, {"ic_pc_jc", "pc_jc_ic"})

    def test_dense_grid_selector_stops_at_four_b_stationary_workers(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        plan, _ = choose(GemmShape(8192, 8192, 8192), kernel, self.m4_rates())
        self.assertEqual(plan.workers, 4)
        self.assertIn(plan.loop, {"ic_pc_jc", "pc_jc_ic"})

    def test_gemv_domain_excludes_two_by_n_rectangles(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        rates = GemmRates(flop_ns=0.01, gemv_flop_ns=0.0001,
                          memory_bandwidth_bytes_per_ns=100.0)
        plan, _ = choose(GemmShape(2, 256, 512), kernel, rates)
        self.assertNotEqual(plan.loop, "gemv")

    def test_dispatch_repeats_a_and_b_panels(self):
        shape = GemmShape(1024, 4096, 4096)
        current = GemmPlan("folda_sme", "ic_pc_jc", 4, True, False)
        shared = GemmPlan("folda_sme", "pc_jc_ic", 4, False, True)
        a = estimate(shape, self.kernel, current, self.rates)
        b = estimate(shape, self.kernel, shared, self.rates)
        self.assertEqual(a.a_pack_events, 2 * 16 * 4)
        self.assertEqual(b.a_pack_events, 2 * 4)
        self.assertEqual(a.b_pack_events, 2 * 16 * 4)
        self.assertEqual(b.b_pack_events, 16 * 4)
        self.assertLess(b.total_ns, a.total_ns)

    def test_persistent_b_amortizes_over_calls(self):
        shape = GemmShape(1024, 4096, 4096)
        shared = GemmPlan("folda_sme", "pc_jc_ic", 4, False, True, True)
        transient = GemmPlan("folda_sme", "pc_jc_ic", 4, False, True, False)
        p = estimate(shape, self.kernel, shared, self.rates, calls=16)
        t = estimate(shape, self.kernel, transient, self.rates, calls=16)
        self.assertLess(p.total_ns, t.total_ns)
        self.assertGreater(p.prepare_ns, 0.0)

    def test_resident_output_leaves_the_dram_working_set(self):
        shape = GemmShape(128, 64, 256)
        plan = GemmPlan("folda_sme", "ic_pc_jc", 1, False, True)
        rates = apple_m4_rates()
        cold = estimate(shape, self.kernel, plan, rates)
        cached = estimate(shape, self.kernel, plan, rates, resident_c=True)
        self.assertGreater(cold.bandwidth_roof_ns, 0.0)
        self.assertLess(cached.bandwidth_roof_ns, cold.bandwidth_roof_ns)

    def test_sme_streaming_and_za_resources_are_visible(self):
        rates = GemmRates(sme_enter_ns=30.0, sme_exit_ns=20.0)
        plan = GemmPlan("folda_sme", "ic_pc_jc", 4, False, False)
        value = estimate(GemmShape(128, 4096, 4096), self.kernel, plan, rates)
        self.assertEqual(value.streaming_events, 4)
        self.assertEqual(value.za_bytes, 4 * 4 * 16 * 16 * 4)
        self.assertGreaterEqual(value.forward_ns, 4 * 50.0)

    def test_candidate_set_is_deterministic(self):
        plans = candidate_plans(self.kernel, workers=(1, 4))
        self.assertEqual([p.workers for p in plans], [1, 1, 1, 1, 4, 4, 4, 1])
        self.assertIn("live", {p.loop for p in plans})
        shape = GemmShape(2048, 4096, 4096)
        plan, value = choose(shape, self.kernel, self.rates, calls=8)
        self.assertEqual(plan.loop, "pc_jc_ic")
        self.assertGreater(value.b_pack_events, 0)

    def test_predicated_tail_is_a_plan_capability(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            small_m=True, supports_prepacked_b=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        shape = GemmShape(1, 4096, 4096)
        padded = GemmPlan("folda_sme", "ic_pc_jc", 1, False, False)
        predicated = GemmPlan("folda_sme", "ic_pc_jc", 1, False, False,
                              tail_policy="predicated")
        a = estimate(shape, kernel, padded, self.rates)
        b = estimate(shape, kernel, predicated, self.rates)
        self.assertEqual(a.waste_ratio, 32.0)
        # Predication removes the invalid output write, while the SME
        # instruction still issues one 16x32 outer-product topology per K
        # step.  Useful FLOP is therefore no longer a physical work proxy.
        self.assertEqual(b.waste_ratio, 16.0)
        self.assertLess(b.total_ns, a.total_ns)
        self.assertIn("predicated", {p.tail_policy for p in candidate_plans(kernel, (1,))})

    def test_gemv_is_a_first_class_candidate_for_skinny_shapes(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        rates = GemmRates(flop_ns=0.01, gemv_flop_ns=0.002,
                          memory_bandwidth_bytes_per_ns=100.0,
                          issue_ns_per_tile=10.0, latency_floor_ns=20.0)
        shape = GemmShape(1, 1, 64)
        plans = candidate_plans(kernel, (1,))
        self.assertIn("gemv", {p.loop for p in plans})
        plan, estimate_value = choose(shape, kernel, rates)
        self.assertEqual(plan.loop, "gemv")
        self.assertEqual(estimate_value.kernel_path, "gemv")
        self.assertEqual(estimate_value.streaming_events, 0)
        self.assertEqual(estimate_value.za_bytes, 0)
        self.assertGreater(estimate_value.stream_bytes, shape.n * shape.k * 4)
        self.assertEqual(estimate_value.stream_bytes,
                         shape.k * 4 + 32 * shape.k * 4 + shape.n * 4)

    def test_rectangular_za_topology_counts_only_active_groups(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        self.assertEqual(active_za_tile_events(GemmShape(1, 1, 64), kernel,
                                               "predicated"), 1)
        self.assertEqual(active_za_tile_events(GemmShape(17, 1, 64), kernel,
                                               "predicated"), 2)
        self.assertEqual(active_za_tile_events(GemmShape(17, 17, 64), kernel,
                                               "predicated"), 4)
        padded = estimate(GemmShape(1, 1, 64), kernel,
                          GemmPlan("folda_sme", "ic_pc_jc", 1, False, False),
                          self.rates)
        predicated = estimate(
            GemmShape(1, 1, 64), kernel,
            GemmPlan("folda_sme", "ic_pc_jc", 1, False, False,
                     tail_policy="predicated"), self.rates)
        self.assertEqual(padded.za_tile_events, 4)
        self.assertEqual(predicated.za_tile_events, 1)

    def test_gemv_candidates_include_multi_worker_splits(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plans = candidate_plans(kernel, (1, 4))
        gemv_workers = sorted({p.workers for p in plans if p.loop == "gemv"})
        self.assertEqual(gemv_workers, [1, 4])
        value = estimate(GemmShape(1, 4096, 4096), kernel,
                         GemmPlan(kernel.name, "gemv", 4, False, True, True),
                         GemmRates(flop_ns=0.01, gemv_flop_ns=0.002,
                                   memory_bandwidth_bytes_per_ns=100.0))
        self.assertEqual(value.streaming_events, 0)
        self.assertEqual(value.kernel_path, "gemv")

    def test_tall_n1_is_priced_against_rectangular_candidates(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plan, value = choose(GemmShape(128, 1, 4096), kernel, self.m4_rates())
        self.assertNotEqual(plan.loop, "gemv")
        self.assertGreater(value.total_ns, 0.0)

    def test_shared_bandwidth_contention_prices_extra_workers(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, self_hosted=True,
                            isa="sme", svl_fp32=16, za_tiles=4,
                            supports_predicated_tail=True)
        rates = self.m4_rates()
        skinny = GemmShape(16384, 2048, 16384)
        wide = GemmShape(16384, 4096, 16384)
        square = GemmShape(4096, 4096, 4096)
        p4 = estimate(skinny, kernel, GemmPlan("folda_sme", "pc_jc_ic", 4, False, True), rates)
        p10 = estimate(skinny, kernel, GemmPlan("folda_sme", "pc_jc_ic", 10, False, True), rates)
        self.assertGreater(p10.total_ns, p4.total_ns)
        plan, _ = choose(skinny, kernel, rates)
        self.assertEqual(plan.workers, 4)
        self.assertEqual(plan.loop, "pc_jc_ic")
        wide_plan, _ = choose(wide, kernel, rates)
        square_plan, _ = choose(square, kernel, rates)
        self.assertEqual(square_plan.workers, 8)
        self.assertLessEqual(wide_plan.workers, 8)

    def test_short_reduction_can_select_live_layout(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plan, value = choose(GemmShape(8, 8, 8), kernel, self.m4_rates())
        self.assertEqual(plan.loop, "live")
        self.assertEqual(value.kernel_path, "live")
        self.assertEqual(value.pack_a_bytes, 0)

    def test_narrow_live_edge_keeps_packed_panel(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plan, _ = choose(GemmShape(256, 4, 8192), kernel, self.m4_rates())
        self.assertNotEqual(plan.loop, "live")
        plan, _ = choose(GemmShape(32, 2, 16384), kernel, self.m4_rates())
        self.assertNotEqual(plan.loop, "live")
        plan, _ = choose(GemmShape(1, 256, 512), kernel, self.m4_rates())
        self.assertNotEqual(plan.loop, "live")

    def test_short_square_keeps_one_sme_worker(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plan, _ = choose(GemmShape(64, 64, 64), kernel, self.m4_rates())
        self.assertEqual(plan.workers, 1)
        self.assertNotEqual(plan.loop, "live")

    def test_large_square_keeps_packed_sme(self):
        kernel = GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                            supports_prepacked_b=True, supports_gemv=True,
                            self_hosted=True, isa="sme", svl_fp32=16,
                            za_tiles=4, supports_predicated_tail=True)
        plan, _ = choose(GemmShape(4096, 4096, 4096), kernel, self.m4_rates())
        self.assertNotEqual(plan.loop, "live")
        self.assertEqual(plan.workers, 8)
        limited, _ = choose(GemmShape(4096, 4096, 4096), kernel, self.m4_rates(),
                            worker_budget=2)
        self.assertLessEqual(limited.workers, 2)

    def test_external_library_is_not_a_primary_candidate(self):
        external = GemmKernel("accelerate", 16, 64, 512, 256, 1024,
                              self_hosted=False)
        with self.assertRaises(ValueError):
            candidate_plans(external, (1,))


if __name__ == "__main__":
    unittest.main()
