"""Tests for Roofline ridge points, S hiding line + singularity guard, Little's Law, and 3-layer Graham bounds."""

from __future__ import annotations

import math
import unittest

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.lower_bounds import (
    compute_littles_law_ddr_cycles,
    compute_roofline_ridge_point,
    compute_s_hiding_line_ddr,
    compute_s_hiding_line_l0,
)
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    ColdFetchReason,
    EvidenceRegistry,
    QuantFormat,
    ResidencyState,
    RunMode,
    SolverMode,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import make_q_gate_proj_workload, make_two_op_subgraph_workload


class TestLowerBoundsAndRoofline(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    def test_roofline_ridge_points_exact(self) -> None:
        r_w4a4 = compute_roofline_ridge_point(self.hw, QuantFormat.W4A4)
        self.assertAlmostEqual(r_w4a4.ridge_macs_per_byte, 256.0, places=9)
        self.assertAlmostEqual(r_w4a4.ridge_ops_per_byte, 512.0, places=9)

        r_w4a16 = compute_roofline_ridge_point(self.hw, QuantFormat.W4A16_RAW)
        self.assertAlmostEqual(r_w4a16.ridge_macs_per_byte, 128.0, places=9)
        self.assertAlmostEqual(r_w4a16.ridge_ops_per_byte, 256.0, places=9)

        r_w16a16 = compute_roofline_ridge_point(self.hw, QuantFormat.W16A16)
        self.assertAlmostEqual(r_w16a16.ridge_macs_per_byte, 32.0, places=9)
        self.assertAlmostEqual(r_w16a16.ridge_ops_per_byte, 64.0, places=9)

    def test_s_hiding_line_all_spec_anchors_and_singularity_guard(self) -> None:
        # K=2048: raw=74 (aligned 76), g=128 -> 76
        r2048_raw = compute_s_hiding_line_ddr(k_dim=2048, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r2048_raw.s_min_exact, 74.0)
        self.assertEqual(r2048_raw.s_min_slice_aligned, 76.0)
        self.assertFalse(r2048_raw.singularity_triggered)

        r2048_g128 = compute_s_hiding_line_ddr(k_dim=2048, b_w=0.515625, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r2048_g128.s_min_exact, 76.0)

        # K=512 (down_proj): raw=128, g=128 -> 132
        r512_raw = compute_s_hiding_line_ddr(k_dim=512, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r512_raw.s_min_exact, 128.0)
        r512_g128 = compute_s_hiding_line_ddr(k_dim=512, b_w=0.515625, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r512_g128.s_min_exact, 132.0)

        # K=4096 (o_proj): raw=69 (aligned 72), g=128 -> 71 (aligned 72)
        r4096_raw = compute_s_hiding_line_ddr(k_dim=4096, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r4096_raw.s_min_exact, 69.0)
        self.assertEqual(r4096_raw.s_min_slice_aligned, 72.0)
        r4096_g128 = compute_s_hiding_line_ddr(k_dim=4096, b_w=0.515625, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r4096_g128.s_min_exact, 71.0)
        self.assertEqual(r4096_g128.s_min_slice_aligned, 72.0)

        # K=8192 (Layer 0 down_proj): raw=67 (aligned 68), g=128 -> 69 (aligned 72)
        r8192_raw = compute_s_hiding_line_ddr(k_dim=8192, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r8192_raw.s_min_exact, 67.0)
        self.assertEqual(r8192_raw.s_min_slice_aligned, 68.0)
        r8192_g128 = compute_s_hiding_line_ddr(k_dim=8192, b_w=0.515625, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertEqual(r8192_g128.s_min_exact, 69.0)
        self.assertEqual(r8192_g128.s_min_slice_aligned, 72.0)

        # L1->L0 hiding line (MDMA 128 B/c/s): raw=64, g=128 -> 66
        self.assertEqual(compute_s_hiding_line_l0(b_w=0.5, mdma_bw_per_slice=128.0, mac_core=16384.0), 64.0)
        self.assertEqual(compute_s_hiding_line_l0(b_w=0.515625, mdma_bw_per_slice=128.0, mac_core=16384.0), 66.0)

        # Singularity guard: K=256 (denom=0) and K=128 (denom=-1) -> +inf
        sing0 = compute_s_hiding_line_ddr(k_dim=256, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertTrue(sing0.singularity_triggered)
        self.assertTrue(math.isinf(sing0.s_min_exact))
        self.assertTrue(math.isinf(sing0.s_min_slice_aligned))

        sing_neg = compute_s_hiding_line_ddr(k_dim=128, b_w=0.5, b_o=2.0, bw_ddr_eff=128.0, mac_core=16384.0)
        self.assertTrue(sing_neg.singularity_triggered)
        self.assertTrue(math.isinf(sing_neg.s_min_exact))

    def test_littles_law_ddr_and_two_cold_fetch_predicates(self) -> None:
        # Spec worked example: B_req=4KiB, N_out=8, L=1024 -> BW_sust=32 B/c; 512 KiB -> 16,384 cyc
        res = compute_littles_law_ddr_cycles(
            b_tile_ddr=512 * 1024,
            bw_ddr_eff=128.0,
            l_ddr=1024,
            b_req=4096,
            n_outstanding=8,
            cold_fetch_reason=ColdFetchReason.NONE,
        )
        self.assertAlmostEqual(res.b_hide_bytes, 128 * 1024, places=6)
        self.assertAlmostEqual(res.bw_ddr_sustained, 32.0, places=9)
        self.assertAlmostEqual(res.t_ddr_bus_cycles, 16384.0, places=9)
        self.assertFalse(res.cold_fetch_applied)

        # Predicate 1: PROLOGUE_COLD_FETCH with small payload (<= in_flight_cap) -> max(1024, B/128)
        cold_small = compute_littles_law_ddr_cycles(
            b_tile_ddr=16 * 1024,
            bw_ddr_eff=128.0,
            l_ddr=1024,
            b_req=8192,
            n_outstanding=16,
            cold_fetch_reason=ColdFetchReason.PROLOGUE_COLD_FETCH,
        )
        self.assertTrue(cold_small.cold_fetch_applied)
        self.assertAlmostEqual(cold_small.t_ddr_bus_cycles, 1024.0, places=9)

        # Predicate 2: INDIRECT_DEREF_COLD_FETCH with large payload (> in_flight_cap) -> B/BW_sust + 1024
        cold_indir = compute_littles_law_ddr_cycles(
            b_tile_ddr=512 * 1024,
            bw_ddr_eff=128.0,
            l_ddr=1024,
            b_req=4096,
            n_outstanding=8,
            cold_fetch_reason=ColdFetchReason.INDIRECT_DEREF_COLD_FETCH,
        )
        self.assertTrue(cold_indir.cold_fetch_applied)
        self.assertAlmostEqual(cold_indir.t_ddr_bus_cycles, 16384.0 + 1024.0, places=9)

    def test_graham_three_layer_lower_bound_hierarchy_single_and_two_op(self) -> None:
        # Single op
        wl1 = make_q_gate_proj_workload(seq_len=256)
        m1 = MappingIR(
            mapping_id="m1",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out1 = solve_workload(
            workload=wl1, hw=self.hw, mapping=m1, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        lb1 = out1.lower_bounds
        self.assertLessEqual(lb1.t_phys_abs_lb, lb1.t_lb_pi + 1e-6)
        self.assertLessEqual(lb1.t_lb_pi, out1.total_cycles + 1e-6)
        self.assertGreaterEqual(out1.operator_results[0].t_total, out1.operator_results[0].t_overlap_lb)

        # Two-op DAG (serial G2 + data edge -> span_lb equals sum of per-window overlap LBs)
        wl2 = make_two_op_subgraph_workload(seq_len=128, residency_state=ResidencyState.RESIDENT_L1)
        m2 = MappingIR(
            mapping_id="m2",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id, l1_tile_n=1024, l0_tile_n=128) for op in wl2.operators),
        )
        out2 = solve_workload(
            workload=wl2, hw=self.hw, mapping=m2, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        lb2 = out2.lower_bounds
        expected_span = sum(lb2.per_window_overlap_lb.values())
        self.assertAlmostEqual(lb2.t_span_lb, expected_span, places=6)
        self.assertLessEqual(lb2.t_phys_abs_lb, lb2.t_lb_pi + 1e-6)
        self.assertLessEqual(lb2.t_lb_pi, out2.total_cycles + 1e-6)


if __name__ == "__main__":
    unittest.main()
