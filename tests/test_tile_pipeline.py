"""Tests for dual-mode tile pipeline: v6-compat 0.00% regression, physics-strict 14 anchors, Scale SRAM, dual MAC util."""

from __future__ import annotations

import unittest

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping, compute_op_buffer_footprint
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    EvidenceRegistry,
    QuantFormat,
    ResidencyState,
    RunMode,
    SolverMode,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import make_q_gate_proj_workload, make_two_op_subgraph_workload


class TestTilePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    def test_v6_compat_exact_zero_percent_deviation(self) -> None:
        """Tier 2 DoD: v6-compat matches prefill_linear_mac_utilization_v6.html with 0.00% deviation."""
        wl = make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=8192, quant_format=QuantFormat.W4A16_RAW)
        mapping = MappingIR(
            mapping_id="v6_base",
            solver_mode=SolverMode.V6_COMPAT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out = solve_workload(
            workload=wl,
            hw=self.hw,
            mapping=mapping,
            run_mode=RunMode.OFFICIAL,
            assumption_overrides={},
            registry=EvidenceRegistry(),
        )
        op = out.operator_results[0]
        self.assertAlmostEqual(op.t_useful_compute, 262144.0, places=9)
        self.assertAlmostEqual(op.t_unhidden, 22016.0, places=9)
        self.assertAlmostEqual(op.t_total, 284160.0, places=9)
        self.assertAlmostEqual((op.dual_mac_util.eta_eff_engine or 0.0) * 100.0, 262144.0 / 284160.0 * 100.0, places=9)
        self.assertAlmostEqual((op.dual_mac_util.eta_eff_engine or 0.0) * 100.0, 92.252252252, places=6)
        self.assertAlmostEqual(op.ddr_read_bytes / (1024**2), 9.0, places=9)
        self.assertAlmostEqual(op.ddr_write_bytes / (1024**2), 4.0, places=9)
        self.assertAlmostEqual(op.ddr_total_bytes / (1024**2), 13.0, places=9)
        self.assertAlmostEqual(op.ddr_avg_bw, 13.0 * (1024**2) / 284160.0, places=9)
        self.assertAlmostEqual(round(op.ddr_avg_bw, 2), 47.97, places=2)
        l1_cap = [c for c in op.capacity_budgets if c.memory_space == "L1"][0]
        l0_cap = [c for c in op.capacity_budgets if c.memory_space == "L0"][0]
        self.assertEqual(l1_cap.peak_bytes, 4 * 1024 * 1024)
        self.assertEqual(l0_cap.peak_bytes, 512 * 1024)

    def test_physics_strict_all_14_spec_reference_anchors(self) -> None:
        """Verify all 14 anchor numbers from Section 4.3 table (MDMA=256 and MDMA=128)."""
        expected_256 = {
            1: (69856.0, 1.47),
            16: (72256.0, 22.67),
            32: (74880.0, 43.76),
            64: (83712.0, 78.29),
            128: (146432.0, 89.51),
            256: (284160.0, 92.25),
            257: (288320.0, 91.28),
        }
        expected_128 = {
            1: (73968.0, 1.38),
            16: (76416.0, 21.44),
            32: (79104.0, 41.42),
            64: (84480.0, 77.58),
            128: (147456.0, 88.89),
            256: (285696.0, 91.76),
        }
        for mdma_bw, table in ((256.0, expected_256), (128.0, expected_128)):
            for seq_len, (exp_cyc, exp_pct) in table.items():
                wl = make_q_gate_proj_workload(seq_len=seq_len, k_dim=2048, n_dim=8192, quant_format=QuantFormat.W4A16_RAW)
                mapping = MappingIR(
                    mapping_id=f"ref_{mdma_bw}_{seq_len}",
                    solver_mode=SolverMode.PHYSICS_STRICT,
                    ideal_overhead_ref=True,
                    mdma_bw_override=mdma_bw,
                    operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
                )
                out = solve_workload(
                    workload=wl,
                    hw=self.hw,
                    mapping=mapping,
                    run_mode=RunMode.OFFICIAL,
                    assumption_overrides={},
                    registry=EvidenceRegistry(),
                )
                op = out.operator_results[0]
                self.assertAlmostEqual(op.t_total, exp_cyc, places=6, msg=f"MDMA={mdma_bw}, S={seq_len}")
                self.assertAlmostEqual(
                    round((op.dual_mac_util.eta_eff_engine or 0.0) * 100.0, 2),
                    exp_pct,
                    places=2,
                    msg=f"MDMA={mdma_bw}, S={seq_len}",
                )
                # Physics-strict MUST never violate Roofline or Graham lower bound
                self.assertLessEqual(op.ddr_avg_bw, 128.0 + 1e-9)
                self.assertGreaterEqual(op.t_total, out.lower_bounds.t_lb_pi - 1e-9)

        # Verify S=256 steady margins L1(DDR)=2.67x, L0=8.00x in MDMA=256 ref
        wl256 = make_q_gate_proj_workload(seq_len=256)
        m256 = MappingIR(
            mapping_id="ref_margin",
            solver_mode=SolverMode.PHYSICS_STRICT,
            ideal_overhead_ref=True,
            mdma_bw_override=256.0,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out256 = solve_workload(
            workload=wl256, hw=self.hw, mapping=m256, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        self.assertAlmostEqual(out256.operator_results[0].l1_steady_margin, 8.0 / 3.0, places=6)
        self.assertAlmostEqual(out256.operator_results[0].l0_steady_margin, 8.0, places=6)

    def test_production_physics_strict_zero_roofline_or_lb_violations_across_sweep(self) -> None:
        conservator = ConservationValidator()
        for seq_len in (1, 16, 32, 64, 128, 248, 256):
            wl = make_q_gate_proj_workload(seq_len=seq_len, quant_format=QuantFormat.W4A16_G128_SCALE)
            mapping = MappingIR(
                mapping_id=f"prod_{seq_len}",
                solver_mode=SolverMode.PHYSICS_STRICT,
                operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
            )
            out = solve_workload(
                workload=wl,
                hw=self.hw,
                mapping=mapping,
                run_mode=RunMode.OFFICIAL,
                assumption_overrides={},
                registry=EvidenceRegistry(),
            )
            rep = conservator.validate(
                workload=wl,
                hw=self.hw,
                solver_mode=SolverMode.PHYSICS_STRICT,
                operator_results=out.operator_results,
                aggregate_mac_util=out.aggregate_mac_util,
                lower_bounds=out.lower_bounds,
                total_cycles=out.total_cycles,
            )
            self.assertTrue(rep.all_passed, f"Conservation failed at S={seq_len}: {rep.blocking_failures}")

    def test_scale_sram_16kib_boundary_and_k8192_retile(self) -> None:
        checker = LegalityChecker()
        # K=512, 2048, 4096 at N0=128 -> Ping-Pong 2 KiB, 8 KiB, 16 KiB (all legal)
        for k_dim, exp_bytes in ((512, 2048), (2048, 8192), (4096, 16384)):
            wl = make_q_gate_proj_workload(seq_len=64, k_dim=k_dim, n_dim=1024, quant_format=QuantFormat.W4A16_G128_SCALE)
            om = OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128)
            fp = compute_op_buffer_footprint(wl.operators[0], om, self.hw)
            self.assertEqual(fp.scale_sram_wgt_bytes, exp_bytes)

        # K=8192 (Layer 0 down_proj), N0=128 -> Ping-Pong 32 KiB > 16 KiB WGT slot!
        wl8192 = make_q_gate_proj_workload(seq_len=64, k_dim=8192, n_dim=2048, quant_format=QuantFormat.W4A16_G128_SCALE)
        m8192 = MappingIR(
            mapping_id="k8192_overflow",
            solver_mode=SolverMode.PHYSICS_STRICT,
            enable_auto_retile=True,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        leg = checker.check(wl8192, self.hw, m8192)
        self.assertFalse(leg.is_legal)
        self.assertIn("L0_SCALE_SRAM_WGT_OVERFLOW", [d.code for d in leg.diagnostics])
        self.assertTrue(leg.auto_fixable)

        # Deterministic auto-retile shrinks k_tile (or N0) so legality passes!
        retiled, actions = auto_retile_mapping(wl8192, self.hw, m8192)
        self.assertTrue(len(actions) > 0)
        leg_after = checker.check(wl8192, self.hw, retiled)
        self.assertTrue(leg_after.is_legal, f"Still illegal after retile: {leg_after.diagnostics}")

    def test_l1_scale_residency_shrinks_max_s_from_256_to_248(self) -> None:
        checker = LegalityChecker()
        # S=248 with scale_in_l1=True fits exactly in 4 MiB L1
        wl248 = make_q_gate_proj_workload(seq_len=248, k_dim=2048, n_dim=8192, quant_format=QuantFormat.W4A16_G128_SCALE)
        m248 = MappingIR(
            mapping_id="s248_scale_l1",
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128, scale_in_l1=True),),
        )
        self.assertTrue(checker.check(wl248, self.hw, m248).is_legal)

        # S=256 with scale_in_l1=True exceeds 4 MiB L1 by 64 KiB
        wl256 = make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=8192, quant_format=QuantFormat.W4A16_G128_SCALE)
        m256 = MappingIR(
            mapping_id="s256_scale_l1",
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128, scale_in_l1=True),),
        )
        leg256 = checker.check(wl256, self.hw, m256)
        self.assertFalse(leg256.is_legal)
        self.assertIn("L1_CAPACITY_OVERFLOW", [d.code for d in leg256.diagnostics])

    def test_two_op_subgraph_and_non_mac_na_utilization(self) -> None:
        wl = make_two_op_subgraph_workload(
            seq_len=128,
            quant_format=QuantFormat.W4A16_G128_SCALE,
            residency_state=ResidencyState.RESIDENT_L1,
            include_tbd_vae=True,
        )
        mapping = MappingIR(
            mapping_id="two_op_vae",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id, l1_tile_n=1024, l0_tile_n=128) for op in wl.operators),
        )
        out = solve_workload(
            workload=wl, hw=self.hw, mapping=mapping, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        self.assertEqual(len(out.operator_results), 2)
        op_mac, op_vae = out.operator_results
        self.assertTrue(op_mac.is_mac_op)
        self.assertIsNotNone(op_mac.dual_mac_util.eta_eff_engine)
        # Pure non-MAC operator MUST report None ('N/A') for MAC util
        self.assertFalse(op_vae.is_mac_op)
        self.assertIsNone(op_vae.dual_mac_util.eta_eff_engine)
        self.assertIsNone(op_vae.dual_mac_util.eta_exec_engine)
        self.assertIsNotNone(op_vae.t_total_interval)
        assert op_vae.t_total_interval is not None
        self.assertLess(op_vae.t_total_interval.low, op_vae.t_total_interval.high)

    def test_narrow_projections_k_proj_and_router_clamped_anchors(self) -> None:
        """Verify Section 5.2 narrow projection clamp anchors: k_proj (N=256) 39.02% & Router (N=160 W16A16) 54.61%."""
        # k_proj: S=256, K=2048, N=256, W4A16_RAW, ideal-overhead ref (MDMA=256)
        wl_k = make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=256, quant_format=QuantFormat.W4A16_RAW)
        m_ref = MappingIR(
            mapping_id="narrow_ref",
            solver_mode=SolverMode.PHYSICS_STRICT,
            ideal_overhead_ref=True,
            mdma_bw_override=256.0,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out_k = solve_workload(
            workload=wl_k, hw=self.hw, mapping=m_ref, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        op_k = out_k.operator_results[0]
        self.assertAlmostEqual(op_k.t_useful_compute, 8192.0, places=6)
        self.assertAlmostEqual(op_k.t_unhidden, 12800.0, places=6)
        self.assertAlmostEqual(round((op_k.dual_mac_util.eta_eff_engine or 0.0) * 100.0, 2), 39.02, places=2)

        # Router: S=256, K=2048, N=160, W16A16 (4096 MAC/c core), N0=128 clamp
        wl_r = make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=160, quant_format=QuantFormat.W16A16)
        out_r = solve_workload(
            workload=wl_r, hw=self.hw, mapping=m_ref, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        op_r = out_r.operator_results[0]
        self.assertAlmostEqual(op_r.t_useful_compute, 20480.0, places=6)
        self.assertAlmostEqual(op_r.t_unhidden, 17024.0, places=6)
        self.assertAlmostEqual(round((op_r.dual_mac_util.eta_eff_engine or 0.0) * 100.0, 2), 54.61, places=2)


if __name__ == "__main__":
    unittest.main()
