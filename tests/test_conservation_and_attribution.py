"""Tests for Gate 2 five-fold conservation, 7-step waterfall 100% conservation, and non-additive counterfactuals."""

from __future__ import annotations

import unittest
from dataclasses import replace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.attribution import (
    build_counterfactual_marginal_sensitivity,
    build_seven_step_waterfall,
)
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import EvidenceRegistry, QuantFormat, RunMode, SolverMode
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import MoESpec, make_q_gate_proj_workload


class TestConservationAndAttribution(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()
        self.conservator = ConservationValidator()

    def test_gate2_param_closure_and_moe_three_stage(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=128)
        m = MappingIR(
            mapping_id="c1",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out = solve_workload(
            workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )

        # Valid 3-stage MoE (160 experts, top_k=16, shared=1, B=2 with seqs (10, 6) => T_valid=16, batch_pad=4)
        # Logical routed = 16 * 16 = 256; shared = 16; total = 272 (= 17 * 16)
        routed_logical = tuple([2] * 128 + [0] * 32)
        routed_exec = tuple([2] * 120 + [0] * 40)  # 240 executed + 16 dropped = 256
        moe_ok = MoESpec(
            num_experts=160,
            top_k=16,
            shared_experts=1,
            batch_seq_lens=(10, 6),
            expert_tokens_logical=routed_logical,
            expert_tokens_exec=routed_exec,
            dropped_tokens=16,
            shared_tokens_logical=16,
            shared_tokens_exec=16,
            m_align_slice=16,
        )
        wl_moe = replace(wl, moe_spec=moe_ok)
        rep_ok = self.conservator.validate(
            workload=wl_moe,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertTrue(rep_ok.all_passed, f"Unexpected failures: {rep_ok.blocking_failures}")

        # Broken MoE (dropped mismatch) -> Gate 2 MUST fail
        wl_bad_moe = replace(wl, moe_spec=replace(moe_ok, dropped_tokens=0))
        rep_bad_moe = self.conservator.validate(
            workload=wl_bad_moe,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertFalse(rep_bad_moe.all_passed)
        self.assertIn("GATE2_2_MOE_3STAGE", rep_bad_moe.blocking_failures)

        # Removing the specification must fail even when the graph has no edges.
        grouped = replace(wl.operators[0], op_type="grouped_linear")
        missing_spec = replace(wl, operators=(grouped,), edges=(), moe_spec=None)
        report = self.conservator.validate(
            workload=missing_spec, hw=self.hw, solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results, aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds, total_cycles=out.total_cycles,
        )
        self.assertIn("GATE2_2_MOE_3STAGE", report.blocking_failures)

        # Broken parameter closure -> Gate 2 MUST fail
        wl_bad_param = replace(wl, expected_total_params=wl.expected_total_params + 1)
        rep_bad_param = self.conservator.validate(
            workload=wl_bad_param,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertFalse(rep_bad_param.all_passed)
        self.assertIn("GATE2_1_PARAM_CLOSURE", rep_bad_param.blocking_failures)

    def test_gate2_v6_compat_downgrades_s1_roofline_and_lb_to_diagnostic_only(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=1, quant_format=QuantFormat.W4A16_RAW)
        m = MappingIR(
            mapping_id="v6_s1",
            solver_mode=SolverMode.V6_COMPAT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out = solve_workload(
            workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        # v6-compat S=1 reports fake 858.77 B/c DDR BW (> 128 B/c peak) and T_pred < T_lb
        self.assertGreater(out.operator_results[0].ddr_avg_bw, 800.0)
        rep = self.conservator.validate(
            workload=wl,
            hw=self.hw,
            solver_mode=SolverMode.V6_COMPAT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        # In v6-compat, Rate and Graham LB downgrade to DIAGNOSTIC_ONLY (non-blocking)
        self.assertTrue(rep.all_passed)
        status_map = {c.check_id: c.status for c in rep.checks}
        self.assertEqual(status_map["GATE2_4_RATE_AND_UTIL"], "DIAGNOSTIC_ONLY")
        self.assertEqual(status_map["GATE2_5_GRAHAM_LOWER_BOUND"], "DIAGNOSTIC_ONLY")

        # Under physics-strict, feeding the same impossible result MUST hard-block!
        rep_strict = self.conservator.validate(
            workload=wl,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertFalse(rep_strict.all_passed)
        self.assertIn("GATE2_4_RATE_AND_UTIL", rep_strict.blocking_failures)
        self.assertIn("GATE2_5_GRAHAM_LOWER_BOUND", rep_strict.blocking_failures)

    def test_seven_step_waterfall_exact_100pct_conservation_and_counterfactual_non_additive(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=129, quant_format=QuantFormat.W4A16_G128_SCALE)
        m = MappingIR(
            mapping_id="wf_test",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out = solve_workload(
            workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        wf = build_seven_step_waterfall(out)
        self.assertEqual(len(wf), 7)
        # Monotonic cumulative cycles
        for i in range(1, 7):
            self.assertGreaterEqual(wf[i].cumulative_cycles, wf[i - 1].cumulative_cycles - 1e-12)
        # Exact identity: sum_{j=2..7} delta_util_loss == 1 - eta_eff
        eta_eff = out.aggregate_mac_util.eta_eff_engine
        assert eta_eff is not None
        loss_sum = sum(step.delta_util_loss for step in wf[1:])
        self.assertAlmostEqual(loss_sum, 1.0 - eta_eff, places=11)

        # Counterfactual marginal sensitivity explicitly marked additive=False
        cf = build_counterfactual_marginal_sensitivity(
            workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, baseline=out
        )
        self.assertGreaterEqual(len(cf), 4)
        self.assertTrue(all(item.additive is False for item in cf))
        # Sorted descending by marginal_delta_cycles
        for i in range(1, len(cf)):
            self.assertGreaterEqual(cf[i - 1].marginal_delta_cycles, cf[i].marginal_delta_cycles)


if __name__ == "__main__":
    unittest.main()
