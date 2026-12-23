"""Targeted regression tests for every P0, P1, and P2 finding from the Phase 1A systematic code review."""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.cli import main as cli_main
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.legality import LegalityChecker
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    CoverageTag,
    EngineType,
    EvidenceRegistry,
    EvidenceType,
    OptimalityLevel,
    QuantFormat,
    ResidencyState,
    ResultVerdict,
    RunMode,
    SolverMode,
    StateName,
    load_yaml_file,
    sha256_bytes,
)
from perf_agent.ir.mapping import MappingIR, OnlineFifoFusionConfig, OperatorMapping
from perf_agent.ir.result_evidence import DiagnosisClaim, NarrativePayload, SoftwareRecommendation
from perf_agent.ir.workload import (
    OperatorNode,
    TensorEdge,
    make_q_gate_proj_workload,
    make_two_op_subgraph_workload,
)
from perf_agent.orchestrator.runner import run_perf_analysis
from perf_agent.reporting.gate_verifier import (
    _UNIT_DIMENSION,
    extract_numeric_claims,
    verify_gate3_narrative,
)
from perf_agent.store.content_store import ContentAddressedStore

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestReviewRegressions(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    # ------------------------------------------------------------------
    # P0-1: Gate 3 anti-hallucination (all 6 bypass vectors blocked)
    # ------------------------------------------------------------------
    def test_p0_1_gate3_six_adversarial_bypasses_blocked(self) -> None:
        reg = EvidenceRegistry()
        ev_tot = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_vae = reg.register(
            namespace="op_03_silu",
            metric_name="total_cycles",
            value=4096.0,
            unit="cycles",
            evidence_type=EvidenceType.TBD,
            source="non_mac_solver:VAE",
        )
        # Build a non-MAC op result so Gate 3 knows op_03_silu is non-MAC
        wl_tbd = make_two_op_subgraph_workload(seq_len=64, include_tbd_vae=True)
        m_tbd = MappingIR(
            mapping_id="g3_tbd",
            solver_mode=SolverMode.PHYSICS_STRICT,
            enable_auto_retile=True,
            operator_mappings=(
                OperatorMapping(op_id="op_01_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),
                OperatorMapping(op_id="op_02_o_proj", l1_tile_n=512, l0_tile_n=64, s_tile=64),
                OperatorMapping(op_id="op_03_silu_vae", l1_tile_n=512, l0_tile_n=64, s_tile=64),
            ),
        )
        out_tbd = solve_workload(
            workload=wl_tbd,
            hw=self.hw,
            mapping=m_tbd,
            run_mode=RunMode.OFFICIAL,
            assumption_overrides={},
            registry=EvidenceRegistry(),
        )

        bypass_cases = [
            (
                "pure_8_digit_decimal_not_stripped_as_sha",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b1",
                            text="Latency is 99999999 cycles (fabricated 8-digit number).",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "scientific_notation_bypass",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b2a",
                            text="Latency is 1e9 cycles under steady state.",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "c_suffix_bypass",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b2b",
                            text="Latency is 999999c in steady state.",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "negative_number_bypass",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b2c",
                            text="Latency is -284160 cycles.",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "unitless_silent_x1024_bypass",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b3",
                            text="Latency is 277.50 cycles (missing Ki unit).",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "ki_loose_tolerance_bypass",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b4",
                            text="Latency is 278.80 Ki cycles (1331 cycles off from 277.50 Ki).",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "scope_gate_in_diagnosis_claim_cn",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b5a",
                            text="总延迟 284,160 cycles，建议扩容 L1 以消除瓶颈。",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "scope_gate_in_diagnosis_claim_en",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b5b",
                            text="Total 284,160 cycles; evaluate silicon area and PPA-E trade-offs.",
                            evidence_ids=(ev_tot.evidence_id,),
                        ),
                    )
                ),
            ),
            (
                "non_mac_numeric_util_without_op_id",
                NarrativePayload(
                    diagnosis_claims=(
                        DiagnosisClaim(
                            claim_id="b6",
                            text="该 VAE 向量算子的 MAC 利用率为 4096 cycles。",
                            evidence_ids=(ev_vae.evidence_id,),
                        ),
                    )
                ),
            ),
        ]

        for name, payload in bypass_cases:
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
                operator_results=out_tbd.operator_results,
            )
            self.assertFalse(res.passed, f"P0-1 bypass {name!r} was NOT blocked by Gate 3!")

        # Positive sanity: real hex SHA + exact Ki (277.50 Ki) + exact cycles (284,160) MUST pass
        good = NarrativePayload(
            diagnosis_claims=(
                DiagnosisClaim(
                    claim_id="good_1",
                    text="Commit 783b5578f7718ab1a3d2bd39b99fb2851df2a0b5 latency is 284,160 cycles (277.50 Ki).",
                    evidence_ids=(ev_tot.evidence_id,),
                ),
            ),
            recommendations=(
                SoftwareRecommendation(
                    rec_id="good_rec",
                    action_type="tiling",
                    text="Adjust software tiling around 284,160 cycles.",
                    evidence_ids=(ev_tot.evidence_id,),
                ),
            ),
        )
        res_good = verify_gate3_narrative(
            narrative=good,
            evidence_map=reg.records,
            optimality_level=OptimalityLevel.SINGLE_POLICY,
            run_mode=RunMode.OFFICIAL,
            scenario_watermark=False,
            coverage_tag=CoverageTag.EXTRAPOLATED,
            operator_results=out_tbd.operator_results,
        )
        self.assertTrue(res_good.passed, f"Valid narrative falsely rejected: {res_good.violations}")

    # ------------------------------------------------------------------
    # P0-2: analysis.html embedded <script id="irData"> valid & XSS-safe JSON
    # ------------------------------------------------------------------
    def test_p0_2_html_embedded_ir_json_is_valid_and_xss_safe(self) -> None:
        wl = replace(
            make_q_gate_proj_workload(seq_len=64),
            workload_id="wl_</script><img src=x onerror=alert(1)>",
        )
        mapping = MappingIR(
            mapping_id="map_html_json_test",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        out = run_perf_analysis(workload=wl, hw=self.hw, mapping=mapping, run_mode=RunMode.OFFICIAL)
        m = re.search(
            r'<script id="irData" type="application/json">(.*?)</script>',
            out.analysis_html,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "Missing <script id='irData'> in analysis.html")
        raw_json = m.group(1)  # type: ignore[union-attr]
        self.assertNotIn("&quot;", raw_json)
        self.assertNotIn("</script>", raw_json)
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["run_id"], out.result.run_id)
        self.assertEqual(parsed["result_verdict"], "COMPLETE")
        self.assertAlmostEqual(parsed["total_cycles"], out.result.total_cycles, places=6)

    # ------------------------------------------------------------------
    # P0-3: Epilogue drain, non-divisible N1%N0, and L1/L0 ledger conservation
    # ------------------------------------------------------------------
    def test_p0_3_epilogue_drain_non_divisible_n1_n0_and_l1_l0_ledger_conservation(self) -> None:
        # 1. N1=1000, N0=128 (1000 % 128 = 104 != 0) + K-tiling (k_tile=1024)
        wl = make_q_gate_proj_workload(seq_len=64, k_dim=2048, n_dim=4096, quant_format=QuantFormat.W4A16_RAW)
        mapping = MappingIR(
            mapping_id="non_div_n1_n0_ktile",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(
                OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1000, l0_tile_n=128, k_tile=1024),
            ),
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
        led = op.traffic_ledger
        # Exact logical output written to L1 (including last subtile and non-divisible prev_n0=104)
        self.assertAlmostEqual(led.l3_phys_mem_wr_bytes["L1"]["Out"], float(64 * 4096 * 2), places=6)
        # Exact L1 conservation: L3_rd + L3_wr == L4
        l1_l3 = sum(led.l3_phys_mem_rd_bytes["L1"].values()) + sum(led.l3_phys_mem_wr_bytes["L1"].values())
        self.assertAlmostEqual(l1_l3, led.l4_link_bytes["L1"], places=6)
        # Exact L0 Wgt without Act double-counting
        self.assertAlmostEqual(
            led.l3_phys_mem_wr_bytes["L0"]["Wgt"],
            led.l3_phys_mem_rd_bytes["L1"]["Wgt"] * self.hw.configured_spec.num_slices,
            places=6,
        )
        self.assertAlmostEqual(
            sum(led.l3_phys_mem_wr_bytes["L0"].values()),
            led.l4_link_bytes["L1_to_L0"],
            places=6,
        )
        # Gate 2 Check 3 must PASS
        cons = ConservationValidator().validate(
            workload=wl,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=out.operator_results,
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertTrue(cons.all_passed, f"Gate 2 failed on N1%N0!=0 + K-tile: {cons.blocking_failures}")

        # 2. Online FIFO Epilogue T_drain(Out_last_sub) strictly accounted
        wl_fifo = replace(
            wl,
            workload_id="wl_fifo_epilogue",
            edges=(
                TensorEdge(
                    edge_id="e_out",
                    src_op="op_q_gate_proj",
                    dst_op="sink_dummy",
                    tensor_id="out",
                    logical_bytes=float(64 * 4096 * 2),
                    residency_state=ResidencyState.FUSED_ONLINE_FIFO,
                ),
            ),
        )
        m_no_fifo = MappingIR(
            mapping_id="no_fifo_ref",
            solver_mode=SolverMode.PHYSICS_STRICT,
            ideal_overhead_ref=True,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        m_fifo = MappingIR(
            mapping_id="with_fifo_ref",
            solver_mode=SolverMode.PHYSICS_STRICT,
            ideal_overhead_ref=True,
            operator_mappings=(
                OperatorMapping(
                    op_id="op_q_gate_proj",
                    l1_tile_n=1024,
                    l0_tile_n=128,
                    online_fifo_fusion=OnlineFifoFusionConfig(enabled=True),
                ),
            ),
        )
        out_no_fifo = solve_workload(
            workload=wl_fifo, hw=self.hw, mapping=m_no_fifo, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        out_fifo = solve_workload(
            workload=wl_fifo, hw=self.hw, mapping=m_fifo, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        expected_last_sub_drain = float(64 * 128 * 2) / float(self.hw.configured_spec.online_fifo.link_bw_bytes_per_cycle)
        self.assertAlmostEqual(
            out_fifo.operator_results[0].t_epilogue - out_no_fifo.operator_results[0].t_epilogue,
            expected_last_sub_drain,
            places=6,
        )

        # 3. Negative Gate 2 Check 3 test: corrupted L0 ledger MUST be caught
        bad_led = replace(led, l4_link_bytes={**led.l4_link_bytes, "L1_to_L0": led.l4_link_bytes["L1_to_L0"] + 99999.0})
        bad_op = replace(op, traffic_ledger=bad_led)
        cons_bad = ConservationValidator().validate(
            workload=wl,
            hw=self.hw,
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_results=(bad_op,),
            aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=out.lower_bounds,
            total_cycles=out.total_cycles,
        )
        self.assertFalse(cons_bad.all_passed)
        self.assertIn("GATE2_3_CAPACITY_AND_TRAFFIC", cons_bad.blocking_failures)

    # ------------------------------------------------------------------
    # P0-4: Two-op subgraph T_phys_abs_lb strictly mapping-independent
    # ------------------------------------------------------------------
    def test_p0_4_two_op_t_phys_abs_lb_strictly_mapping_independent(self) -> None:
        m = MappingIR(
            mapping_id="two_op_inv",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(
                OperatorMapping(op_id="op_01_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),
                OperatorMapping(op_id="op_02_o_proj", l1_tile_n=512, l0_tile_n=64, s_tile=64),
            ),
        )
        wl_l1 = make_two_op_subgraph_workload(seq_len=64, residency_state=ResidencyState.RESIDENT_L1)
        wl_ddr = make_two_op_subgraph_workload(seq_len=64, residency_state=ResidencyState.MATERIALIZED_DDR)
        wl_fifo = make_two_op_subgraph_workload(seq_len=64, residency_state=ResidencyState.FUSED_ONLINE_FIFO)

        out_l1 = solve_workload(
            workload=wl_l1, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        out_ddr = solve_workload(
            workload=wl_ddr, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )
        out_fifo = solve_workload(
            workload=wl_fifo, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        )

        # T_phys_abs_lb MUST be 100% invariant to internal edge residency mapping!
        self.assertAlmostEqual(out_l1.lower_bounds.t_phys_abs_lb, out_ddr.lower_bounds.t_phys_abs_lb, places=9)
        self.assertAlmostEqual(out_l1.lower_bounds.t_phys_abs_lb, out_fifo.lower_bounds.t_phys_abs_lb, places=9)
        # Meanwhile conditioned DDR traffic & T_total strictly reflect DDR materialization
        self.assertGreater(
            sum(r.ddr_total_bytes for r in out_ddr.operator_results),
            sum(r.ddr_total_bytes for r in out_l1.operator_results),
        )
        for out in (out_l1, out_ddr, out_fifo):
            self.assertLessEqual(out.lower_bounds.t_phys_abs_lb, out.lower_bounds.t_lb_pi + 1e-9)
            self.assertLessEqual(out.lower_bounds.t_lb_pi, out.total_cycles + 1e-9)

    # ------------------------------------------------------------------
    # P0-5: DVE (TBD-DVE-SPEC) & official/scenario mode contract
    # ------------------------------------------------------------------
    def test_p0_5_dve_tbd_official_partial_scenario_override_and_missing_override_partial(self) -> None:
        base_wl = make_q_gate_proj_workload(seq_len=64, k_dim=512, n_dim=512, quant_format=QuantFormat.W4A16_RAW)
        wl_dve = replace(
            base_wl,
            workload_id="wl_dve_linear",
            operators=(
                OperatorNode(
                    op_id="op_dve_matmul",
                    op_type="linear",
                    m_tokens=64,
                    k_dim=512,
                    n_dim=512,
                    quant_format=QuantFormat.W4A16_RAW,
                    engine_hint=EngineType.DVE,
                    uses_tbd_engine=True,
                    tbd_item_ids=("TBD-DVE-SPEC",),
                ),
            ),
        )
        m_dve = MappingIR(
            mapping_id="m_dve",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_dve_matmul", l1_tile_n=256, l0_tile_n=64),),
        )

        # 1. Official mode -> PARTIAL + non-degenerate [576, 512] interval
        r_off = run_perf_analysis(workload=wl_dve, hw=self.hw, mapping=m_dve, run_mode=RunMode.OFFICIAL)
        self.assertEqual(r_off.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertFalse(r_off.result.scenario_watermark)
        self.assertIsNotNone(r_off.result.total_cycles_interval)
        assert r_off.result.total_cycles_interval is not None
        self.assertLess(r_off.result.total_cycles_interval.low, r_off.result.total_cycles_interval.high)
        self.assertTrue(any(u.item_id == "TBD-DVE-SPEC" for u in r_off.result.unresolved_items))

        # 2. Scenario mode WITH explicit override -> COMPLETE + SCENARIO_ASSUMED + override actually applied
        r_scen_ok = run_perf_analysis(
            workload=wl_dve,
            hw=self.hw,
            mapping=m_dve,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"dve_peak_macs_per_cycle": 576},
        )
        self.assertEqual(r_scen_ok.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertTrue(r_scen_ok.result.scenario_watermark)
        self.assertLess(r_scen_ok.result.total_cycles, r_off.result.total_cycles)
        self.assertAlmostEqual(r_scen_ok.result.total_cycles, r_off.result.total_cycles_interval.low, places=6)
        self.assertTrue(r_scen_ok.result.conservation_report.all_passed)

        # 3. Scenario mode WITHOUT required override -> MUST stay PARTIAL (never silently COMPLETE)
        r_scen_missing = run_perf_analysis(
            workload=wl_dve,
            hw=self.hw,
            mapping=m_dve,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={},
        )
        self.assertEqual(r_scen_missing.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertTrue(r_scen_missing.result.scenario_watermark)
        self.assertIsNotNone(r_scen_missing.result.total_cycles_interval)

        # 4. VAE in scenario mode WITHOUT required override -> also MUST stay PARTIAL
        wl_vae = make_two_op_subgraph_workload(seq_len=64, include_tbd_vae=True)
        m_vae = MappingIR(
            mapping_id="m_vae",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(
                OperatorMapping(op_id="op_01_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),
                OperatorMapping(op_id="op_02_o_proj", l1_tile_n=512, l0_tile_n=64, s_tile=64),
                OperatorMapping(op_id="op_03_silu_vae", l1_tile_n=512, l0_tile_n=64, s_tile=64),
            ),
        )
        r_vae_missing = run_perf_analysis(
            workload=wl_vae,
            hw=self.hw,
            mapping=m_vae,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={},
        )
        self.assertEqual(r_vae_missing.result.result_verdict, ResultVerdict.PARTIAL)

    # ------------------------------------------------------------------
    # P0-6: Zero/negative tile guard & non-MAC L1 capacity overflow
    # ------------------------------------------------------------------
    def test_p0_6_zero_negative_tile_and_non_mac_l1_overflow_caught_by_gate4(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=64)
        for bad_kwargs in ({"s_tile": 0}, {"s_tile": -4}, {"k_tile": 0}, {"k_tile": -128}):
            m = MappingIR(
                mapping_id="bad_tile",
                solver_mode=SolverMode.PHYSICS_STRICT,
                operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128, **bad_kwargs),),
            )
            out = run_perf_analysis(workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL)
            self.assertEqual(out.result.result_verdict, ResultVerdict.INVALID)
            self.assertIn("INVALID_TILE_DIM", [d.code for d in out.result.legality_diagnostics])

        # Non-MAC VAE op exceeding 4 MiB L1 (2,000,000 elems * (2B in + 2B out) = 8,000,000 B > 4 MiB)
        wl_big_vae = replace(
            wl,
            workload_id="wl_big_vae",
            expected_total_params=0,
            operators=(
                OperatorNode(
                    op_id="op_big_vae",
                    op_type="silu",
                    m_tokens=1024,
                    k_dim=2048,
                    n_dim=2048,
                    quant_format=QuantFormat.W16A16,
                    engine_hint=EngineType.VAE,
                    is_mac_op=False,
                    vector_elements=2_097_152,
                    uses_tbd_engine=True,
                    tbd_item_ids=("TBD-VAE-SPEC",),
                ),
            ),
        )
        m_untiled = MappingIR(
            mapping_id="m_big_vae_untiled",
            solver_mode=SolverMode.PHYSICS_STRICT,
            enable_auto_retile=False,
            operator_mappings=(OperatorMapping(op_id="op_big_vae", l1_tile_n=2048, l0_tile_n=128),),
        )
        out_inv = run_perf_analysis(workload=wl_big_vae, hw=self.hw, mapping=m_untiled, run_mode=RunMode.OFFICIAL)
        self.assertEqual(out_inv.result.result_verdict, ResultVerdict.INVALID)
        self.assertIn("L1_CAPACITY_OVERFLOW", [d.code for d in out_inv.result.legality_diagnostics])

        # With auto-retile enabled, non-MAC L1 overflow is resolved cleanly
        m_retile = replace(m_untiled, enable_auto_retile=True)
        out_ok = run_perf_analysis(workload=wl_big_vae, hw=self.hw, mapping=m_retile, run_mode=RunMode.OFFICIAL)
        self.assertEqual(out_ok.result.result_verdict, ResultVerdict.PARTIAL)

        # P2-1: DVE/TRANS edge with materialized_ddr + unaligned MAC output inner dim caught by Gate 4
        wl_bad_align = make_q_gate_proj_workload(seq_len=64, k_dim=2048, n_dim=100)  # 100 * 2B = 200B % 64 != 0
        m_align = MappingIR(
            mapping_id="m_align",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=100, l0_tile_n=64),),
        )
        leg_align = LegalityChecker().check(wl_bad_align, self.hw, m_align)
        self.assertIn("TENSOR_INNER_DIM_ALIGN_64B", [d.code for d in leg_align.diagnostics])

    # ------------------------------------------------------------------
    # P1-2: Zero-dependency stdlib YAML fallback works without PyYAML
    # ------------------------------------------------------------------
    def test_p1_2_zero_dependency_stdlib_yaml_fallback(self) -> None:
        cfg_dir = REPO_ROOT / "configs"
        yaml_files = sorted(cfg_dir.rglob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 3)
        baseline = {str(p): load_yaml_file(p) for p in yaml_files}
        hw_baseline = load_hardware_performance_ir()

        with mock.patch.dict(sys.modules, {"yaml": None}):
            fallback = {str(p): load_yaml_file(p) for p in yaml_files}
            hw_fallback = load_hardware_performance_ir()

        self.assertEqual(baseline, fallback)
        self.assertEqual(hw_baseline, hw_fallback)

    # ------------------------------------------------------------------
    # P1-3: Cross-directory determinism & zero absolute paths in artifacts
    # ------------------------------------------------------------------
    def test_p1_3_cross_directory_determinism_and_no_local_paths_in_artifacts(self) -> None:
        artifact_names = (
            "workload_ir.json",
            "hardware_performance_ir.json",
            "mapping_ir.json",
            "result_evidence_ir.json",
            "evidence_manifest.json",
            "run_manifest.json",
            "summary.md",
            "analysis.html",
        )
        with tempfile.TemporaryDirectory(prefix="perf_alpha_") as tmp_a, tempfile.TemporaryDirectory(
            prefix="perf_beta_nested_"
        ) as tmp_b:
            out_a = Path(tmp_a) / "run_one"
            out_b = Path(tmp_b) / "deep" / "run_two"
            for out_dir in (out_a, out_b):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "run",
                            "--workload",
                            "q_gate_proj",
                            "--seq-len",
                            "128",
                            "--quant",
                            "W4A16_G128_SCALE",
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)

            for fname in artifact_names:
                raw_a = (out_a / fname).read_bytes()
                raw_b = (out_b / fname).read_bytes()
                self.assertEqual(
                    sha256_bytes(raw_a),
                    sha256_bytes(raw_b),
                    f"Artifact {fname} differed across output directories!",
                )
                txt = raw_a.decode("utf-8")
                self.assertNotIn(tmp_a, txt)
                self.assertNotIn("/home/", txt)

    # ------------------------------------------------------------------
    # P1-4 + P2-4: Tier C PARTIAL persists full delivery bundle & HITL run_id
    # ------------------------------------------------------------------
    def test_p1_4_tier_c_partial_persists_full_delivery_bundle(self) -> None:
        m = MappingIR(
            mapping_id="m_tier_c",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj"),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "tier_c_partial"
            out = run_perf_analysis(
                workload=None,
                hw=self.hw,
                mapping=m,
                run_mode=RunMode.OFFICIAL,
                output_dir=out_dir,
            )
            self.assertEqual(out.result.result_verdict, ResultVerdict.PARTIAL)
            self.assertTrue(out.result.missing_inputs_checklist)
            self.assertEqual(
                [t.to_state for t in out.result.state_trace],
                [StateName.PLANNING, StateName.WAITING_FOR_INPUT, StateName.DELIVERING, StateName.TERMINATED],
            )
            self.assertIsNotNone(out.bundle)
            for fname in (
                "workload_ir.json",
                "hardware_performance_ir.json",
                "mapping_ir.json",
                "result_evidence_ir.json",
                "evidence_manifest.json",
                "run_manifest.json",
                "summary.md",
                "analysis.html",
            ):
                self.assertTrue((out_dir / fname).exists(), f"Tier C PARTIAL missing {fname}")

            self.assertIn("Missing Inputs Checklist", out.summary_md)
            match = re.search(
                r'<script id="irData" type="application/json">(.*?)</script>',
                out.analysis_html,
                re.DOTALL,
            )
            self.assertIsNotNone(match)
            parsed = json.loads(match.group(1))  # type: ignore[union-attr]
            self.assertEqual(parsed["result_verdict"], "PARTIAL")

        # P2-4: HITL callback recomputes run_id to match supplied workload
        wl = make_q_gate_proj_workload(seq_len=64)
        out_direct = run_perf_analysis(workload=wl, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL)
        out_hitl = run_perf_analysis(
            workload=None,
            hw=self.hw,
            mapping=m,
            run_mode=RunMode.OFFICIAL,
            hitl_input_callback=lambda _missing: (wl, None),
        )
        self.assertEqual(out_hitl.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertEqual(out_hitl.result.run_id, out_direct.result.run_id)

    # ------------------------------------------------------------------
    # P1-5: everest_rtl_2slice honors 2 slices and reference_only
    # ------------------------------------------------------------------
    def test_p1_5_everest_rtl_2slice_respects_2_slices_and_reference_only(self) -> None:
        hw2 = load_hardware_performance_ir(profile_id="everest_rtl_2slice")
        self.assertTrue(hw2.reference_only)
        self.assertEqual(hw2.configured_spec.num_slices, 2)
        self.assertEqual(hw2.theoretical_peak.num_slices, 2)
        self.assertEqual(hw2.configured_spec.hardware_id, 0x0000_0002)
        self.assertEqual(hw2.theoretical_peak.core_tae_peak_macs(QuantFormat.W4A16_RAW), 2 * 4096)

    # ------------------------------------------------------------------
    # P1-6: CLI --workload two_op defaults to COMPLETE (explicit illegal tile -> INVALID)
    # ------------------------------------------------------------------
    def test_p1_6_cli_default_two_op_runs_complete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cli_main(
                    [
                        "run",
                        "--workload",
                        "two_op",
                        "--mode",
                        "official",
                        "--out-dir",
                        str(Path(tmp) / "two_op_ok"),
                    ]
                )
            self.assertEqual(rc_ok, 0)
            resp_ok = json.loads(buf_ok.getvalue())
            self.assertEqual(resp_ok["verdict"], "COMPLETE")

            # Explicit oversized tile without --auto-retile still cleanly returns INVALID
            buf_bad = io.StringIO()
            with redirect_stdout(buf_bad):
                rc_bad = cli_main(
                    [
                        "run",
                        "--workload",
                        "two_op",
                        "--l1-tile",
                        "1024",
                        "--l0-tile",
                        "128",
                        "--out-dir",
                        str(Path(tmp) / "two_op_bad"),
                    ]
                )
            self.assertEqual(rc_bad, 0)
            resp_bad = json.loads(buf_bad.getvalue())
            self.assertEqual(resp_bad["verdict"], "INVALID")

    # ------------------------------------------------------------------
    # P1-1 & P1-7: Zero personal paths or internal tracking metadata in repo
    # ------------------------------------------------------------------
    def test_p1_1_and_p1_7_no_personal_paths_or_internal_tracking_ids(self) -> None:
        forbidden = (
            "/home/" + "chaishuangzhi",
            "gerrit_" + "change",
            "jira_" + "key",
            "HK6K" + "51SW",
            "172." + "16.",
        )
        scan_paths = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "pyproject.toml",
            *(REPO_ROOT / "src").rglob("*.py"),
            *(REPO_ROOT / "tests").rglob("*.py"),
            *(REPO_ROOT / "configs").rglob("*"),
        ]
        for path in scan_paths:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertNotIn(pat, text, f"Forbidden pattern {pat!r} found in {path}")

    # ------------------------------------------------------------------
    # P1-R2-1: FSM is_terminal & Planning/Executing/Validating exception guards
    # ------------------------------------------------------------------
    def test_p1_r2_1_exception_guards_planning_and_execution_gracefully_terminate_failed(self) -> None:
        from perf_agent.orchestrator.state_machine import BoundedOrchestratorFSM

        fsm = BoundedOrchestratorFSM()
        self.assertFalse(fsm.is_terminal)
        fsm.fail("synthetic failure")
        self.assertTrue(fsm.is_terminal)

        m = MappingIR(
            mapping_id="m_exc_guard",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )

        # 1. Planning / HITL exception -> gracefully returns ResultVerdict.FAILED (no AttributeError!)
        def _boom_hitl(_missing: tuple[str, ...]) -> tuple[None, None]:
            raise RuntimeError("boom in HITL")

        r_plan_fail = run_perf_analysis(
            workload=None,
            hw=self.hw,
            mapping=m,
            run_mode=RunMode.OFFICIAL,
            hitl_input_callback=_boom_hitl,
        )
        self.assertEqual(r_plan_fail.result.result_verdict, ResultVerdict.FAILED)
        self.assertEqual(r_plan_fail.result.state_trace[-1].to_state, StateName.TERMINATED)
        self.assertTrue(any("boom in HITL" in msg for msg in r_plan_fail.result.missing_inputs_checklist))

        # 2. Executing / Validating exception -> also gracefully terminates with ResultVerdict.FAILED
        wl = make_q_gate_proj_workload(seq_len=64)

        def _boom_narrative(_attempt: int, _reg: EvidenceRegistry) -> NarrativePayload:
            raise RuntimeError("boom in Validating")

        r_exec_fail = run_perf_analysis(
            workload=wl,
            hw=self.hw,
            mapping=m,
            run_mode=RunMode.OFFICIAL,
            narrative_provider=_boom_narrative,
        )
        self.assertEqual(r_exec_fail.result.result_verdict, ResultVerdict.FAILED)
        self.assertEqual(r_exec_fail.result.state_trace[-1].to_state, StateName.TERMINATED)
        self.assertTrue(any("boom in Validating" in msg for msg in r_exec_fail.result.missing_inputs_checklist))

    # ------------------------------------------------------------------
    # P2-R2-1: Gate 3 tight unit suffixes (us/B/ns/tok/s/unknown) & Unicode minus
    # ------------------------------------------------------------------
    def test_p2_r2_1_gate3_tight_unknown_suffixes_and_unicode_minus_blocked(self) -> None:
        reg = EvidenceRegistry()
        ev_tot = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        edge_texts = (
            ("tight_us", "Latency is 999999us total."),
            ("tight_B", "Traffic is 999999B total."),
            ("tight_ns", "Latency is 500ns."),
            ("tight_tok_s", "Throughput is 1234tok/s."),
            ("tight_unknown_suffix", "Latency is 999999foo."),
            ("unicode_minus_u2212", "Latency is \u2212284,160 cycles."),
            ("fullwidth_minus_uff0d", "Latency is \uff0d284,160 cycles."),
        )
        for name, text in edge_texts:
            payload = NarrativePayload(
                diagnosis_claims=(
                    DiagnosisClaim(claim_id=name, text=text, evidence_ids=(ev_tot.evidence_id,)),
                )
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertFalse(res.passed, f"P2-R2-1 edge case {name!r} ({text!r}) was NOT blocked by Gate 3!")

    # ------------------------------------------------------------------
    # External Review F1 (P1): Gate 3 physical dimension & metric binding
    # ------------------------------------------------------------------
    def test_ext_f1_gate3_cross_dimension_and_metric_binding(self) -> None:
        reg = EvidenceRegistry()
        ev_cyc = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bw = reg.register(
            namespace="op_q",
            metric_name="ddr_avg_bw",
            value=100.28,
            unit="B/cycle",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bytes = reg.register(
            namespace="op_q",
            metric_name="l1_peak_bytes",
            value=1048576.0,
            unit="B",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )

        # All 3 review counterexamples + additional cross-dimension/metric traps MUST be blocked
        negatives = (
            ("f1_bw_from_cycles", "DDR bandwidth is 284160 B/c.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_ms_from_cycles_unscaled", "Total latency is 284160 ms.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_us_from_cycles_unscaled", "Total latency is 284160us.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_bytes_from_cycles", "Memory footprint is 284160 B.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_pct_from_cycles", "MAC utilization is 284160%.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_bw_text_citing_cycles", "DDR bandwidth is 284,160 cycles.", ev_cyc.evidence_id, "diagnosis"),
            ("f1_category_mismatch", "DDR bandwidth is 284,160 cycles.", ev_cyc.evidence_id, "bandwidth"),
            ("f1_cycles_from_bw", "Total latency is 100.28 cycles.", ev_bw.evidence_id, "latency"),
        )
        for cid, text, eid, cat in negatives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,), category=cat),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
                clock_ghz=1.0,
            )
            self.assertFalse(res.passed, f"F1 negative sample {cid!r} ({text!r}) was NOT blocked by Gate 3!")

        # Physically consistent same-dimension & clock-converted positive claims MUST pass (0% FP)
        positives = (
            ("ok_cycles", "Total latency is 284,160 cycles.", ev_cyc.evidence_id, "latency"),
            ("ok_ms", "Total latency is 0.28416 ms.", ev_cyc.evidence_id, "latency"),
            ("ok_us", "Total latency is 284.16 us.", ev_cyc.evidence_id, "latency"),
            ("ok_ns", "Total latency is 284160 ns.", ev_cyc.evidence_id, "latency"),
            ("ok_bw_bc", "Average DDR bandwidth is 100.28 B/c.", ev_bw.evidence_id, "bandwidth"),
            ("ok_bw_gbs", "Average DDR bandwidth is 100.28 GB/s.", ev_bw.evidence_id, "bandwidth"),
            ("ok_mib", "Buffer footprint is 1.00 MiB.", ev_bytes.evidence_id, "memory"),
        )
        for cid, text, eid, cat in positives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,), category=cat),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
                clock_ghz=1.0,
            )
            self.assertTrue(res.passed, f"F1 positive sample {cid!r} falsely rejected: {res.violations}")

    # ------------------------------------------------------------------
    # External Review F2 (P1): W4A16_G128_SCALE auto-triggers TBD-W4A16-G128-BLOCK-QUANT
    # ------------------------------------------------------------------
    def test_ext_f2_w4a16_g128_scale_tbd_auto_trigger_and_modes(self) -> None:
        wl = make_q_gate_proj_workload(
            seq_len=128,
            k_dim=2048,
            n_dim=4096,
            quant_format=QuantFormat.W4A16_G128_SCALE,
        )
        m_bcast = MappingIR(
            mapping_id="m_w4a16_bcast",
            operator_mappings=(
                OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128, mdma_broadcast=True),
            ),
        )
        # 1) official mode -> PARTIAL with TBD-W4A16-G128-BLOCK-QUANT + conditional [broadcast, unicast] interval
        r_off = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_bcast, run_mode=RunMode.OFFICIAL)
        self.assertEqual(r_off.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertFalse(r_off.result.scenario_watermark)
        self.assertTrue(
            any(u.item_id == "TBD-W4A16-G128-BLOCK-QUANT" for u in r_off.result.unresolved_items)
        )
        self.assertIsNotNone(r_off.result.total_cycles_interval)
        assert r_off.result.total_cycles_interval is not None
        self.assertLess(r_off.result.total_cycles_interval.low, r_off.result.total_cycles_interval.high)

        # 2) scenario mode WITHOUT override -> MUST stay PARTIAL (never silent COMPLETE)
        r_scen_no_ov = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_bcast, run_mode=RunMode.SCENARIO)
        self.assertEqual(r_scen_no_ov.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertIsNotNone(r_scen_no_ov.result.total_cycles_interval)

        # 3) scenario mode with restriction=False -> COMPLETE + SCENARIO_ASSUMED
        r_scen_allow = run_perf_analysis(
            workload=wl,
            hw=self.hw,
            mapping=m_bcast,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": False},
        )
        self.assertEqual(r_scen_allow.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertTrue(r_scen_allow.result.scenario_watermark)
        self.assertIn("SCENARIO_ASSUMED", r_scen_allow.summary_md)
        self.assertIsNone(r_scen_allow.result.total_cycles_interval)

        # 4) scenario mode with restriction=True + mdma_broadcast=True -> Gate 4 INVALID
        r_scen_forbid = run_perf_analysis(
            workload=wl,
            hw=self.hw,
            mapping=m_bcast,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": True},
        )
        self.assertEqual(r_scen_forbid.result.result_verdict, ResultVerdict.INVALID)
        self.assertTrue(
            any(d.code == "BLOCK_QUANT_RESTRICTED_FEATURE" for d in r_scen_forbid.result.legality_diagnostics)
        )

        # 5) Unicast mapping (no contested broadcast/tiny/bwp features) -> official mode COMPLETE
        m_unicast = MappingIR(
            mapping_id="m_w4a16_unicast",
            operator_mappings=(
                OperatorMapping(
                    op_id="op_q_gate_proj",
                    l1_tile_n=1024,
                    l0_tile_n=128,
                    mdma_broadcast=False,
                    tiny_mode_enabled=False,
                    mdma_bwp_en=False,
                ),
            ),
        )
        r_off_unicast = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_unicast, run_mode=RunMode.OFFICIAL)
        self.assertEqual(r_off_unicast.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertIsNone(r_off_unicast.result.total_cycles_interval)

        # 6) scenario mode with restriction=True + unicast mapping -> COMPLETE + SCENARIO_ASSUMED
        r_scen_unicast = run_perf_analysis(
            workload=wl,
            hw=self.hw,
            mapping=m_unicast,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": True},
        )
        self.assertEqual(r_scen_unicast.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertTrue(r_scen_unicast.result.scenario_watermark)

    # ------------------------------------------------------------------
    # External Review F3 (P1): Auto-detected TBD engines keep [low, high] interval without redundant flags
    # ------------------------------------------------------------------
    def test_ext_f3_auto_detected_tbd_engines_preserve_interval_without_flags(self) -> None:
        base_wl = make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_RAW)
        engine_cases = (
            (EngineType.VAE, "silu", False, "TBD-VAE-SPEC", "vae_elem_per_cycle_per_slice", 64.0),
            (EngineType.TRANS, "transpose", False, "TBD-TRANS-BW", "trans_l1_bw_bytes", 64.0),
            (EngineType.RVV, "rvv_custom", False, "TBD-RVV-ABI", "rvv_fallback_cycles", 1024.0),
            (EngineType.DVE, "linear", True, "TBD-DVE-SPEC", "dve_peak_macs_per_cycle", 544.0),
        )
        for engine, op_type, is_mac, expected_tbd, ov_key, ov_val in engine_cases:
            op = OperatorNode(
                op_id=f"op_{engine.value.lower()}",
                op_type=op_type,
                engine_hint=engine,
                quant_format=QuantFormat.W4A16_RAW if is_mac else QuantFormat.W16A16,
                is_mac_op=is_mac,
                m_tokens=128,
                k_dim=512,
                n_dim=512,
                vector_elements=0 if is_mac else 128 * 512,
                act_bytes_per_elem=1.0 if engine == EngineType.VAE else 2.0,
                out_bytes_per_elem=1.0 if engine == EngineType.VAE else 2.0,
                param_count=(512 * 512) if is_mac else 0,
                # Deliberately clear redundant flags; rely purely on engine_hint auto-detection
                uses_tbd_engine=False,
                tbd_item_ids=(),
            )
            wl = replace(
                base_wl,
                workload_id=f"wl_auto_tbd_{engine.value.lower()}",
                config_hash=f"auto_tbd_{engine.value.lower()}",
                expected_total_params=op.effective_param_count,
                operators=(op,),
                edges=(),
            )
            mp = MappingIR(
                mapping_id=f"m_{engine.value.lower()}",
                operator_mappings=(
                    OperatorMapping(
                        op_id=op.op_id,
                        assigned_engine=engine,
                        l1_tile_n=512,
                        l0_tile_n=128,
                    ),
                ),
            )
            r_off = run_perf_analysis(workload=wl, hw=self.hw, mapping=mp, run_mode=RunMode.OFFICIAL)
            self.assertEqual(
                r_off.result.result_verdict,
                ResultVerdict.PARTIAL,
                f"Engine {engine.value} did not degrade to PARTIAL when uses_tbd_engine=False",
            )
            self.assertTrue(
                any(u.item_id == expected_tbd for u in r_off.result.unresolved_items),
                f"Engine {engine.value} missing {expected_tbd} in unresolved_items",
            )
            self.assertIsNotNone(
                r_off.result.total_cycles_interval,
                f"F3 regression: Engine {engine.value} returned PARTIAL with total_cycles_interval=None!",
            )
            assert r_off.result.total_cycles_interval is not None
            self.assertLess(
                r_off.result.total_cycles_interval.low,
                r_off.result.total_cycles_interval.high,
                f"Engine {engine.value} interval must be non-degenerate",
            )

            r_scen = run_perf_analysis(
                workload=wl,
                hw=self.hw,
                mapping=mp,
                run_mode=RunMode.SCENARIO,
                assumption_overrides={ov_key: ov_val},
            )
            self.assertEqual(r_scen.result.result_verdict, ResultVerdict.COMPLETE)
            self.assertTrue(r_scen.result.scenario_watermark)
            self.assertIsNone(r_scen.result.total_cycles_interval)

    # ------------------------------------------------------------------
    # External Review F4 (P2): Cache key & run_id capture effective hardware assumptions
    # ------------------------------------------------------------------
    def test_ext_f4_cache_key_and_run_id_reflect_effective_hw_assumptions(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_RAW)
        mp = MappingIR(
            mapping_id="m_f4",
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        hw_85 = self.hw
        hw_75 = replace(
            self.hw,
            tier_b_assumptions=replace(self.hw.tier_b_assumptions, eta_l1_default=0.75),
        )
        hw_85_other_path = replace(self.hw, hw_cfg_source_path="/nonexistent/different/local/path")

        with tempfile.TemporaryDirectory() as tmp:
            store = ContentAddressedStore(Path(tmp) / "store")
            k85 = store.compute_cache_key(
                workload=wl, hw=hw_85, mapping=mp, run_mode="official", assumption_overrides={}
            )
            k75 = store.compute_cache_key(
                workload=wl, hw=hw_75, mapping=mp, run_mode="official", assumption_overrides={}
            )
            k85_path = store.compute_cache_key(
                workload=wl, hw=hw_85_other_path, mapping=mp, run_mode="official", assumption_overrides={}
            )
            self.assertNotEqual(k85, k75, "Modifying eta_l1_default (0.85 -> 0.75) MUST change cache_key!")
            self.assertEqual(k85, k85_path, "Non-semantic local hw_cfg_source_path must NOT change cache_key!")

            r1 = run_perf_analysis(workload=wl, hw=hw_85, mapping=mp, store_root=Path(tmp) / "store")
            r2 = run_perf_analysis(workload=wl, hw=hw_75, mapping=mp, store_root=Path(tmp) / "store")
            r3 = run_perf_analysis(workload=wl, hw=hw_85_other_path, mapping=mp, store_root=Path(tmp) / "store")

            assert r1.bundle is not None and r2.bundle is not None and r3.bundle is not None
            self.assertNotEqual(r1.result.run_id, r2.result.run_id)
            self.assertNotEqual(r1.bundle.run_dir, r2.bundle.run_dir)
            self.assertFalse(r2.bundle.cache_hit)
            # Same effective hardware under different source path hits cache & matches run_id
            self.assertEqual(r1.result.run_id, r3.result.run_id)
            self.assertTrue(r3.bundle.cache_hit)

    # ------------------------------------------------------------------
    # External Review F5 (P2): Live hw_cfg discovery safely handles PermissionError
    # ------------------------------------------------------------------
    def test_ext_f5_discover_live_hw_cfg_handles_permission_error(self) -> None:
        if __package__:
            from . import test_e2e_cli_and_reproducibility as e2e_mod
            from . import test_hw_cfg_adapter as hw_mod
        else:
            import test_e2e_cli_and_reproducibility as e2e_mod
            import test_hw_cfg_adapter as hw_mod

        fake_parent = Path("/tmp/fake_unreadable_parent_f5")
        with mock.patch.dict("os.environ", {"PERF_AGENT_HW_CFG_DIR": ""}, clear=False):
            with mock.patch.object(Path, "is_dir", side_effect=PermissionError("Permission denied")):
                self.assertIsNone(hw_mod._discover_live_hw_cfg(search_parent=fake_parent))
                self.assertIsNone(e2e_mod._discover_live_hw_cfg(search_parent=fake_parent))

            with (
                mock.patch.object(Path, "is_dir", return_value=True),
                mock.patch.object(Path, "exists", return_value=False),
                mock.patch.object(Path, "iterdir", side_effect=PermissionError("Permission denied")),
            ):
                self.assertIsNone(hw_mod._discover_live_hw_cfg(search_parent=fake_parent))
                self.assertIsNone(e2e_mod._discover_live_hw_cfg(search_parent=fake_parent))

    # ------------------------------------------------------------------
    # Independent Re-Review P1-1: binary_scale (Ki/K/Mi/M) no unscaled bypass
    # ------------------------------------------------------------------
    def test_ext_rereview_p1_1_binary_scale_no_unscaled_bypass(self) -> None:
        reg = EvidenceRegistry()
        ev_cyc = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bytes = reg.register(
            namespace="op_q",
            metric_name="l1_peak_bytes",
            value=1048576.0,
            unit="B",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_count = reg.register(
            namespace="op_q",
            metric_name="elem_count",
            value=1048576.0,
            unit="",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_ki = reg.register(
            namespace="op_q",
            metric_name="scaled_cycles",
            value=277.5,
            unit="Ki",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )

        # Unscaled 1024x / 1048576x bypasses MUST be blocked
        negatives = (
            ("p1_1_cyc_ki", "Total latency is 284160 Ki.", ev_cyc.evidence_id),
            ("p1_1_cyc_m", "Total latency is 284160 M.", ev_cyc.evidence_id),
            ("p1_1_bytes_ki", "Buffer footprint is 1048576 Ki.", ev_bytes.evidence_id),
            ("p1_1_ki_wrong_scale", "Scaled count is 284160 Ki.", ev_ki.evidence_id),
        )
        for cid, text, eid in negatives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertFalse(res.passed, f"P1-1 negative {cid!r} ({text!r}) was NOT blocked!")

        # Legitimate scaled claims MUST pass
        positives = (
            ("ok_kib_vs_b", "Buffer footprint is 1024 KiB.", ev_bytes.evidence_id),
            ("ok_mi_vs_unitless", "Element count is 1 Mi.", ev_count.evidence_id),
            ("ok_ki_vs_cyc", "Total cycles is 277.50 Ki.", ev_cyc.evidence_id),
            ("ok_ki_vs_ki", "Scaled total is 277.50 Ki.", ev_ki.evidence_id),
            ("ok_mi_vs_ki", "Scaled total is 0.271 Mi.", ev_ki.evidence_id),
        )
        for cid, text, eid in positives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertTrue(res.passed, f"P1-1 positive {cid!r} falsely rejected: {res.violations}")

    # ------------------------------------------------------------------
    # Independent Re-Review P1-2: _QUANT_NUM_RE <-> _UNIT_DIMENSION parity & bytes/bytes-per-cycle blocking
    # ------------------------------------------------------------------
    def test_ext_rereview_p1_2_quant_regex_unit_dimension_parity_and_bytes_block(self) -> None:
        # Automatic parity check: EVERY registered non-empty unit in _UNIT_DIMENSION MUST be extracted cleanly
        for unit in _UNIT_DIMENSION:
            if not unit:
                continue
            for sample in (f"Value is 42 {unit}.", f"Value is 42{unit}."):
                toks = extract_numeric_claims(sample)
                self.assertEqual(len(toks), 1, f"Expected 1 token for {sample!r}, got {toks}")
                self.assertAlmostEqual(toks[0].value, 42.0)
                self.assertEqual(
                    toks[0].unit.lower(),
                    unit,
                    f"Extractor unit drift for {sample!r}: expected {unit!r}, got {toks[0].unit!r}",
                )

        reg = EvidenceRegistry()
        ev_cyc = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bw = reg.register(
            namespace="op_q",
            metric_name="ddr_avg_bw",
            value=100.28,
            unit="B/cycle",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bytes = reg.register(
            namespace="op_q",
            metric_name="l1_peak_bytes",
            value=1048576.0,
            unit="B",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )

        negatives = (
            ("p1_2_bytes_vs_cyc", "Memory traffic is 284160 bytes.", ev_cyc.evidence_id),
            ("p1_2_bytes_per_cyc_vs_cyc", "Value is 284160 bytes/cycle.", ev_cyc.evidence_id),
            ("p1_2_bytes_vs_bw", "Traffic is 100.28 bytes.", ev_bw.evidence_id),
            ("p1_2_byte_vs_cyc", "Traffic is 284160 byte.", ev_cyc.evidence_id),
            ("p1_2_byte_per_cyc_vs_cyc", "Value is 284160 byte/cycle.", ev_cyc.evidence_id),
        )
        for cid, text, eid in negatives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertFalse(res.passed, f"P1-2 negative {cid!r} ({text!r}) was NOT blocked!")

        positives = (
            ("ok_bytes", "Buffer size is 1048576 bytes.", ev_bytes.evidence_id),
            ("ok_bytes_per_cycle", "Average DDR bandwidth is 100.28 bytes/cycle.", ev_bw.evidence_id),
        )
        for cid, text, eid in positives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertTrue(res.passed, f"P1-2 positive {cid!r} falsely rejected: {res.violations}")

    # ------------------------------------------------------------------
    # Independent Re-Review P2-1: Unitless diagnosis claims bind metric keywords to evidence dims
    # ------------------------------------------------------------------
    def test_ext_rereview_p2_1_unitless_diagnosis_metric_keyword_binding(self) -> None:
        reg = EvidenceRegistry()
        ev_cyc = reg.register(
            namespace="op_q",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bw = reg.register(
            namespace="op_q",
            metric_name="ddr_avg_bw",
            value=100.28,
            unit="B/cycle",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )
        ev_bytes = reg.register(
            namespace="op_q",
            metric_name="l1_peak_bytes",
            value=1048576.0,
            unit="B",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline",
        )

        negatives = (
            ("p2_1_latency_vs_bw", "Total latency is 100.28.", ev_bw.evidence_id),
            ("p2_1_mem_vs_cyc", "Memory footprint is 284,160.", ev_cyc.evidence_id),
            ("p2_1_util_vs_bw", "MAC utilization is 100.28.", ev_bw.evidence_id),
            ("p2_1_util_vs_cyc", "MAC utilization is 284,160.", ev_cyc.evidence_id),
            ("p2_1_bw_vs_cyc", "DDR bandwidth is 284,160.", ev_cyc.evidence_id),
        )
        for cid, text, eid in negatives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertFalse(res.passed, f"P2-1 negative {cid!r} ({text!r}) was NOT blocked!")

        positives = (
            ("ok_unitless_lat", "Total latency is 284,160.", ev_cyc.evidence_id),
            ("ok_unitless_mem", "Memory footprint is 1,048,576.", ev_bytes.evidence_id),
            ("ok_unitless_bw", "DDR bandwidth is 100.28.", ev_bw.evidence_id),
        )
        for cid, text, eid in positives:
            payload = NarrativePayload(
                diagnosis_claims=(DiagnosisClaim(claim_id=cid, text=text, evidence_ids=(eid,)),)
            )
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=reg.records,
                optimality_level=OptimalityLevel.SINGLE_POLICY,
                run_mode=RunMode.OFFICIAL,
                scenario_watermark=False,
                coverage_tag=CoverageTag.EXTRAPOLATED,
            )
            self.assertTrue(res.passed, f"P2-1 positive {cid!r} falsely rejected: {res.violations}")

    # ------------------------------------------------------------------
    # M1a Tech Stack Closure: Jinja2 primary renderer & stdlib fallback parity
    # ------------------------------------------------------------------
    def test_m1a_jinja2_and_stdlib_fallback_parity_xss_and_determinism(self) -> None:
        from perf_agent.reporting.renderer import (
            active_template_engine,
            is_jinja2_available,
            render_analysis_html,
            render_summary_markdown,
        )

        # Under blocked jinja2, engine cleanly degrades without raising
        with mock.patch.dict(sys.modules, {"jinja2": None}):
            self.assertFalse(is_jinja2_available())
            self.assertEqual(active_template_engine(), "stdlib_fallback")

        # When jinja2 is installed in the test environment, primary path MUST be active
        jinja_installed = is_jinja2_available()
        if jinja_installed:
            self.assertEqual(active_template_engine(), "jinja2")

        # Build 4 representative cases: COMPLETE, PARTIAL (TBD interval), SCENARIO+XSS, Tier-C PARTIAL
        wl_complete = make_q_gate_proj_workload(seq_len=64, quant_format=QuantFormat.W4A16_RAW)
        m_complete = MappingIR(
            mapping_id="m_j2_complete",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        r_complete = run_perf_analysis(workload=wl_complete, hw=self.hw, mapping=m_complete, run_mode=RunMode.OFFICIAL)

        wl_partial = make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_G128_SCALE)
        m_partial = MappingIR(
            mapping_id="m_j2_partial",
            operator_mappings=(
                OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128, mdma_broadcast=True),
            ),
        )
        r_partial = run_perf_analysis(workload=wl_partial, hw=self.hw, mapping=m_partial, run_mode=RunMode.OFFICIAL)

        xss_token = "</script><img src=x onerror=alert(1)>&\"'"
        wl_xss = replace(wl_complete, workload_id=f"wl_xss_{xss_token}")
        r_xss = run_perf_analysis(
            workload=wl_xss,
            hw=self.hw,
            mapping=m_complete,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": False},
        )

        r_tier_c = run_perf_analysis(workload=None, hw=self.hw, mapping=m_complete, run_mode=RunMode.OFFICIAL)

        for label, wl_case, out in (
            ("complete", wl_complete, r_complete),
            ("partial_tbd", wl_partial, r_partial),
            ("scenario_xss", wl_xss, r_xss),
            ("tier_c_partial", None, r_tier_c),
        ):
            # Primary engine render (twice for SHA-256 determinism)
            md_primary_1 = render_summary_markdown(result=out.result, hw=self.hw, workload=wl_case)
            md_primary_2 = render_summary_markdown(result=out.result, hw=self.hw, workload=wl_case)
            html_primary_1 = render_analysis_html(result=out.result, hw=self.hw, workload=wl_case)
            html_primary_2 = render_analysis_html(result=out.result, hw=self.hw, workload=wl_case)
            self.assertEqual(sha256_bytes(md_primary_1.encode("utf-8")), sha256_bytes(md_primary_2.encode("utf-8")))
            self.assertEqual(sha256_bytes(html_primary_1.encode("utf-8")), sha256_bytes(html_primary_2.encode("utf-8")))

            # Forced stdlib fallback render (twice for SHA-256 determinism)
            with mock.patch.dict(sys.modules, {"jinja2": None}):
                self.assertEqual(active_template_engine(), "stdlib_fallback")
                md_fb_1 = render_summary_markdown(result=out.result, hw=self.hw, workload=wl_case)
                md_fb_2 = render_summary_markdown(result=out.result, hw=self.hw, workload=wl_case)
                html_fb_1 = render_analysis_html(result=out.result, hw=self.hw, workload=wl_case)
                html_fb_2 = render_analysis_html(result=out.result, hw=self.hw, workload=wl_case)
                self.assertEqual(sha256_bytes(md_fb_1.encode("utf-8")), sha256_bytes(md_fb_2.encode("utf-8")))
                self.assertEqual(sha256_bytes(html_fb_1.encode("utf-8")), sha256_bytes(html_fb_2.encode("utf-8")))

            # Byte-exact parity across Jinja2 and stdlib fallback -> SHA-256 stable across environments
            self.assertEqual(md_primary_1, md_fb_1, f"Markdown mismatch between Jinja2 and fallback on {label}")
            self.assertEqual(html_primary_1, html_fb_1, f"HTML mismatch between Jinja2 and fallback on {label}")

            # Validate embedded JSON, offline self-containment, and XSS escaping in both outputs
            for mode_name, html_doc in (("primary", html_primary_1), ("fallback", html_fb_1)):
                self.assertNotIn("http://", html_doc, f"External HTTP link in {label}/{mode_name}")
                self.assertNotIn("https://", html_doc, f"External HTTPS link in {label}/{mode_name}")
                m = re.search(
                    r'<script id="irData" type="application/json">(.*?)</script>',
                    html_doc,
                    re.DOTALL,
                )
                self.assertIsNotNone(m, f"Missing irData script in {label}/{mode_name}")
                raw_json = m.group(1)  # type: ignore[union-attr]
                self.assertNotIn("</script>", raw_json)
                parsed = json.loads(raw_json)
                self.assertEqual(parsed["run_id"], out.result.run_id)
                self.assertEqual(parsed["result_verdict"], out.result.result_verdict.value)
                if label == "scenario_xss":
                    self.assertNotIn("<img src=x onerror=alert(1)>", html_doc)
                    self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html_doc)
                    self.assertIn("SCENARIO_ASSUMED", html_doc)


if __name__ == "__main__":
    unittest.main()
