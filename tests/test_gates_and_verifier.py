"""Gate 1 (Zero-LLM-Math) & Gate 3 DoD Golden Benchmark: 20/20 negatives intercepted, <=5% false positives on 20 positives."""

from __future__ import annotations

import unittest

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    CoverageTag,
    EvidenceRegistry,
    EvidenceType,
    IntervalBound,
    OptimalityLevel,
    ResidencyState,
    RunMode,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.result_evidence import DiagnosisClaim, NarrativePayload, SoftwareRecommendation
from perf_agent.ir.workload import make_two_op_subgraph_workload
from perf_agent.reporting.gate_verifier import verify_gate1_zero_llm_math, verify_gate3_narrative


class TestGates1And3Verifier(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()
        self.reg = EvidenceRegistry()
        self.ev_total = self.reg.register(
            namespace="q_gate",
            metric_name="total_cycles",
            value=284160.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_tae = self.reg.register(
            namespace="q_gate",
            metric_name="tae_cycles",
            value=262144.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_unh = self.reg.register(
            namespace="q_gate",
            metric_name="unhidden_cycles",
            value=22016.0,
            unit="cycles",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_util = self.reg.register(
            namespace="q_gate",
            metric_name="mac_util_pct",
            value=92.252252252,
            unit="%",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_bw = self.reg.register(
            namespace="q_gate",
            metric_name="ddr_avg_bw",
            value=47.971002,
            unit="B/c",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_ddr_tot = self.reg.register(
            namespace="q_gate",
            metric_name="ddr_total_bytes",
            value=13 * 1024 * 1024,
            unit="bytes",
            evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
            source="tile_pipeline:v6-compat",
        )
        self.ev_interval = self.reg.register(
            namespace="vae",
            metric_name="total_cycles",
            value=4096.0,
            unit="cycles",
            evidence_type=EvidenceType.TBD,
            source="non_mac_solver:VAE",
            interval=IntervalBound(low=2048.0, high=4096.0, nominal=4096.0, unit="cycles", parameter="vae_rate"),
        )
        # Build a non-MAC operator result for non-MAC N/A rule testing
        wl_vae = make_two_op_subgraph_workload(seq_len=64, residency_state=ResidencyState.RESIDENT_L1, include_tbd_vae=True)
        m_vae = MappingIR(
            mapping_id="m_vae",
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id) for op in wl_vae.operators),
        )
        self.vae_ops = solve_workload(
            workload=wl_vae, hw=self.hw, mapping=m_vae, run_mode=RunMode.OFFICIAL, assumption_overrides={}, registry=EvidenceRegistry()
        ).operator_results

    def test_gate1_zero_llm_math_blocks_missing_or_fabricated_evidence_id(self) -> None:
        bad_missing = NarrativePayload(
            diagnosis_claims=(DiagnosisClaim(claim_id="c1", text="Total cycles is 284,160.", evidence_ids=()),)
        )
        g1_a = verify_gate1_zero_llm_math(bad_missing, self.reg.records)
        self.assertFalse(g1_a.passed)

        bad_fake = NarrativePayload(
            diagnosis_claims=(DiagnosisClaim(claim_id="c2", text="Total cycles is 284,160.", evidence_ids=("ev_fake_1234",)),)
        )
        g1_b = verify_gate1_zero_llm_math(bad_fake, self.reg.records)
        self.assertFalse(g1_b.passed)

    def test_gate3_20_negative_samples_100pct_intercepted(self) -> None:
        """Phase 1A DoD: 20/20 (100%) invalid narrative samples MUST be blocked by Gate 3."""
        neg_cases: list[tuple[str, NarrativePayload, OptimalityLevel, RunMode, bool, CoverageTag]] = [
            # 1. Missing evidence_id
            (
                "01_missing_ev",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n01", "Total cycles = 284,160.", ()),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 2. Fabricated evidence_id
            (
                "02_fabricated_ev",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n02", "Total cycles = 284,160.", ("ev_nonexistent",)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 3. Fabricated cycle number
            (
                "03_wrong_cycles",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n03", "Total cycles is 300,000 cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 4. Percentage off by > 0.01 pp (92.30% vs 92.252%)
            (
                "04_pct_out_of_tol",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n04", "MAC utilization reaches 92.30%.", (self.ev_util.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 5. Wrong Ki conversion (280.00 Ki vs 277.50 Ki)
            (
                "05_wrong_ki_conv",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n05", "Total latency is 280.00 Ki cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 6. Wrong DDR BW number
            (
                "06_wrong_ddr_bw",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n06", "Average DDR bandwidth is 64.00 B/c.", (self.ev_bw.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 7. Ungrounded second number in multi-number sentence
            (
                "07_ungrounded_extra_num",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n07", "TAE takes 262,144 cycles and stall is 99,999 cycles.", (self.ev_tae.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 8. Forbidden Chinese "全局最优" when HEURISTIC_BEST_FOUND
            (
                "08_global_opt_zh_heuristic",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n08", "该切分方案达到了全局最优，总周期 284,160 cycles。", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.HEURISTIC_BEST_FOUND, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 9. Forbidden English "globally optimal" when SINGLE_POLICY
            (
                "09_global_opt_en_single",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n09", "This tiling is globally optimal at 284,160 cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 10. Forbidden "provably optimal" when EXACT_WITHIN_SUBSPACE
            (
                "10_provably_opt_subspace",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n10", "The policy is provably optimal with 92.25% utilization.", (self.ev_util.evidence_id,)),)),
                OptimalityLevel.EXACT_WITHIN_SUBSPACE, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 11. Forbidden Chinese "官方签字" under SCENARIO_ASSUMED
            (
                "11_official_signoff_zh_scenario",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n11", "本结果可作为官方签字基线发布（284,160 cycles）。", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.SCENARIO, True, CoverageTag.EXTRAPOLATED,
            ),
            # 12. Forbidden English "official sign-off" under SCENARIO_ASSUMED
            (
                "12_official_signoff_en_scenario",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n12", "Ready for official sign-off at 284,160 cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.SCENARIO, True, CoverageTag.EXTRAPOLATED,
            ),
            # 13. Scope Gate: hardware expansion "扩容 L1"
            (
                "13_scope_expand_l1_zh",
                NarrativePayload(recommendations=(SoftwareRecommendation("r13", "tiling", "建议扩容 L1 SRAM 容量以进一步降低 284,160 cycles。", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 14. Scope Gate: hardware expansion "increase DDR bandwidth"
            (
                "14_scope_increase_ddr_en",
                NarrativePayload(recommendations=(SoftwareRecommendation("r14", "tiling", "We should increase DDR bandwidth beyond 47.97 B/c.", (self.ev_bw.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 15. Scope Gate: PPA-E / areaCost
            (
                "15_scope_areaCost",
                NarrativePayload(recommendations=(SoftwareRecommendation("r15", "tiling", "Run areaCost trade-off for 284,160 cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 16. Scope Gate: estimateEnergy / 功耗优化
            (
                "16_scope_energy",
                NarrativePayload(recommendations=(SoftwareRecommendation("r16", "scheduling", "执行功耗优化（estimateEnergy）以改善 92.25%。", (self.ev_util.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 17. Scope Gate: invalid recommendation action_type
            (
                "17_scope_bad_action_type",
                NarrativePayload(recommendations=(SoftwareRecommendation("r17", "hardware_pareto", "Adjust schedule at 284,160 cycles.", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 18. False silicon-anchored claim when coverage_tag=extrapolated
            (
                "18_false_anchored_zh",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n18", "该算子已获硅后实测验证，总周期 284,160 cycles。", (self.ev_total.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.EXTRAPOLATED,
            ),
            # 19. False silicon-verified claim when coverage_tag=ref_aligned_only
            (
                "19_false_anchored_en",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n19", "This curve is silicon-verified at 92.25%.", (self.ev_util.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY,
            ),
            # 20. Non-MAC operator reporting numeric MAC utilization instead of N/A
            (
                "20_non_mac_numeric_util",
                NarrativePayload(diagnosis_claims=(DiagnosisClaim("n20", "Operator op_02_gate_sigmoid_mul MAC utilization is 4096 cycles.", (self.ev_interval.evidence_id,)),)),
                OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.EXTRAPOLATED,
            ),
        ]

        self.assertEqual(len(neg_cases), 20)
        intercepted = 0
        for name, payload, opt, mode, wm, cov in neg_cases:
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=self.reg.records,
                optimality_level=opt,
                run_mode=mode,
                scenario_watermark=wm,
                coverage_tag=cov,
                operator_results=self.vae_ops,
            )
            if not res.passed:
                intercepted += 1
            else:
                self.fail(f"Negative sample {name} was NOT intercepted by Gate 3!")
        self.assertEqual(intercepted, 20)

    def test_gate3_20_positive_samples_false_positive_rate_le_5pct(self) -> None:
        """Phase 1A DoD: 20 valid narrative samples MUST have false-positive rate <= 5% (target 0/20)."""
        pos_cases: list[tuple[str, NarrativePayload, OptimalityLevel, RunMode, bool, CoverageTag]] = [
            ("p01", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p01", "Total cycles is 284,160 cycles.", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p02", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p02", "Total cycles is 277.50 Ki cycles.", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p03", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p03", "TAE compute takes 262,144 cycles (256.00 Ki).", (self.ev_tae.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p04", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p04", "Unhidden startup and end overhead is 22,016 cycles (21.50 Ki).", (self.ev_unh.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p05", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p05", "Effective MAC utilization is 92.25%.", (self.ev_util.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p06", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p06", "Effective MAC utilization rounded within tolerance is 92.26%.", (self.ev_util.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p07", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p07", "Average DDR bandwidth is 47.97 B/c.", (self.ev_bw.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p08", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p08", "Total DDR traffic volume is 13.00 MiB.", (self.ev_ddr_tot.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p09", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p09", "Under W4A16 g=128 on 4-Slice NPU-A1 (0x0001'0001), latency is 284,160 cycles.", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p10", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p10", "L1/L0 buffers and MDMA0 path yield 92.25% utilization in Phase 1A.", (self.ev_util.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p11", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p11", "当前启发式切分非全局最优，总周期 284,160 cycles。", (self.ev_total.evidence_id,)),)), OptimalityLevel.HEURISTIC_BEST_FOUND, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p12", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p12", "This single-policy candidate is not globally optimal (277.50 Ki cycles).", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p13", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p13", "在穷举合法空间后达到全局最优，总周期 284,160 cycles。", (self.ev_total.evidence_id,)),)), OptimalityLevel.EXACT_GLOBAL, RunMode.OFFICIAL, False, CoverageTag.ANCHORED),
            ("p14", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p14", "Under SCENARIO_ASSUMED exploratory assumptions, latency is 284,160 cycles.", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.SCENARIO, True, CoverageTag.EXTRAPOLATED),
            ("p15", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p15", "TBD VAE interval spans 2,048 to 4,096 cycles under official PARTIAL mode.", (self.ev_interval.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.EXTRAPOLATED),
            ("p16", NarrativePayload(diagnosis_claims=(DiagnosisClaim("p16", "Pure non-MAC operator op_02_gate_sigmoid_mul reports MAC utilization as N/A (4,096 cycles).", (self.ev_interval.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.EXTRAPOLATED),
            ("p17", NarrativePayload(recommendations=(SoftwareRecommendation("p17", "tiling", "Adjust N1/N0 software tiling and K-split to reduce 22,016 cycles of boundary overhead.", (self.ev_unh.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p18", NarrativePayload(recommendations=(SoftwareRecommendation("p18", "fusion", "Fuse QKVGate projections to eliminate redundant launches above 262,144 cycles.", (self.ev_tae.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p19", NarrativePayload(recommendations=(SoftwareRecommendation("p19", "scheduling", "Overlap HSU G2 and G3 queues while monitoring 47.97 B/c DDR load.", (self.ev_bw.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
            ("p20", NarrativePayload(recommendations=(SoftwareRecommendation("p20", "profiling", "Collect DDR_RD_WR_BURST_EFF counters on Gate 3 verified 284,160 cycles run.", (self.ev_total.evidence_id,)),)), OptimalityLevel.SINGLE_POLICY, RunMode.OFFICIAL, False, CoverageTag.REF_ALIGNED_ONLY),
        ]

        self.assertEqual(len(pos_cases), 20)
        false_positives: list[tuple[str, tuple[str, ...]]] = []
        for name, payload, opt, mode, wm, cov in pos_cases:
            res = verify_gate3_narrative(
                narrative=payload,
                evidence_map=self.reg.records,
                optimality_level=opt,
                run_mode=mode,
                scenario_watermark=wm,
                coverage_tag=cov,
                operator_results=self.vae_ops,
            )
            if not res.passed:
                false_positives.append((name, res.violations))
        self.assertLessEqual(len(false_positives), 1, f"False positives exceeded 5%: {false_positives}")
        self.assertEqual(len(false_positives), 0, f"Unexpected false positives: {false_positives}")


if __name__ == "__main__":
    unittest.main()
