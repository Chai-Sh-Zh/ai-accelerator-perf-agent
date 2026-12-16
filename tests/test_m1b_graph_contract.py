"""Adversarial M1b graph, mapping and post-execution contract checks."""

import unittest
from dataclasses import replace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import EngineType, EvidenceRegistry, ResidencyState, RunMode
from perf_agent.ir.mapping import MappingIR, OnlineFifoFusionConfig, OperatorMapping
from perf_agent.orchestrator.runner import run_perf_analysis

OVERRIDES = dict(vae_elem_per_cycle_per_slice=64, trans_l1_bw_bytes=64,
                 rvv_fallback_cycles=512, w4a16_g128_block_quant_restriction=False)


def map_graph(graph, hw, mask):
    mapping = MappingIR(
        mapping_id="graph_contract", fusion_mask_7bit=mask, enable_auto_retile=True,
        operator_mappings=tuple(OperatorMapping(
            op_id=op.op_id, assigned_engine=op.engine_hint,
            online_fifo_fusion=OnlineFifoFusionConfig(
                enabled=mask[5] and op.op_id.endswith(".experts_gate_up")),
        ) for op in graph.operators),
    )
    return auto_retile_mapping(graph, hw, mapping)[0]


def remap(mapping, oid, **changes):
    return replace(mapping, operator_mappings=tuple(
        replace(om, **changes) if om.op_id == oid else om for om in mapping.operator_mappings))


class GraphContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()
        cls.graph = build_minicpm5_graph(cls.hw, sequence=1, past=4096)
        cls.mapping = map_graph(cls.graph, cls.hw, (False,) * 7)
        cls.fused = build_minicpm5_graph(cls.hw, sequence=1, past=4096, fusion_mask_7bit=(True,) * 7)
        cls.fm = map_graph(cls.fused, cls.hw, (True,) * 7)
        cls.solved = solve_workload(workload=cls.fused, hw=cls.hw, mapping=cls.fm,
                                    run_mode=RunMode.SCENARIO, assumption_overrides=OVERRIDES,
                                    registry=EvidenceRegistry())

    def run_graph(self, graph, mapping):
        return run_perf_analysis(workload=graph, hw=self.hw, mapping=mapping,
                                 run_mode=RunMode.SCENARIO, assumption_overrides=OVERRIDES).result

    def assert_invalid(self, graph, mapping, code):
        result = self.run_graph(graph, mapping)
        self.assertEqual(result.result_verdict.value, "INVALID")
        self.assertIn(code, {d.code for d in result.legality_diagnostics if d.message})
        self.assertEqual(result.operator_results, ())

    def test_renamed_valid_graph_and_single_operator_scope(self):
        g = self.graph
        for graph, mapping in ((replace(g, workload_id="alias"), self.mapping), (self.fused, self.fm)):
            result = self.run_graph(graph, mapping)
            self.assertEqual(result.result_verdict.value, "COMPLETE", result.conservation_report)
            self.assertEqual([gate.passed for gate in result.gate_results], [True] * 4)
            detail = result.conservation_report.checks[1].detail
            self.assertIn("hw_padded=1024", detail)
            self.assertIn("shared_hw_padded=64", detail)
        op = g.operator_map()["layer_00.q_gate_proj"]
        single = replace(g, operators=(op,), edges=(), expected_total_params=op.effective_param_count)
        self.assertEqual(self.run_graph(single, MappingIR(mapping_id="single")).result_verdict.value,
                         "COMPLETE")

    def test_invalid_histograms_fail_before_grouped_solver(self):
        g = self.graph
        zeros = (0,) * 160
        for name, spec in {
            "missing": None,
            "zero_exec": replace(g.moe_spec, expert_tokens_exec=zeros),
            "zero_logical": replace(g.moe_spec, expert_tokens_logical=zeros),
            "repeated_expert": replace(g.moe_spec, expert_tokens_exec=(16,) + zeros[1:]),
            "fake_alignment": replace(g.moe_spec, m_align_slice=1),
        }.items():
            with self.subTest(name=name):
                self.assert_invalid(replace(g, moe_spec=spec), self.mapping, "MOE_CONTRACT")

    def test_graph_ports_shapes_and_scope_cannot_be_forged(self):
        g = self.graph
        for name, graph in {
            "empty": replace(g, edges=()),
            "renamed_empty": replace(g, workload_id="minicpm5_alias", edges=()),
            "no_kv": replace(g, edges=tuple(e for e in g.edges if not e.src_op.endswith(".kv_append"))),
            "no_q": replace(g, edges=tuple(e for e in g.edges if not e.src_op.endswith(".rope_q"))),
            "wrong_kv": replace(g, edges=tuple(
                replace(e, src_op="layer_00.kv_append", tensor_id="layer_00.kv_append")
                if e.src_op.endswith(".kv_append") else e for e in g.edges)),
            "biased_only": replace(g, edges=tuple(e for e in g.edges if not (
                e.src_op.endswith(".router_sigmoid") and e.dst_op.endswith(".router_gather")))),
            "wrong_width": replace(g, operators=tuple(
                replace(op, n_dim=1) if op.op_type == "split_kv_attention" else op for op in g.operators)),
            "forged_total": replace(g, expected_total_params=g.expected_total_params - 57 * 2048,
                                    operators=tuple(replace(op, param_count=0) if op.op_type == "rmsnorm"
                                                    else op for op in g.operators)),
            "wrong_hash": replace(g, config_hash="other"),
            "wrong_source": replace(g, source_id="other"),
        }.items():
            with self.subTest(name=name):
                self.assert_invalid(graph, self.mapping, "MINICPM5_GRAPH_CONTRACT")

    def test_fused_graph_requires_same_layer_tensor_identity_and_extent(self):
        g = self.fused
        for field in (dict(tensor_id="layer_00.kv_state_view"), dict(logical_bytes=1),
                      dict(src_op="layer_01.rope_q_view")):
            with self.subTest(field=field):
                graph = replace(g, edges=tuple(
                    replace(e, **field) if e.src_op == "layer_01.kv_state_view" else e for e in g.edges))
                self.assert_invalid(graph, self.fm, "MINICPM5_GRAPH_CONTRACT")

    def test_expert_splits_must_preserve_hardware_rows_before_execution(self):
        g = build_minicpm5_graph(self.hw)
        m = map_graph(g, self.hw, (False,) * 7)
        self.assertTrue(LegalityChecker().check(g, self.hw, m).is_legal)
        for oid in ("layer_01.experts_gate_up", "layer_01.shared_gate"):
            with self.subTest(oid=oid):
                bad = remap(m, oid, s_tile=100)
                diagnostics = LegalityChecker().check(g, self.hw, bad).diagnostics
                self.assertIn(("EXPERT_TILE_ALIGNMENT", oid), {(d.code, d.op_id) for d in diagnostics})

    def test_fifo_mapping_and_edge_must_agree(self):
        src, dst = "layer_01.experts_gate_up", "layer_01.experts_swiglu"
        g, m = self.fused, self.fm
        for name, graph, mapping in (
            ("disabled", g, remap(m, src, online_fifo_fusion=OnlineFifoFusionConfig())),
            ("wrong_producer", g, remap(m, src, assigned_engine=EngineType.DVE)),
            ("wrong_consumer", g, remap(m, dst, assigned_engine=EngineType.TAE)),
            ("missing_edge", replace(g, edges=tuple(
                replace(e, residency_state=ResidencyState.RESIDENT_L1) if e.src_op == src else e
                for e in g.edges)), m),
        ):
            with self.subTest(name=name):
                self.assert_invalid(graph, mapping, "ONLINE_FIFO_MAPPING")

    def validate(self, *, graph=None, results=None, bounds=None):
        out = self.solved
        return ConservationValidator().validate(
            workload=graph or self.fused, hw=self.hw, solver_mode=self.fm.solver_mode,
            operator_results=results or out.operator_results, aggregate_mac_util=out.aggregate_mac_util,
            lower_bounds=bounds or out.lower_bounds, total_cycles=out.total_cycles)

    def test_gate2_uses_bound_parameter_inventory_and_hardware_alignment(self):
        g = self.fused
        bad = replace(g, expected_total_params=g.expected_total_params - 2048, operators=tuple(
            replace(op, param_count=0) if op.op_id == "layer_00.input_norm" else op for op in g.operators))
        self.assertIn("GATE2_1_PARAM_CLOSURE", self.validate(graph=bad).blocking_failures)
        fake = replace(g, moe_spec=replace(g.moe_spec, m_align_slice=1))
        self.assertIn("GATE2_2_MOE_3STAGE", self.validate(graph=fake).blocking_failures)

    def test_gate2_reconciles_each_shared_and_routed_issue_count(self):
        for name in ("shared_gate", "shared_up", "shared_down", "experts_gate_up", "experts_down"):
            oid = "layer_01." + name
            with self.subTest(oid=oid):
                results = tuple(replace(r, dual_mac_util=replace(r.dual_mac_util, executed_padded_macs=1))
                                if r.op_id == oid else r for r in self.solved.operator_results)
                report = self.validate(results=results)
                self.assertIn("GATE2_2_MOE_3STAGE", report.blocking_failures)
                self.assertIn(oid, report.checks[1].detail)

    def test_gate2_checks_fifo_bytes_on_both_endpoints(self):
        for name in ("experts_gate_up", "experts_swiglu"):
            oid = "layer_01." + name
            with self.subTest(oid=oid):
                results = tuple(replace(r, traffic_ledger=replace(
                    r.traffic_ledger, l4_link_bytes={**r.traffic_ledger.l4_link_bytes, "Online_FIFO": 0}))
                    if r.op_id == oid else r for r in self.solved.operator_results)
                report = self.validate(results=results)
                self.assertIn("GATE2_3_CAPACITY_AND_TRAFFIC", report.blocking_failures)
                self.assertIn(oid, report.checks[2].detail)

    def test_gate2_checks_window_identity_and_cycle_partition(self):
        bounds = self.solved.lower_bounds
        oid = "layer_00.attention"
        windows = dict(bounds.per_window_overlap_lb)
        windows[oid] += 1
        report = self.validate(bounds=replace(bounds, per_window_overlap_lb=windows))
        self.assertIn("GATE2_5_GRAHAM_LOWER_BOUND", report.blocking_failures)
        self.assertIn(oid, report.checks[4].detail)
        results = tuple(replace(r, t_unhidden=r.t_total) if r.op_id == oid else r
                        for r in self.solved.operator_results)
        report = self.validate(results=results)
        self.assertIn("TAE", report.checks[4].detail)
        self.assertIn("GATE2_5_GRAHAM_LOWER_BOUND", report.blocking_failures)
