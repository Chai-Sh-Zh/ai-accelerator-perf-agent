"""M1b physical counterexamples: exercise the real tiled kernels and their bounds."""

import math
import unittest
from dataclasses import replace
from itertools import product

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping
from perf_agent.engine.moe_attention import decode_step, prefill_bound
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import EngineType, EvidenceRegistry, QuantFormat, ResidencyState, RunMode
from perf_agent.ir.mapping import MappingIR, OnlineFifoFusionConfig, OperatorMapping
from perf_agent.ir.workload import OperatorNode, make_q_gate_proj_workload, make_two_op_subgraph_workload
from perf_agent.orchestrator.runner import run_perf_analysis

OFF = (False,) * 7
ON = (True,) * 7
FROZEN = {
    "w4a16_g128_block_quant_restriction": False,
    "trans_l1_bw_bytes": 64,
    "rvv_fallback_cycles": "parametric_excluded",
}


class M1bPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()

    def graph_mapping(self, sequence, past, mask, batch=1):
        g = build_minicpm5_graph(self.hw, batch=batch, sequence=sequence, past=past, fusion_mask_7bit=mask)
        fifo = {e.src_op for e in g.edges if e.residency_state == ResidencyState.FUSED_ONLINE_FIFO}
        mapping = MappingIR(
            mapping_id="physics", enable_auto_retile=True, fusion_mask_7bit=mask,
            operator_mappings=tuple(OperatorMapping(
                op_id=o.op_id, assigned_engine=o.engine_hint,
                online_fifo_fusion=OnlineFifoFusionConfig(enabled=o.op_id in fifo),
            ) for o in g.operators),
        )
        mapping, _ = auto_retile_mapping(g, self.hw, mapping)
        return g, mapping

    def solve(self, graph, mapping, *, hw=None, mode=RunMode.SCENARIO, overrides=FROZEN):
        hw = hw or self.hw
        legal = LegalityChecker().check(graph, hw, mapping)
        self.assertTrue(legal.is_legal, legal.diagnostics)
        return solve_workload(workload=graph, hw=hw, mapping=mapping, run_mode=mode,
                              assumption_overrides=overrides, registry=EvidenceRegistry())

    def test_all_masks_have_the_same_two_resource_absolute_bound(self):
        prefill = prefill_bound(hw=self.hw)
        decode = decode_step(1, 4097, hw=self.hw)
        for sequence, past, oracle in ((4096, 0, prefill), (1, 4096, decode)):
            for mask in product((False, True), repeat=7):
                g, m = self.graph_mapping(sequence, past, mask)
                result = self.solve(g, m)
                lb = result.lower_bounds
                self.assertEqual(result.stage_t1_useful_compute, oracle["compute_lb_cycles"], (sequence, mask))
                self.assertEqual(lb.t_phys_abs_lb, oracle["physical_abs_lb_cycles"], (sequence, mask))
                self.assertEqual(lb.t_lb_pi, max(lb.t_work_lb, lb.t_span_lb))
                self.assertLessEqual(lb.t_phys_abs_lb, lb.t_lb_pi)
                self.assertLessEqual(lb.t_lb_pi, result.total_cycles)
                for op in result.operator_results:
                    self.assertEqual(op.t_overlap_lb, lb.per_window_overlap_lb[op.op_id], op.op_id)
                    self.assertLessEqual(op.t_overlap_lb, op.t_total, op.op_id)

    def test_attention_window_takes_max_instead_of_summing_engines(self):
        g, m = self.graph_mapping(4096, 0, OFF)
        result = self.solve(g, m)
        attn = next(r for r in result.operator_results if r.op_id == "layer_00.attention")
        self.assertEqual(attn.t_overlap_lb, attn.t_tae_executed)
        self.assertEqual(result.lower_bounds.per_window_overlap_lb[attn.op_id], attn.t_overlap_lb)

    def test_views_have_no_physical_work(self):
        g, m = self.graph_mapping(4096, 0, OFF)
        views = tuple(o for o in g.operators if o.op_type in {"split_view", "last_token_view"})
        isolated = replace(make_q_gate_proj_workload(seq_len=4096), operators=views, expected_total_params=0)
        result = self.solve(isolated, replace(m, operator_mappings=tuple(m.mapping_for(o.op_id) for o in views)))
        self.assertTrue(views)
        self.assertEqual(result.lower_bounds.t_phys_abs_lb, 0)
        self.assertEqual(result.lower_bounds.t_lb_pi, 0)

    def test_shared_and_routed_issue_hardware_aligned_rows(self):
        for batch in (1, 16):
            g, m = self.graph_mapping(1, 4096, OFF, batch)
            result = self.solve(g, m)
            ops = g.operator_map()
            alignment = self.hw.theoretical_peak.num_slices * self.hw.tae_efficiency.m_align_slice
            routed = sum(math.ceil(n / alignment) * alignment for n in g.moe_spec.expert_tokens_exec)
            shared = math.ceil(batch / alignment) * alignment
            checked = 0
            for r in result.operator_results:
                op = ops[r.op_id]
                if not op.op_id.endswith((".shared_gate", ".shared_up", ".shared_down",
                                          ".experts_gate_up", ".experts_down")):
                    continue
                checked += 1
                rows = routed if op.op_type == "grouped_linear" else shared
                macs = rows * op.k_dim * op.n_dim
                self.assertEqual(r.dual_mac_util.useful_macs, op.useful_macs)
                self.assertEqual(r.dual_mac_util.executed_padded_macs, macs, op.op_id)
                self.assertEqual(r.t_tae_executed, macs / self.hw.theoretical_peak.core_tae_peak_macs(op.quant_format))
            self.assertEqual(checked, 27 * 5)

    def test_fifo_drain_does_not_contend_for_the_l1_write_bus(self):
        # Expose the otherwise hidden L1 term by throttling effective L1 only.
        hw = replace(self.hw, measured_effective=replace(self.hw.measured_effective, eta_l1=1 / 64))
        g = make_two_op_subgraph_workload(seq_len=256, include_tbd_vae=True,
                                          residency_state=ResidencyState.FUSED_ONLINE_FIFO)
        op, consumer = g.operators
        om = OperatorMapping(op_id=op.op_id, online_fifo_fusion=OnlineFifoFusionConfig(enabled=True))
        m = MappingIR(mapping_id="fifo", operator_mappings=(
            om, OperatorMapping(op_id=consumer.op_id, assigned_engine=consumer.engine_hint)))
        producer, vae = self.solve(g, m, hw=hw).operator_results
        # Exclude prologue Wgt_0 (LDMA) and Wgt_0,0 (MDMA). All remaining
        # weight transfers are on L1, but every output subtile drains to FIFO.
        n = (op.n_dim - om.l1_tile_n) + (op.n_dim - om.l0_tile_n)
        steady_bytes = n * op.k_dim * op.quant_format.weight_bytes_per_param
        self.assertEqual(producer.t_steady, steady_bytes / (hw.active_eta_l1 * hw.configured_spec.l1_bw_bytes))
        self.assertEqual(producer.traffic_ledger.l3_phys_mem_wr_bytes["L1"]["Out"], 0)
        self.assertEqual(vae.traffic_ledger.l3_phys_mem_rd_bytes["L1"]["Act"], 0)
        for r in (producer, vae):
            self.assertEqual(r.traffic_ledger.l4_link_bytes["Online_FIFO"], g.edges[0].logical_bytes)

    def test_official_intervals_cover_real_endpoints_per_op_and_graph(self):
        for (sequence, past), mask in product(((4096, 0), (1, 4096)), (OFF, ON)):
            with self.subTest(sequence=sequence, mask=mask):
                g, m = self.graph_mapping(sequence, past, mask)
                official = self.solve(g, m, mode=RunMode.OFFICIAL, overrides={})
                ops = g.operator_map()
                unicast = replace(m, operator_mappings=tuple(
                    replace(om, mdma_broadcast=False, mdma_bwp_en=False, tiny_mode_enabled=False)
                    if ops[om.op_id].quant_format == QuantFormat.W4A16_G128_SCALE else om
                    for om in m.operator_mappings))
                # Compare the actual legal endpoint schedules, not just nominal vs high.
                for endpoint, mapping, vae, trans, rvv in (
                    ("high", unicast, 32, 32, 4096), ("low", m, 64, 128, 256),
                ):
                    actual = self.solve(g, mapping, overrides={
                        "w4a16_g128_block_quant_restriction": endpoint == "high",
                        "vae_elem_per_cycle_per_slice": vae, "trans_l1_bw_bytes": trans,
                        "rvv_fallback_cycles": rvv,
                    })
                    mismatches = []
                    for r, measured in zip(official.operator_results, actual.operator_results, strict=True):
                        self.assertEqual(r.op_id, measured.op_id)
                        expected = getattr(r.t_total_interval, endpoint) if r.t_total_interval else r.t_total
                        if measured.t_total != expected:
                            mismatches.append((r.op_id, measured.t_total, expected))
                    with self.subTest(endpoint=endpoint):
                        self.assertEqual((len(mismatches), getattr(official.total_cycles_interval, endpoint)),
                                         (0, actual.total_cycles), mismatches[:3])
                restricted = self.solve(g, unicast, mode=RunMode.OFFICIAL, overrides={})
                self.assertEqual(restricted.total_cycles, official.total_cycles_interval.high)

    def test_attention_unhidden_and_vector_time_exclude_matrix_work(self):
        for sequence, past in ((4096, 0), (1, 4096)):
            for mask in (OFF, ON):
                g, m = self.graph_mapping(sequence, past, mask)
                result = self.solve(g, m)
                pairs = past + 1 if past else sequence * (sequence + 1) // 2
                vector_ops = pairs * 32 * 4 + (sequence * 4096 * 5 if mask[3] else 0)
                vector_time = vector_ops / (32 * self.hw.theoretical_peak.num_slices)
                for r in result.operator_results:
                    self.assertAlmostEqual(r.t_tae_executed + r.t_unhidden, r.t_total, places=7, msg=r.op_id)
                    if r.op_id.endswith(".attention"):
                        self.assertEqual(r.dual_mac_util.vector_or_bw_util, vector_time / r.t_total)
                        self.assertEqual(r.dual_mac_util.useful_macs, 2 * 4096 * pairs)

    def test_decode_norm_and_kv_ddr_non_regression(self):
        expected = decode_step(1, 4097, hw=self.hw)
        for mask in (OFF, ON):
            g, m = self.graph_mapping(1, 4096, mask)
            results = self.solve(g, m).operator_results
            self.assertEqual(sum(r.ddr_read_bytes for r in results), expected["ddr_read_bytes"])
            self.assertEqual(sum(r.ddr_write_bytes for r in results), expected["ddr_write_bytes"])
            self.assertEqual(sum(r.ddr_write_bytes for r in results if r.op_type.endswith("kv_append")),
                             expected["kv_write_bytes"])
            self.assertEqual(sum(r.ddr_read_bytes for r in results if r.op_type.endswith("rmsnorm")),
                             57 * 2048 * 2)

    def test_legacy_rmsnorm_infers_one_weight_per_channel(self):
        norm = OperatorNode(op_id="norm", op_type="rmsnorm", engine_hint=EngineType.VAE,
                            quant_format=QuantFormat.W16A16, is_mac_op=False,
                            m_tokens=1, n_dim=2048, vector_elements=2048)
        g = replace(make_q_gate_proj_workload(seq_len=1), operators=(norm,), expected_total_params=0)
        m = MappingIR(mapping_id="legacy_norm")
        result = run_perf_analysis(workload=g, hw=self.hw, mapping=m, run_mode=RunMode.OFFICIAL).result
        self.assertEqual(result.result_verdict.value, "PARTIAL")
        self.assertTrue(result.gate_results and all(gate.passed for gate in result.gate_results))
        explicit = replace(g, operators=(replace(norm, param_count=norm.n_dim),), expected_total_params=norm.n_dim)
        reference = self.solve(explicit, m, mode=RunMode.OFFICIAL, overrides={})
        self.assertEqual(result.total_cycles, reference.total_cycles)
        self.assertEqual(result.operator_results[0].ddr_read_bytes, 2 * norm.n_dim * 2)
