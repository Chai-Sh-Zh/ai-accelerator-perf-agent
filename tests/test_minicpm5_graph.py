import json
import unittest
from collections import Counter
from dataclasses import replace
from itertools import product

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import EngineType, EvidenceRegistry, QuantFormat, RunMode, canonical_json
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.schema_validator import load_ir_schema, validate_against_schema


class MiniCPM5GraphTests(unittest.TestCase):
    def test_trans_materializations_have_capacity_checked_ldma_staging(self):
        from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping
        from perf_agent.ir.base import ResidencyState

        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw)
        trans_ids = {op.op_id for op in graph.operators if op.engine_hint == EngineType.TRANS}
        staged = [edge for edge in graph.edges
                  if edge.src_op in trans_ids or edge.dst_op in trans_ids]
        materialized = [edge for edge in staged
                        if edge.residency_state == ResidencyState.MATERIALIZED_DDR]
        self.assertTrue(materialized)
        self.assertTrue(all(edge.ldma_staging_tile_bytes > 0 for edge in materialized))
        mapping, _ = auto_retile_mapping(graph, hw, MappingIR(mapping_id='staging'))
        self.assertTrue(LegalityChecker().check(graph, hw, mapping).is_legal)
        broken = replace(graph, edges=tuple(replace(edge, ldma_staging_tile_bytes=0)
                                           for edge in graph.edges))
        diagnostics = LegalityChecker().check(broken, hw, mapping).diagnostics
        self.assertIn('DVE_TRANS_ILLEGAL_MEM_SPACE', {item.code for item in diagnostics})

    def test_combined_fusions_preserve_parameters_and_residual_branches(self):
        hw = load_hardware_performance_ir()
        for mask in product((False, True), repeat=7):
            graph = build_minicpm5_graph(hw, sequence=1, fusion_mask_7bit=mask)
            with self.subTest(mask=mask):
                self.assertEqual(graph.parsed_total_params(), 15002552320)
                if mask[0]:
                    edges = {(edge.src_op, edge.dst_op) for edge in graph.edges}
                    self.assertIn(('layer_00.attention_residual_skip',
                                   'layer_00.ffn_residual'), edges)
                    self.assertIn(('layer_00.attention_residual_normalized',
                                   'layer_00.dense_gate'), edges)
                    self.assertIn(('layer_27.ffn_residual_normalized', 'last_token'), edges)

    def test_qkv_fusion_conserves_parameters_and_dependencies(self):
        hw = load_hardware_performance_ir()
        for bit in range(7):
            mask = tuple(index == bit for index in range(7))
            graph = build_minicpm5_graph(hw, fusion_mask_7bit=mask)
            self.assertEqual(graph.parsed_total_params(), 15002552320)
            self.assertEqual(validate_against_schema(json.loads(canonical_json(graph)),
                                                    load_ir_schema('workload_ir')), [])
        graph = build_minicpm5_graph(hw, fusion_mask_7bit=(False, True, False, False, False, False, False))
        fused = [op for op in graph.operators if op.op_id.endswith('.qkv_gate_proj')]
        self.assertEqual(len(fused), 28)
        self.assertTrue(all(op.k_dim == 2048 and op.n_dim == 8704 for op in fused))
        self.assertFalse(any(op.op_id.endswith(('.k_proj', '.v_proj')) for op in graph.operators))
        for invalid in ((True,), (False,) * 6 + (1,), None):
            with self.assertRaises(ValueError):
                build_minicpm5_graph(hw, fusion_mask_7bit=invalid)

    def test_all_fusion_switches_change_graph_and_preserve_parameter_scope(self):
        hw = load_hardware_performance_ir()
        baseline = build_minicpm5_graph(hw)
        for bit in range(7):
            mask = tuple(index == bit for index in range(7))
            fused = build_minicpm5_graph(hw, fusion_mask_7bit=mask)
            with self.subTest(fusion_bit=bit):
                self.assertNotEqual(tuple(op.op_type for op in baseline.operators),
                                    tuple(op.op_type for op in fused.operators))
                self.assertEqual(fused.parsed_total_params(), baseline.parsed_total_params())
                self.assertEqual(validate_against_schema(json.loads(canonical_json(fused)),
                                                        load_ir_schema('workload_ir')), [])

    def test_embedding_fetches_selected_quantized_rows(self):
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw, batch=2, sequence=3)
        embedding = graph.operators[0]
        result = solve_workload(
            workload=replace(graph, operators=(embedding,), edges=()), hw=hw,
            mapping=MappingIR(mapping_id='embedding'), run_mode=RunMode.SCENARIO,
            assumption_overrides={}, registry=EvidenceRegistry(),
        ).operator_results[0]
        self.assertEqual(result.ddr_read_bytes, 6 * 2048 * 0.515625)
        self.assertIsNone(result.t_total_interval)
        self.assertEqual(result.t_total, result.ddr_total_bytes / hw.active_ddr_bw_eff)

    def test_views_preserve_source_residency_and_output_extent(self):
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw)
        edges = {edge.edge_id: edge for edge in graph.edges}
        source = edges['layer_00.q_gate_proj->layer_00.q_view']
        view = edges['layer_00.q_view->layer_00.rope_q']
        self.assertEqual(source.logical_bytes, 4096 * 8192 * 2)
        self.assertEqual(view.logical_bytes, 4096 * 4096 * 2)
        self.assertEqual(source.residency_state, view.residency_state)

    def test_grouped_linear_reads_each_nonempty_expert(self):
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw, sequence=1)
        grouped = next(op for op in graph.operators if op.op_type == 'grouped_linear')
        result = solve_workload(
            workload=replace(graph, operators=(grouped,), edges=()), hw=hw,
            mapping=MappingIR(mapping_id='grouped'), run_mode=RunMode.SCENARIO,
            assumption_overrides={'w4a16_g128_block_quant_restriction': False},
            registry=EvidenceRegistry(),
        ).operator_results[0]
        self.assertEqual(result.dual_mac_util.useful_macs, grouped.useful_macs)
        self.assertEqual(result.dual_mac_util.executed_padded_macs, 1024 * grouped.k_dim * grouped.n_dim)
        self.assertGreaterEqual(result.ddr_read_bytes,
                                16 * grouped.k_dim * grouped.n_dim * 0.515625)

    def test_views_do_not_execute_or_transfer(self):
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw)
        views = tuple(op for op in graph.operators if op.op_type in {'split_view', 'last_token_view'})
        result = solve_workload(
            workload=replace(graph, operators=views, edges=()), hw=hw,
            mapping=MappingIR(mapping_id='views'), run_mode=RunMode.SCENARIO,
            assumption_overrides={}, registry=EvidenceRegistry(),
        )
        self.assertEqual(result.total_cycles, 0)
        self.assertTrue(all(op.ddr_total_bytes == 0 for op in result.operator_results))

    def test_attention_matrix_work_and_historical_kv(self):
        hw = load_hardware_performance_ir()
        for sequence, past in ((4096, 0), (1, 4096)):
            graph = build_minicpm5_graph(hw, sequence=sequence, past=past)
            attention = next(op for op in graph.operators if op.op_id == 'layer_00.attention')
            graph = replace(graph, operators=(attention,), edges=())
            result = solve_workload(
                workload=graph, hw=hw, mapping=MappingIR(mapping_id='attention'),
                run_mode=RunMode.SCENARIO, assumption_overrides={}, registry=EvidenceRegistry(),
            )
            pairs = sequence * (sequence + 1) // 2 if not past else past + 1
            matrix_cycles = 2 * 4096 * pairs / hw.theoretical_peak.core_tae_peak_macs(QuantFormat.W16A16)
            self.assertEqual(result.operator_results[0].dual_mac_util.useful_macs, 2 * 4096 * pairs)
            self.assertEqual(result.operator_results[0].t_useful_compute, matrix_cycles)
            self.assertGreaterEqual(result.total_cycles, matrix_cycles)
            self.assertGreaterEqual(result.lower_bounds.t_phys_abs_lb, matrix_cycles)
            self.assertGreaterEqual(result.operator_results[0].ddr_read_bytes, past * 1024)
            self.assertGreaterEqual(result.operator_results[0].t_total_interval.low, matrix_cycles)

    def test_multi_input_traffic_is_independent_of_edge_order(self):
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw)
        op = next(op for op in graph.operators if op.op_id == 'layer_00.attention_residual')
        edges = tuple(edge for edge in graph.edges if edge.dst_op == op.op_id)
        workload = replace(graph, operators=(replace(op, engine_hint=EngineType.VAE),), edges=edges)
        results = []
        for ordered in (edges, tuple(reversed(edges))):
            result = solve_workload(
                workload=replace(workload, edges=ordered), hw=hw, mapping=MappingIR(mapping_id='edges'),
                run_mode=RunMode.SCENARIO, assumption_overrides={}, registry=EvidenceRegistry(),
            ).operator_results[0]
            results.append(result)
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0].traffic_ledger.l1_logical_bytes['Act'],
                         sum(edge.logical_bytes for edge in edges))

    def test_frozen_workloads(self):
        hw = load_hardware_performance_ir()
        for batch, sequence, past in ((1, 4096, 0), (16, 1, 4096)):
            with self.subTest(batch=batch):
                graph = build_minicpm5_graph(hw, batch=batch, sequence=sequence, past=past)
                payload = json.loads(canonical_json(graph))
                self.assertEqual(validate_against_schema(payload, load_ir_schema('workload_ir')), [])
                self.assertEqual(graph.parsed_total_params(), 15002552320)
                counts = Counter(op.op_type for op in graph.operators)
                self.assertEqual(counts['rmsnorm'], 57)
                self.assertEqual(counts['add'], 83)
                self.assertEqual(counts['grouped_linear'], 54)
                self.assertEqual(counts['split_kv_attention' if past else 'causal_flash_attention'], 28)
                order = {op.op_id: index for index, op in enumerate(graph.operators)}
                self.assertEqual(len(order), len(graph.operators))
                reached = {'lm_head'}
                for edge in reversed(graph.edges):
                    self.assertLess(order[edge.src_op], order[edge.dst_op])
                    if edge.dst_op in reached:
                        reached.add(edge.src_op)
                self.assertEqual(reached, set(order))
                self.assertEqual(sum(graph.moe_spec.expert_tokens_exec), 16 * batch * sequence)

    def test_broken_full_graphs_are_invalid_at_the_normal_entry_point(self):
        from perf_agent.engine.legality import auto_retile_mapping
        from perf_agent.orchestrator.runner import run_perf_analysis

        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw, sequence=1, past=4096)
        histogram = (16,) + (0,) * 159
        broken = (
            replace(graph, edges=()),
            replace(graph, edges=tuple(edge for edge in graph.edges
                                      if not (edge.dst_op.endswith('.attention')
                                              and edge.src_op.endswith('.kv_append')))),
            replace(graph, moe_spec=replace(graph.moe_spec,
                                            expert_tokens_logical=histogram,
                                            expert_tokens_exec=histogram)),
        )
        for workload in broken:
            mapping, _ = auto_retile_mapping(workload, hw, MappingIR(mapping_id='bad_graph'))
            output = run_perf_analysis(
                workload=workload, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
                assumption_overrides={'w4a16_g128_block_quant_restriction': False,
                                      'trans_l1_bw_bytes': 64,
                                      'rvv_fallback_cycles': 'parametric_excluded'},
            )
            self.assertEqual(output.result.result_verdict.value, 'INVALID')
