import json
import unittest
from collections import Counter
from dataclasses import replace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import EngineType, EvidenceRegistry, QuantFormat, RunMode, canonical_json
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.schema_validator import load_ir_schema, validate_against_schema


class MiniCPM5GraphTests(unittest.TestCase):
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
