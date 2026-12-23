"""Frozen M2 grid and deterministic output contract."""
import json
import math
import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.sensitivity import (
    CHUNK_SIZES,
    PREFILL_SEQUENCES,
    _active_experts_for_task,
    _grouped_duration,
    scan_grid,
)
from perf_agent.ir.workload import MoESpec


class SensitivityScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()
        cls.rows = scan_grid(cls.hw)

    def test_fixed_56_shape_and_serializable(self):
        first = self.rows
        second = scan_grid(self.hw)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 56)
        self.assertEqual(json.dumps(first, allow_nan=False), json.dumps(second, allow_nan=False))
        self.assertEqual(Counter(row['phase'] for row in first), {'prefill': 16, 'decode': 40})
        self.assertEqual(Counter(row['output_tokens'] for row in first), {0: 16, 1: 35, 128: 5})
        self.assertEqual([row['sequence'] for row in first[:16]],
                         [sequence for sequence in PREFILL_SEQUENCES for _ in CHUNK_SIZES])
        # Only historical KV reads grow when changing L at the same B. The
        # per-layer 2 x KV heads x head dim x BF16 bytes sum over 28 layers.
        for a, b in zip(first[16:50], first[17:51], strict=True):
            if a['batch'] == b['batch'] and b['verdict'] == 'COMPLETE':
                expected = 28 * 1024 * b['batch'] * (b['context'] - a['context'])
                self.assertEqual(b['ddr_read_bytes'] - a['ddr_read_bytes'], expected)
                self.assertEqual(a['ddr_write_bytes'], b['ddr_write_bytes'])
        for row in first:
            self.assertEqual(set(row), {'phase', 'batch', 'sequence', 'chunk_size', 'effective_chunk_size',
                                        'context', 'output_tokens', 'verdict', 'coverage_tag',
                                        'prediction_cycles', 'bound_cycles', 'bottleneck', 'diagnostics',
                                        'timeline', 'system_timeline', 'step_cycles', 'ddr_read_bytes', 'ddr_write_bytes',
                                        'l1_bytes', 'useful_cycles', 'executed_cycles',
                                        'recommended_profiling_counters', 'best_chunk'})
            self.assertEqual(row['coverage_tag'], 'extrapolated')
            if row['verdict'] == 'COMPLETE':
                self.assertGreaterEqual(row['prediction_cycles'], row['bound_cycles'])
                self.assertGreater(row['executed_cycles'], 0)
                self.assertTrue(row['timeline'])
                expected_segments = (len(row['step_cycles']) if row['phase'] == 'decode' else
                                     row['sequence'] // row['effective_chunk_size'])
                self.assertEqual(len(row['system_timeline']['segments']), expected_segments)
                self.assertEqual(row['system_timeline']['segments'][-1]['end'], row['prediction_cycles'])
                self.assertTrue(all(item['start'] <= item['end'] for item in row['timeline']))
            else:
                self.assertIsNone(row['prediction_cycles'])
                self.assertFalse(row['timeline'])
                self.assertFalse(row['system_timeline'])

    def test_full_system_timeline_covers_every_segment_and_layer(self):
        for row in self.rows:
            if row['verdict'] != 'COMPLETE':
                continue
            timeline = row['system_timeline']
            segments = timeline['segments']
            self.assertEqual(segments[0]['start'], 0)
            self.assertEqual(segments[-1]['end'], row['prediction_cycles'])
            for previous, current in zip(segments, segments[1:], strict=False):
                self.assertEqual(previous['end'], current['start'])
            for i, segment in enumerate(segments):
                groups = segment['groups']
                self.assertEqual(groups[0]['start'], segment['start'])
                self.assertEqual(groups[-1]['end'], segment['end'])
                self.assertEqual([g['copies'] for g in groups if g['name'] == 'moe'], [27])
                self.assertEqual([g['copies'] for g in groups if g['name'] == 'dense'], [1])
                head = row['phase'] == 'decode' or i + 1 == len(segments)
                self.assertEqual(groups[-1]['name'] == 'head', head)
                first_past = 0 if row['phase'] == 'prefill' else row['context'] - (row['output_tokens'] == 1)
                self.assertEqual(segment['past_tokens'], first_past + i * segment['query_tokens'])
                for left, right in zip(groups, groups[1:], strict=False):
                    self.assertEqual(left['end'], right['start'])
                for group in groups:
                    metadata = timeline['templates'][group['template']]
                    times = group['times']
                    duration = group['layer_cycles']
                    self.assertEqual(len(metadata), len(times))
                    self.assertEqual(min(start for start, _ in times), 0)
                    self.assertEqual(max(end for _, end in times), duration)
                    self.assertTrue(math.isclose(group['end'] - group['start'], duration * group['copies']))
                    critical = [time for event, time in zip(metadata, times, strict=True) if event['critical']]
                    self.assertEqual(critical[0][0], 0)
                    self.assertEqual(critical[-1][1], duration)
                    for left, right in zip(critical, critical[1:], strict=False):
                        self.assertEqual(left[1], right[0])
            # Recomputed attention must retain later segments' own durations.
            if len(segments) > 1:
                a, b = (next(g for g in s['groups'] if g['name'] == 'moe') for s in (segments[0], segments[-1]))
                self.assertNotEqual(a['times'], b['times'])

    def test_invalid_capacity_context_cells_preserve_grid(self):
        rows = self.rows
        invalid = [r for r in rows if r['verdict'] == 'INVALID']
        self.assertEqual(len(invalid), 10)
        self.assertEqual(Counter(r['diagnostics'][0] for r in invalid),
                         {'DDR_CAPACITY_OOM': 9, 'CONTEXT_WINDOW_EXCEEDED': 1})

    def test_fusion_and_tier_b_determinism(self):
        off = scan_grid(self.hw, fusion_mask='0000000')
        on = scan_grid(self.hw, fusion_mask='1111111')
        self.assertLess(on[16]['prediction_cycles'], off[16]['prediction_cycles'])
        low = replace(self.hw, tier_b_assumptions=replace(self.hw.tier_b_assumptions,
                                                           eta_l1_default=0.75,
                                                           ddr_n_outstanding_default=8))
        high = replace(self.hw, tier_b_assumptions=replace(self.hw.tier_b_assumptions,
                                                            eta_l1_default=0.95,
                                                            ddr_n_outstanding_default=32))
        low_rows = scan_grid(low)
        high_rows = scan_grid(high)
        self.assertNotEqual(low_rows[16]['prediction_cycles'], high_rows[16]['prediction_cycles'])
        self.assertEqual(low_rows, scan_grid(low))
        self.assertEqual(high_rows, scan_grid(high))

    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            scan_grid(self.hw, alpha=0.9)
        with self.assertRaises(ValueError):
            scan_grid(self.hw, alpha=11)
        with self.assertRaises(ValueError):
            scan_grid(self.hw, fusion_mask='111111')
        with self.assertRaises(ValueError):
            scan_grid(self.hw, fusion_mask='abcdefg')

    def test_grouped_recurrence_uses_measured_tae_startup(self):
        result = SimpleNamespace(t_prologue=2000.0, t_epilogue=256.0, t_steady=100.0)
        nominal = _grouped_duration(result, 4, self.hw)
        calibrated_hw = replace(self.hw, measured_effective=replace(
            self.hw.measured_effective, tae_startup_cycles=400.0))
        calibrated = _grouped_duration(result, 4, calibrated_hw)
        self.assertEqual(self.hw.active_tae_startup_cycles, 64.0)
        self.assertEqual(calibrated_hw.active_tae_startup_cycles, 400.0)
        self.assertNotEqual(nominal, calibrated)

    def test_captured_layers_select_distinct_active_expert_counts(self):
        first = (2, 2, 0, 0)
        second = (1, 1, 1, 1)
        representative = (4, 0, 0, 0)
        spec = MoESpec(num_experts=4, expert_tokens_exec=representative,
                       layer_histograms=(first, second))
        graph = SimpleNamespace(moe_spec=spec)
        self.assertEqual(spec.execution_histogram('layer_01.experts_gate_up'), first)
        self.assertEqual(spec.execution_histogram('layer_02.experts_down'), second)
        self.assertEqual(_active_experts_for_task('layer_01.experts_gate_up', graph), 2)
        self.assertEqual(_active_experts_for_task('layer_02.experts_down', graph), 4)
        for task_id in ('layer_00.dense_gate_up', 'layer_03.experts_down',
                        'layer_invalid.experts_down', 'embedding'):
            with self.subTest(task_id=task_id):
                self.assertEqual(spec.execution_histogram(task_id), representative)
                self.assertEqual(_active_experts_for_task(task_id, graph), 1)
        theoretical = SimpleNamespace(moe_spec=replace(spec, layer_histograms=()))
        self.assertEqual(_active_experts_for_task('layer_02.experts_down', theoretical), 1)
        self.assertEqual(_active_experts_for_task('layer_01.experts_down',
                                                SimpleNamespace(moe_spec=None)), 0)
