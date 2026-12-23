"""Section 8.1 M2 acceptance matrix, one terminal verdict per test (12/12)."""

import unittest
from unittest.mock import patch

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.legality import LegalityChecker
from perf_agent.ir.base import QuantFormat, ResultVerdict, RunMode, StateName
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.result_evidence import DiagnosisClaim, NarrativePayload
from perf_agent.ir.workload import make_q_gate_proj_workload, make_two_op_subgraph_workload
from perf_agent.orchestrator.runner import run_perf_analysis


class M2FaultMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()
        cls.workload = make_q_gate_proj_workload(seq_len=128)

    def run_case(self, verdict, revisions=0, *, waits=0, n1=1024, n0=128, fault=None, **args):
        args.setdefault('hw', self.hw)
        workload = args.setdefault('workload', self.workload)
        mapping = MappingIR(mapping_id='matrix', enable_auto_retile=True, operator_mappings=tuple(
            OperatorMapping(op_id=op.op_id, l1_tile_n=n1, l0_tile_n=n0)
            for op in (workload or self.workload).operators))
        if fault:
            check = LegalityChecker().check(workload, self.hw, mapping,
                                             run_mode=RunMode.OFFICIAL, assumption_overrides={})
            self.assertEqual([d.code for d in check.diagnostics], [fault])
        result = run_perf_analysis(mapping=mapping, **args).result
        trace = result.state_trace
        states = [step.to_state for step in trace]
        self.assertEqual(result.result_verdict, verdict, trace)
        self.assertEqual(states[-2:], [StateName.DELIVERING, StateName.TERMINATED])
        self.assertEqual(states.count(StateName.WAITING_FOR_INPUT), waits)
        self.assertEqual(states.count(StateName.REVISING), revisions)
        self.assertEqual(max(step.revision for step in trace), revisions)
        self.assertLessEqual(revisions, 2)
        if fault and verdict == ResultVerdict.INVALID:
            self.assertEqual([d.code for d in result.legality_diagnostics], [fault])
        return result

    def test_tier_c_skip_missing_profile(self):
        result = self.run_case(ResultVerdict.PARTIAL, hw=None, waits=1)
        self.assertTrue(result.missing_inputs_checklist)

    def test_tier_c_partial_hitl_response(self):
        result = self.run_case(ResultVerdict.PARTIAL, hw=None, workload=None, waits=2,
                               hitl_input_callback=lambda missing: (None, self.hw))
        self.assertEqual(len(result.missing_inputs_checklist), 1)
        self.assertIn('WorkloadIR', result.missing_inputs_checklist[0])

    def test_tier_c_hitl_resolves_workload(self):
        self.run_case(ResultVerdict.COMPLETE, workload=None, waits=1,
                      hitl_input_callback=lambda missing: (self.workload, self.hw))

    def test_retile_l1(self):
        self.run_case(ResultVerdict.COMPLETE, 1, n1=2048, fault='L1_CAPACITY_OVERFLOW')

    def test_retile_l0(self):
        self.run_case(ResultVerdict.COMPLETE, 1, n0=256, fault='L0_CAPACITY_OVERFLOW')

    def test_revision_limit_persistent_overflow(self):
        # Inject a stuck planner, leaving the real legality checker and FSM intact.
        with patch('perf_agent.orchestrator.runner.auto_retile_mapping',
                   side_effect=lambda workload, hw, mapping: (mapping, [])) as retile:
            self.run_case(ResultVerdict.INVALID, 2, n0=256, fault='L0_CAPACITY_OVERFLOW')
            self.assertEqual(retile.call_count, 2)

    def check_gate3(self, invalid_text, failures):
        attempts = []

        def provider(attempt, registry):
            attempts.append(attempt)
            total = next(ev for ev in registry.ordered_records() if ev.metric_name == 'total_cycles')
            text = invalid_text if attempt < failures else f'Latency is {total.value:,.0f} cycles.'
            return NarrativePayload(diagnosis_claims=(DiagnosisClaim('latency', text, (total.evidence_id,)),))

        expected = ResultVerdict.PARTIAL if failures > 2 else ResultVerdict.COMPLETE
        result = self.run_case(expected, min(failures, 2), narrative_provider=provider)
        self.assertEqual(attempts, list(range(min(failures, 2) + 1)))
        self.assertEqual([g.gate_id for g in result.gate_results if not g.passed],
                         ['Gate3_NarrativeAndOptimality'] if failures > 2 else [])

    def test_revision_limit_persistent_narrative(self):
        self.check_gate3('Globally optimal.', 3)

    def test_gate3_retry_numeric_mismatch(self):
        self.check_gate3('Latency is 999,999 cycles.', 1)

    def test_gate3_retry_unsupported_optimality(self):
        self.check_gate3('Globally optimal.', 2)

    def check_tbd(self, workload, item):
        result = self.run_case(ResultVerdict.PARTIAL, workload=workload, run_mode=RunMode.OFFICIAL)
        self.assertEqual([i.item_id for i in result.unresolved_items], [item])
        self.assertLess(result.total_cycles_interval.low, result.total_cycles_interval.high)
        self.assertEqual(result.state_trace[-2].from_state, StateName.VALIDATING)

    def test_official_tbd_vae(self):
        self.check_tbd(make_two_op_subgraph_workload(seq_len=128, include_tbd_vae=True,
                                                     quant_format=QuantFormat.W4A16_RAW), 'TBD-VAE-SPEC')

    def test_official_tbd_block_quantization(self):
        self.check_tbd(make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_G128_SCALE),
                       'TBD-W4A16-G128-BLOCK-QUANT')

    def test_physical_invalid_tile_order(self):
        result = self.run_case(ResultVerdict.INVALID, n1=128, n0=256, fault='N0_GT_N1')
        self.assertEqual(result.state_trace[-2].from_state, StateName.VALIDATING)
