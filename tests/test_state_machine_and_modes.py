"""Tests for the strict 8-state bounded FSM (max_revisions=2), PARTIAL/INVALID pass-through, and official/scenario modes."""

from __future__ import annotations

import unittest

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.ir.base import (
    EngineType,
    EvidenceRegistry,
    QuantFormat,
    ResidencyState,
    ResultVerdict,
    RunMode,
    SolverMode,
    StateName,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.result_evidence import DiagnosisClaim, NarrativePayload
from perf_agent.ir.workload import (
    OperatorNode,
    WorkloadIR,
    make_q_gate_proj_workload,
    make_two_op_subgraph_workload,
)
from perf_agent.orchestrator.runner import run_perf_analysis
from perf_agent.orchestrator.state_machine import BoundedOrchestratorFSM, IllegalStateTransitionError


class TestStateMachineAndModes(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    def test_fsm_enforces_exact_8_states_and_max_revisions_2(self) -> None:
        self.assertEqual(len(StateName), 8)
        fsm = BoundedOrchestratorFSM(max_revisions=2)
        self.assertEqual(fsm.state, StateName.CREATED)

        # Illegal jump Created -> Executing blocked
        with self.assertRaises(IllegalStateTransitionError):
            fsm.transition(StateName.EXECUTING, "illegal skip")

        fsm.transition(StateName.PLANNING, "plan")
        fsm.transition(StateName.EXECUTING, "exec")
        fsm.transition(StateName.VALIDATING, "val")
        fsm.transition(StateName.REVISING, "rev1")
        self.assertEqual(fsm.revision, 1)
        fsm.transition(StateName.EXECUTING, "exec2")
        fsm.transition(StateName.VALIDATING, "val2")
        fsm.transition(StateName.REVISING, "rev2")
        self.assertEqual(fsm.revision, 2)
        self.assertFalse(fsm.can_revise)
        fsm.transition(StateName.VALIDATING, "val3")
        # 3rd revision MUST be blocked
        with self.assertRaises(IllegalStateTransitionError):
            fsm.transition(StateName.REVISING, "rev3 forbidden")
        fsm.transition(StateName.DELIVERING, "deliver")
        fsm.transition(StateName.TERMINATED, "done", verdict=ResultVerdict.PARTIAL)
        self.assertEqual(fsm.verdict, ResultVerdict.PARTIAL)

    def test_12_class_fault_injection_and_mode_governance(self) -> None:
        wl = make_q_gate_proj_workload(seq_len=256)
        m_ok = MappingIR(
            mapping_id="m_ok",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )

        # 1. Tier C missing profile -> WaitingForInput -> skip -> PARTIAL
        r1 = run_perf_analysis(workload=wl, hw=None, mapping=m_ok)
        self.assertEqual(r1.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertTrue(len(r1.result.missing_inputs_checklist) >= 1)
        self.assertIn(StateName.WAITING_FOR_INPUT, [t.to_state for t in r1.result.state_trace])

        # 2. Tier C missing workload -> WaitingForInput -> skip -> PARTIAL
        r2 = run_perf_analysis(workload=None, hw=self.hw, mapping=m_ok)
        self.assertEqual(r2.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertTrue(len(r2.result.missing_inputs_checklist) >= 1)

        # 3. Tier C resolved via HITL callback -> Planning -> Executing -> COMPLETE
        r3 = run_perf_analysis(
            workload=wl,
            hw=None,
            mapping=m_ok,
            hitl_input_callback=lambda _missing: (wl, self.hw),
        )
        self.assertEqual(r3.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertIn(StateName.WAITING_FOR_INPUT, [t.to_state for t in r3.result.state_trace])

        # 4. L1 overflow + auto_retile=True -> Revising (rev=1) -> COMPLETE
        wl_big_s = make_q_gate_proj_workload(seq_len=512)
        m_auto = MappingIR(
            mapping_id="auto_l1",
            enable_auto_retile=True,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        r4 = run_perf_analysis(workload=wl_big_s, hw=self.hw, mapping=m_auto)
        self.assertEqual(r4.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertEqual(max(t.revision for t in r4.result.state_trace), 1)

        # 5. Scale SRAM overflow (K=8192, g=128) + auto_retile=True -> Revising (rev=1)
        #    In official mode, W4A16_G128_SCALE triggers TBD-W4A16-G128-BLOCK-QUANT -> PARTIAL + interval;
        #    in scenario mode with explicit restriction=False override -> COMPLETE + SCENARIO_ASSUMED.
        wl_k8192 = make_q_gate_proj_workload(seq_len=64, k_dim=8192, n_dim=2048, quant_format=QuantFormat.W4A16_G128_SCALE)
        r5_off = run_perf_analysis(workload=wl_k8192, hw=self.hw, mapping=m_auto, run_mode=RunMode.OFFICIAL)
        self.assertEqual(r5_off.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertEqual(max(t.revision for t in r5_off.result.state_trace), 1)
        self.assertIsNotNone(r5_off.result.total_cycles_interval)

        r5_scen = run_perf_analysis(
            workload=wl_k8192,
            hw=self.hw,
            mapping=m_auto,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": False},
        )
        self.assertEqual(r5_scen.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertTrue(r5_scen.result.scenario_watermark)
        self.assertEqual(max(t.revision for t in r5_scen.result.state_trace), 1)

        # 6. Unfixable physical violation (N0 > N1) -> direct pass-through Validating -> Delivering (rev=0) -> INVALID
        m_bad = MappingIR(
            mapping_id="bad_n0_n1",
            enable_auto_retile=True,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=128, l0_tile_n=256),),
        )
        r6 = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_bad)
        self.assertEqual(r6.result.result_verdict, ResultVerdict.INVALID)
        self.assertEqual(max(t.revision for t in r6.result.state_trace), 0)
        self.assertNotIn(StateName.REVISING, [t.to_state for t in r6.result.state_trace])

        # 7. Gate 3 narrative failure fixed on retry attempt 1 -> COMPLETE (rev=1)
        def fix_on_retry(attempt: int, reg: EvidenceRegistry) -> NarrativePayload:
            ev_tot = [r for r in reg.ordered_records() if r.metric_name == "total_cycles"][0]
            if attempt == 0:
                return NarrativePayload(diagnosis_claims=(DiagnosisClaim("c0", "Fake 999,999 cycles.", (ev_tot.evidence_id,)),))
            return NarrativePayload(
                diagnosis_claims=(DiagnosisClaim("c1", f"Latency is {ev_tot.value:,.0f} cycles.", (ev_tot.evidence_id,)),)
            )

        r7 = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_ok, narrative_provider=fix_on_retry)
        self.assertEqual(r7.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertEqual(max(t.revision for t in r7.result.state_trace), 1)

        # 8. Gate 3 narrative perpetually failing -> hits max_revisions=2 and terminates cleanly as PARTIAL
        def always_bad(_attempt: int, _reg: EvidenceRegistry) -> NarrativePayload:
            return NarrativePayload(diagnosis_claims=(DiagnosisClaim("bad", "Globally optimal 999,999 cycles.", ("ev_missing",)),))

        r8 = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_ok, narrative_provider=always_bad)
        self.assertEqual(r8.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertEqual(max(t.revision for t in r8.result.state_trace), 2)

        # 9. official mode touching TBD VAE -> direct PARTIAL with [low, high] interval (rev=0)
        wl_tbd_vae = make_two_op_subgraph_workload(seq_len=128, residency_state=ResidencyState.RESIDENT_L1, include_tbd_vae=True)
        m_two = MappingIR(
            mapping_id="m_two",
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id) for op in wl_tbd_vae.operators),
        )
        r9 = run_perf_analysis(workload=wl_tbd_vae, hw=self.hw, mapping=m_two, run_mode=RunMode.OFFICIAL)
        self.assertEqual(r9.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertFalse(r9.result.scenario_watermark)
        self.assertIsNotNone(r9.result.total_cycles_interval)
        assert r9.result.total_cycles_interval is not None
        self.assertLess(r9.result.total_cycles_interval.low, r9.result.total_cycles_interval.high)
        self.assertTrue(any(u.item_id == "TBD-VAE-SPEC" for u in r9.result.unresolved_items))
        self.assertEqual(max(t.revision for t in r9.result.state_trace), 0)

        # 10. official mode touching TBD TRANS engine -> direct PARTIAL with [low, high] interval
        wl_trans = WorkloadIR(
            workload_id="tbd_trans_only",
            source_id="unit_test",
            config_hash="trans_128",
            execution_phase=wl.execution_phase,
            batch_size=1,
            seq_len=128,
            kv_len=0,
            chunk_size=128,
            expected_total_params=0,
            operators=(
                OperatorNode(
                    op_id="op_trans",
                    op_type="transpose",
                    engine_hint=EngineType.TRANS,
                    quant_format=QuantFormat.W16A16,
                    is_mac_op=False,
                    m_tokens=128,
                    k_dim=2048,
                    n_dim=2048,
                    vector_elements=128 * 2048,
                    param_count=0,
                    uses_tbd_engine=True,
                    tbd_item_ids=("TBD-TRANS-BW",),
                ),
            ),
        )
        r10 = run_perf_analysis(
            workload=wl_trans,
            hw=self.hw,
            mapping=MappingIR(mapping_id="m_trans", operator_mappings=(OperatorMapping(op_id="op_trans"),)),
            run_mode=RunMode.OFFICIAL,
        )
        self.assertEqual(r10.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertIsNotNone(r10.result.total_cycles_interval)

        # 11. scenario mode with partial override stays PARTIAL; full explicit overrides -> COMPLETE + SCENARIO_ASSUMED
        r11_partial = run_perf_analysis(
            workload=wl_tbd_vae,
            hw=self.hw,
            mapping=m_two,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={"vae_elem_per_cycle_per_slice": 64.0},
        )
        self.assertEqual(r11_partial.result.result_verdict, ResultVerdict.PARTIAL)
        self.assertTrue(
            any(u.item_id == "TBD-W4A16-G128-BLOCK-QUANT" for u in r11_partial.result.unresolved_items)
        )

        r11 = run_perf_analysis(
            workload=wl_tbd_vae,
            hw=self.hw,
            mapping=m_two,
            run_mode=RunMode.SCENARIO,
            assumption_overrides={
                "vae_elem_per_cycle_per_slice": 64.0,
                "w4a16_g128_block_quant_restriction": False,
            },
        )
        self.assertEqual(r11.result.result_verdict, ResultVerdict.COMPLETE)
        self.assertTrue(r11.result.scenario_watermark)
        self.assertIn("SCENARIO_ASSUMED", r11.summary_md)
        self.assertIn("SCENARIO_ASSUMED", r11.analysis_html)

        # 12. User cancellation -> Terminated(CANCELLED)
        r12 = run_perf_analysis(workload=wl, hw=self.hw, mapping=m_ok, cancel_requested=True)
        self.assertEqual(r12.result.result_verdict, ResultVerdict.CANCELLED)


if __name__ == "__main__":
    unittest.main()
