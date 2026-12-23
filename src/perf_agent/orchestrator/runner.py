"""End-to-end deterministic Phase 1A pipeline orchestrator connecting FSM, Engine, Gates 1-4, Reporting & Store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from perf_agent import __version__ as ENGINE_VERSION
from perf_agent.engine.attribution import (
    build_counterfactual_marginal_sensitivity,
    build_recommended_profiling_counters,
    build_seven_step_waterfall,
    classify_primary_bottleneck,
)
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    BottleneckLabel,
    ConstraintDiagnostic,
    CoverageTag,
    EvidenceRegistry,
    EvidenceType,
    OptimalityLevel,
    ResultVerdict,
    RunMode,
    SolverMode,
    StateName,
    sha256_obj,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.result_evidence import (
    ConservationReport,
    DualMacUtilization,
    GateCheckResult,
    LowerBoundBreakdown,
    NarrativePayload,
    ResultEvidenceIR,
)
from perf_agent.ir.workload import WorkloadIR
from perf_agent.orchestrator.missing_params import evaluate_planning_parameters
from perf_agent.orchestrator.state_machine import BoundedOrchestratorFSM
from perf_agent.reporting.gate_verifier import (
    build_deterministic_narrative,
    verify_gate1_zero_llm_math,
    verify_gate3_narrative,
)
from perf_agent.reporting.renderer import render_analysis_html, render_summary_markdown
from perf_agent.store.content_store import ContentAddressedStore, DeliveryBundle


@dataclass(frozen=True)
class PipelineRunOutput:
    result: ResultEvidenceIR
    bundle: DeliveryBundle | None
    summary_md: str
    analysis_html: str


def _empty_result_for_early_exit(
    *,
    run_id: str,
    verdict: ResultVerdict,
    run_mode: RunMode,
    solver_mode: SolverMode,
    scenario_watermark: bool,
    optimality_level: OptimalityLevel,
    legality_diagnostics: tuple[ConstraintDiagnostic, ...],
    missing_inputs: tuple[str, ...],
    assumption_overrides: dict[str, object],
    gate_results: tuple[GateCheckResult, ...],
    state_trace: tuple,
) -> ResultEvidenceIR:
    return ResultEvidenceIR(
        run_id=run_id,
        result_verdict=verdict,
        run_mode=run_mode,
        solver_mode=solver_mode,
        scenario_watermark=scenario_watermark,
        optimality_level=optimality_level,
        coverage_tag=CoverageTag.EXTRAPOLATED,
        total_cycles=0.0,
        total_time_ms=0.0,
        total_cycles_interval=None,
        aggregate_mac_util=DualMacUtilization(
            is_mac_op=False,
            eta_eff_engine=None,
            eta_exec_engine=None,
            eta_shape=None,
            eta_eff_core_tae=None,
            eta_exec_core_tae=None,
            useful_macs=0,
            executed_padded_macs=0,
            engine_peak_macs_per_cycle=0.0,
            core_tae_peak_macs_per_cycle=0.0,
        ),
        lower_bounds=LowerBoundBreakdown(
            t_phys_abs_lb=0.0,
            t_work_lb=0.0,
            t_span_lb=0.0,
            t_lb_pi=0.0,
            t_lb_best_found=0.0,
            optimality_level=optimality_level,
            limiting_resource_abs="NONE",
            limiting_resource_work="NONE",
        ),
        operator_results=(),
        waterfall_7step=(),
        waterfall_additive=True,
        counterfactual_sensitivity=(),
        counterfactual_additive=False,
        primary_bottleneck=BottleneckLabel.COMPUTE_TENSOR,
        recommended_profiling_counters=(),
        conservation_report=ConservationReport(all_passed=False, blocking_failures=(), checks=()),
        legality_diagnostics=legality_diagnostics,
        unresolved_items=(),
        missing_inputs_checklist=missing_inputs,
        assumption_overrides=dict(assumption_overrides),
        gate_results=gate_results,
        narrative=NarrativePayload(),
        evidence_records=(),
        state_trace=state_trace,
    )


def run_perf_analysis(
    *,
    workload: WorkloadIR | None,
    hw: HardwarePerformanceIR | None,
    mapping: MappingIR,
    run_mode: RunMode = RunMode.OFFICIAL,
    assumption_overrides: dict[str, object] | None = None,
    store_root: Path | None = None,
    output_dir: Path | None = None,
    replay_command: str = "perf-agent run",
    hitl_input_callback: Callable[[tuple[str, ...]], tuple[WorkloadIR | None, HardwarePerformanceIR | None]] | None = None,
    narrative_provider: Callable[[int, EvidenceRegistry], NarrativePayload] | None = None,
    cancel_requested: bool = False,
) -> PipelineRunOutput:
    """Execute the complete deterministic 8-state performance analysis pipeline."""
    fsm = BoundedOrchestratorFSM(max_revisions=2)
    overrides = dict(assumption_overrides or {})
    cur_workload = workload
    cur_hw = hw
    cur_mapping = mapping

    def _compute_run_id(wl: WorkloadIR | None, hw_ir: HardwarePerformanceIR | None, mp: MappingIR) -> str:
        return (
            "run_"
            + sha256_obj(
                {
                    "engine_version": ENGINE_VERSION,
                    "workload": wl,
                    "hardware_effective": hw_ir.canonical_identity_payload() if hw_ir is not None else None,
                    "mapping": mp,
                    "run_mode": run_mode.value,
                    "overrides": overrides,
                }
            )[:16]
        )

    run_id = _compute_run_id(cur_workload, cur_hw, cur_mapping)

    if cancel_requested:
        fsm.cancel("Cancelled before Planning")
        res = _empty_result_for_early_exit(
            run_id=run_id,
            verdict=ResultVerdict.CANCELLED,
            run_mode=run_mode,
            solver_mode=cur_mapping.solver_mode,
            scenario_watermark=(run_mode == RunMode.SCENARIO),
            optimality_level=cur_mapping.optimality_level,
            legality_diagnostics=(),
            missing_inputs=(),
            assumption_overrides=overrides,
            gate_results=(),
            state_trace=fsm.trace,
        )
        return PipelineRunOutput(result=res, bundle=None, summary_md="", analysis_html="")

    def _handle_unexpected_failure(exc: Exception, stage: str) -> PipelineRunOutput:
        if not fsm.is_terminal:
            fsm.fail(f"Internal error during {stage}: {type(exc).__name__}: {exc}")
        res = _empty_result_for_early_exit(
            run_id=run_id,
            verdict=ResultVerdict.FAILED,
            run_mode=run_mode,
            solver_mode=cur_mapping.solver_mode,
            scenario_watermark=(run_mode == RunMode.SCENARIO),
            optimality_level=cur_mapping.optimality_level,
            legality_diagnostics=(),
            missing_inputs=(f"Internal failure ({stage}): {type(exc).__name__}: {exc}",),
            assumption_overrides=overrides,
            gate_results=(),
            state_trace=fsm.trace,
        )
        return PipelineRunOutput(result=res, bundle=None, summary_md="", analysis_html="")

    try:
        # 1. Created -> Planning (+ WaitingForInput loop if Tier C blocker hit)
        fsm.transition(StateName.PLANNING, "Begin planning and 3-tier missing-parameter analysis")
        plan = evaluate_planning_parameters(
            workload=cur_workload,
            hw=cur_hw,
            run_mode=run_mode,
            assumption_overrides=overrides,
            mapping=cur_mapping,
        )

        if plan.has_tier_c_blocker:
            fsm.transition(StateName.WAITING_FOR_INPUT, f"Tier C missing inputs: {list(plan.tier_c_missing)}")
            if hitl_input_callback is not None:
                new_w, new_hw = hitl_input_callback(plan.tier_c_missing)
                if new_w is not None:
                    cur_workload = new_w
                if new_hw is not None:
                    cur_hw = new_hw
                run_id = _compute_run_id(cur_workload, cur_hw, cur_mapping)
                fsm.transition(StateName.PLANNING, "User supplied Tier C inputs; re-planning")
                plan = evaluate_planning_parameters(
                    workload=cur_workload,
                    hw=cur_hw,
                    run_mode=run_mode,
                    assumption_overrides=overrides,
                    mapping=cur_mapping,
                )

            if plan.has_tier_c_blocker or cur_workload is None or cur_hw is None:
                # The callback may decline or only resolve part of the checklist.
                # Record the remaining blockers without asking a second time.
                if fsm.state == StateName.PLANNING:
                    fsm.transition(StateName.WAITING_FOR_INPUT, f"Remaining Tier C inputs: {list(plan.tier_c_missing)}")
                fsm.transition(StateName.DELIVERING, "Tier C skipped/unresolved -> direct PARTIAL delivery")
                fsm.transition(
                    StateName.TERMINATED,
                    "Delivered PARTIAL with missing_inputs_checklist",
                    verdict=ResultVerdict.PARTIAL,
                )
                res = _empty_result_for_early_exit(
                    run_id=run_id,
                    verdict=ResultVerdict.PARTIAL,
                    run_mode=run_mode,
                    solver_mode=cur_mapping.solver_mode,
                    scenario_watermark=plan.scenario_watermark,
                    optimality_level=cur_mapping.optimality_level,
                    legality_diagnostics=(),
                    missing_inputs=plan.tier_c_missing,
                    assumption_overrides=plan.effective_overrides,
                    gate_results=(),
                    state_trace=fsm.trace,
                )
                summary_md = render_summary_markdown(result=res, hw=cur_hw, workload=cur_workload)
                analysis_html = render_analysis_html(result=res, hw=cur_hw, workload=cur_workload)
                bundle: DeliveryBundle | None = None
                if store_root is not None or output_dir is not None:
                    effective_store = store_root or (
                        output_dir.parent if output_dir is not None else Path(".perf_agent_store")
                    )
                    store = ContentAddressedStore(effective_store)
                    cache_key = store.compute_cache_key(
                        workload=cur_workload,
                        hw=cur_hw,
                        mapping=cur_mapping,
                        run_mode=run_mode.value,
                        assumption_overrides=plan.effective_overrides,
                    )
                    tier_c_log = tuple(
                        {"tier": "Tier_C", "missing_input": item} for item in plan.tier_c_missing
                    )
                    bundle = store.persist_delivery_bundle(
                        cache_key=cache_key,
                        workload=cur_workload,
                        hw=cur_hw,
                        mapping=cur_mapping,
                        result=res,
                        summary_md=summary_md,
                        analysis_html=analysis_html,
                        missing_params_log=plan.tier_a_derivations + plan.tier_b_assumptions + tier_c_log,
                        replay_command=replay_command,
                        output_dir=output_dir,
                    )
                return PipelineRunOutput(
                    result=res,
                    bundle=bundle,
                    summary_md=summary_md,
                    analysis_html=analysis_html,
                )
    except Exception as exc:
        return _handle_unexpected_failure(exc, "Planning")

    assert cur_workload is not None and cur_hw is not None

    try:
        return _execute_and_deliver_pipeline(
            fsm=fsm,
            run_id=run_id,
            cur_workload=cur_workload,
            cur_hw=cur_hw,
            cur_mapping=cur_mapping,
            plan=plan,
            run_mode=run_mode,
            store_root=store_root,
            output_dir=output_dir,
            replay_command=replay_command,
            narrative_provider=narrative_provider,
        )
    except Exception as exc:
        return _handle_unexpected_failure(exc, fsm.state.value)


def _execute_and_deliver_pipeline(
    *,
    fsm: BoundedOrchestratorFSM,
    run_id: str,
    cur_workload: WorkloadIR,
    cur_hw: HardwarePerformanceIR,
    cur_mapping: MappingIR,
    plan,
    run_mode: RunMode,
    store_root: Path | None,
    output_dir: Path | None,
    replay_command: str,
    narrative_provider: Callable[[int, EvidenceRegistry], NarrativePayload] | None,
) -> PipelineRunOutput:
    # 2. Planning -> Executing -> Validating <-> Revising (bounded max_revisions = 2)
    checker = LegalityChecker()
    conservator = ConservationValidator()
    fsm.transition(StateName.EXECUTING, "Enter pure-Python deterministic solver")

    final_verdict: ResultVerdict = ResultVerdict.COMPLETE
    final_result: ResultEvidenceIR | None = None
    narrative_attempt = 0

    while True:
        registry = EvidenceRegistry()
        # Gate 4: Hardware legality check
        legality = checker.check(
            cur_workload,
            cur_hw,
            cur_mapping,
            run_mode=run_mode,
            assumption_overrides=plan.effective_overrides,
        )
        # In v6-compat mode, L1/L0 overflow warnings do not block unless N0>N1 or non-capacity hard violation
        hard_illegal = not legality.is_legal and (
            cur_mapping.solver_mode == SolverMode.PHYSICS_STRICT
            or any(d.code not in {"L1_CAPACITY_OVERFLOW", "L0_CAPACITY_OVERFLOW"} for d in legality.diagnostics)
        )

        gate4 = GateCheckResult(
            gate_id="Gate4_ReadOnlyAndLegality",
            passed=not hard_illegal,
            violations=tuple(f"{d.code}: {d.message}" for d in legality.diagnostics) if hard_illegal else (),
        )

        if hard_illegal:
            fsm.transition(StateName.VALIDATING, "Gate 4 legality failure detected")
            if legality.auto_fixable and cur_mapping.enable_auto_retile and fsm.can_revise:
                fsm.transition(StateName.REVISING, "Auto-retile mapping to resolve L1/L0/Scale SRAM overflow")
                cur_mapping, _actions = auto_retile_mapping(cur_workload, cur_hw, cur_mapping)
                fsm.transition(StateName.EXECUTING, "Re-execute solver with auto-retiled mapping")
                continue

            # Non-auto-fixable INVALID (or revisions exhausted) -> direct pass-through to Delivering!
            final_verdict = ResultVerdict.INVALID
            fsm.transition(StateName.DELIVERING, "Non-fixable legality violation -> direct INVALID delivery")
            final_result = _empty_result_for_early_exit(
                run_id=run_id,
                verdict=ResultVerdict.INVALID,
                run_mode=run_mode,
                solver_mode=cur_mapping.solver_mode,
                scenario_watermark=plan.scenario_watermark,
                optimality_level=cur_mapping.optimality_level,
                legality_diagnostics=legality.diagnostics,
                missing_inputs=(),
                assumption_overrides=plan.effective_overrides,
                gate_results=(gate4,),
                state_trace=fsm.trace,
            )
            break

        # Solve workload deterministically
        solve_out = solve_workload(
            workload=cur_workload,
            hw=cur_hw,
            mapping=cur_mapping,
            run_mode=run_mode,
            assumption_overrides=plan.effective_overrides,
            registry=registry,
            active_tbd_item_ids=plan.unresolved_tbd_item_ids,
        )
        waterfall = build_seven_step_waterfall(solve_out)
        counterfactual = build_counterfactual_marginal_sensitivity(
            workload=cur_workload,
            hw=cur_hw,
            mapping=cur_mapping,
            run_mode=run_mode,
            assumption_overrides=plan.effective_overrides,
            baseline=solve_out,
        )
        primary_bn = classify_primary_bottleneck(solve_out)
        prof_counters = build_recommended_profiling_counters(primary_bn, counterfactual)

        # Register aggregate evidence records
        cov_tag = (
            CoverageTag.REF_ALIGNED_ONLY
            if (cur_mapping.solver_mode == SolverMode.V6_COMPAT or cur_mapping.ideal_overhead_ref)
            else CoverageTag.EXTRAPOLATED
            if cur_hw.measured_effective.calibration_version is None
            else cur_hw.measured_effective.coverage_tag
        )
        ev_agg_tot = registry.register(
            namespace="aggregate",
            metric_name="total_cycles",
            value=solve_out.total_cycles,
            unit="cycles",
            evidence_type=EvidenceType.TBD if plan.triggers_partial_tbd else EvidenceType.ANALYTICAL_DERIVATION,
            source=f"solver:{cur_mapping.solver_mode.value}",
            coverage_tag=cov_tag,
            interval=solve_out.total_cycles_interval,
        )
        ev_agg_util_id: str | None = None
        if solve_out.aggregate_mac_util.eta_eff_engine is not None:
            ev_agg_util = registry.register(
                namespace="aggregate",
                metric_name="eta_eff_pct",
                value=solve_out.aggregate_mac_util.eta_eff_engine * 100.0,
                unit="%",
                evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
                source=f"solver:{cur_mapping.solver_mode.value}",
                coverage_tag=cov_tag,
            )
            ev_agg_util_id = ev_agg_util.evidence_id

        # Gate 2: Five-fold semantic conservation
        cons_report = conservator.validate(
            workload=cur_workload,
            hw=cur_hw,
            solver_mode=cur_mapping.solver_mode,
            operator_results=solve_out.operator_results,
            aggregate_mac_util=solve_out.aggregate_mac_util,
            lower_bounds=solve_out.lower_bounds,
            total_cycles=solve_out.total_cycles,
        )
        gate2 = GateCheckResult(
            gate_id="Gate2_FiveFoldConservation",
            passed=cons_report.all_passed,
            violations=cons_report.blocking_failures,
        )

        # Build / validate narrative (Gate 1 & Gate 3)
        fsm.transition(StateName.VALIDATING, "Validate Gate 1-4 invariants")
        while True:
            if narrative_provider is not None:
                narrative = narrative_provider(narrative_attempt, registry)
            else:
                narrative = build_deterministic_narrative(
                    operator_results=solve_out.operator_results,
                    total_cycles=solve_out.total_cycles,
                    total_cycles_ev_id=ev_agg_tot.evidence_id,
                    agg_util_ev_id=ev_agg_util_id,
                    optimality_level=cur_mapping.optimality_level,
                    run_mode=run_mode,
                    scenario_watermark=plan.scenario_watermark,
                )

            gate1 = verify_gate1_zero_llm_math(narrative, registry.records)
            gate3 = verify_gate3_narrative(
                narrative=narrative,
                evidence_map=registry.records,
                optimality_level=cur_mapping.optimality_level,
                run_mode=run_mode,
                scenario_watermark=plan.scenario_watermark,
                coverage_tag=cov_tag,
                operator_results=solve_out.operator_results,
                clock_ghz=cur_hw.configured_spec.clock_ghz,
            )

            if (not gate1.passed or not gate3.passed) and fsm.can_revise:
                fsm.transition(StateName.REVISING, "Gate 1/3 narrative verification failed; rewriting narrative")
                narrative_attempt += 1
                fsm.transition(StateName.VALIDATING, "Re-validate rewritten narrative")
                continue
            break

        all_gates = (gate1, gate2, gate3, gate4)
        if not gate2.passed:
            final_verdict = ResultVerdict.INVALID
            fsm.transition(StateName.DELIVERING, "Gate 2 conservation violation -> INVALID delivery")
        elif not gate1.passed or not gate3.passed:
            # Revisions exhausted on narrative -> fallback to PARTIAL with violations recorded
            final_verdict = ResultVerdict.PARTIAL
            fsm.transition(StateName.DELIVERING, "Gate 1/3 revisions exhausted -> PARTIAL delivery")
        elif plan.triggers_partial_tbd:
            final_verdict = ResultVerdict.PARTIAL
            fsm.transition(StateName.DELIVERING, f"{run_mode.value} mode has unresolved TBD parameters -> PARTIAL interval delivery")
        else:
            final_verdict = ResultVerdict.COMPLETE
            fsm.transition(StateName.DELIVERING, "All Gate 1-4 checks passed -> COMPLETE delivery")

        final_result = ResultEvidenceIR(
            run_id=run_id,
            result_verdict=final_verdict,
            run_mode=run_mode,
            solver_mode=cur_mapping.solver_mode,
            scenario_watermark=plan.scenario_watermark,
            optimality_level=cur_mapping.optimality_level,
            coverage_tag=cov_tag,
            total_cycles=solve_out.total_cycles,
            total_time_ms=solve_out.total_time_ms,
            total_cycles_interval=solve_out.total_cycles_interval,
            aggregate_mac_util=solve_out.aggregate_mac_util,
            lower_bounds=solve_out.lower_bounds,
            operator_results=solve_out.operator_results,
            waterfall_7step=waterfall,
            waterfall_additive=True,
            counterfactual_sensitivity=counterfactual,
            counterfactual_additive=False,
            primary_bottleneck=primary_bn,
            recommended_profiling_counters=prof_counters,
            conservation_report=cons_report,
            legality_diagnostics=legality.diagnostics,
            unresolved_items=plan.unresolved_items,
            missing_inputs_checklist=(),
            assumption_overrides=plan.effective_overrides,
            gate_results=all_gates,
            narrative=narrative,
            evidence_records=tuple(registry.ordered_records()),
            state_trace=fsm.trace,
        )
        break

    assert final_result is not None
    # Complete FSM Delivering -> Terminated(verdict)
    fsm.transition(StateName.TERMINATED, f"Delivery complete with verdict={final_verdict.value}", verdict=final_verdict)
    # Refresh trace with final Terminated record
    from dataclasses import replace as dc_replace

    final_result = dc_replace(final_result, state_trace=fsm.trace)

    summary_md = render_summary_markdown(result=final_result, hw=cur_hw, workload=cur_workload)
    analysis_html = render_analysis_html(result=final_result, hw=cur_hw, workload=cur_workload)

    bundle: DeliveryBundle | None = None
    if store_root is not None or output_dir is not None:
        effective_store = store_root or (output_dir.parent if output_dir is not None else Path(".perf_agent_store"))
        store = ContentAddressedStore(effective_store)
        cache_key = store.compute_cache_key(
            workload=cur_workload,
            hw=cur_hw,
            mapping=cur_mapping,
            run_mode=run_mode.value,
            assumption_overrides=plan.effective_overrides,
        )
        missing_log = plan.tier_a_derivations + plan.tier_b_assumptions
        bundle = store.persist_delivery_bundle(
            cache_key=cache_key,
            workload=cur_workload,
            hw=cur_hw,
            mapping=cur_mapping,
            result=final_result,
            summary_md=summary_md,
            analysis_html=analysis_html,
            missing_params_log=missing_log,
            replay_command=replay_command,
            output_dir=output_dir,
        )

    return PipelineRunOutput(
        result=final_result,
        bundle=bundle,
        summary_md=summary_md,
        analysis_html=analysis_html,
    )
