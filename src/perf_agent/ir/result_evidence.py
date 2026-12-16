"""Result & Evidence IR and RunManifest schemas (Section 4.4)."""

from __future__ import annotations

from dataclasses import dataclass, field

from perf_agent.ir.base import (
    BottleneckLabel,
    ConstraintDiagnostic,
    CoverageTag,
    EvidenceRecord,
    IntervalBound,
    OptimalityLevel,
    ResultVerdict,
    RunMode,
    SolverMode,
    StateName,
    UnresolvedItem,
)


@dataclass(frozen=True)
class DualMacUtilization:
    """Mixed-precision dual MAC utilization; pure non-MAC operators strictly report None ('N/A')."""

    is_mac_op: bool
    eta_eff_engine: float | None
    eta_exec_engine: float | None
    eta_shape: float | None
    eta_eff_core_tae: float | None
    eta_exec_core_tae: float | None
    useful_macs: int
    executed_padded_macs: int
    engine_peak_macs_per_cycle: float
    core_tae_peak_macs_per_cycle: float
    vector_or_bw_util: float | None = None


@dataclass(frozen=True)
class LowerBoundBreakdown:
    t_phys_abs_lb: float
    t_work_lb: float
    t_span_lb: float
    t_lb_pi: float
    t_lb_best_found: float
    optimality_level: OptimalityLevel
    limiting_resource_abs: str
    limiting_resource_work: str
    per_window_overlap_lb: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class CapacityBudgetEntry:
    """Independent L2 spatial buffer peak budget (never summed with time-integrated traffic)."""

    memory_space: str  # "L1" | "L0" | "Scale_SRAM_WGT" | "Scale_SRAM_TOTAL" | "Online_FIFO"
    peak_bytes: int
    capacity_bytes: int
    within_capacity: bool
    breakdown: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ThreeLevelTrafficLedger:
    """L1 Logical -> L3 Per-Hierarchy Physical R+W -> L4 Physical Link Traffic."""

    l1_logical_bytes: dict[str, float]  # Act, Wgt, Out, KV, Scale
    l3_phys_mem_rd_bytes: dict[str, dict[str, float]]  # mem -> role -> bytes
    l3_phys_mem_wr_bytes: dict[str, dict[str, float]]  # mem -> role -> bytes
    l3_reconciliation_terms: dict[str, dict[str, float]]  # fused_elim, cache_hit, reload, pad_align, quant_meta
    l4_link_bytes: dict[str, float]  # DDR, L1, L1_to_L0, Online_FIFO


@dataclass(frozen=True)
class WaterfallStep:
    step_index: int  # 1..7
    name: str
    cumulative_cycles: float
    delta_cycles: float
    delta_util_loss: float  # (T_j - T_{j-1}) / T_total


@dataclass(frozen=True)
class CounterfactualSensitivityItem:
    loss_source: str
    marginal_delta_cycles: float
    marginal_delta_util: float
    baseline_cycles: float
    counterfactual_cycles: float
    additive: bool = False


@dataclass(frozen=True)
class ProfilingCounterRec:
    counter_name: str
    priority: int
    rationale: str
    target_subsystem: str


@dataclass(frozen=True)
class OperatorResult:
    op_id: str
    op_type: str
    engine: str
    solver_mode: SolverMode
    is_mac_op: bool
    t_useful_compute: float
    t_tae_executed: float
    t_prologue: float
    t_steady: float
    t_epilogue: float
    t_unhidden: float
    t_total: float
    t_overlap_lb: float
    ddr_read_bytes: float
    ddr_write_bytes: float
    ddr_total_bytes: float
    ddr_avg_bw: float
    ddr_sustained_bw: float
    l1_steady_margin: float
    l0_steady_margin: float
    s_hiding_line_ddr: float  # math.inf when singularity triggered
    s_hiding_line_l0: float
    dual_mac_util: DualMacUtilization
    capacity_budgets: tuple[CapacityBudgetEntry, ...]
    traffic_ledger: ThreeLevelTrafficLedger
    primary_bottleneck: BottleneckLabel
    coverage_tag: CoverageTag
    t_total_interval: IntervalBound | None = None
    retile_actions: tuple[str, ...] = ()
    evidence_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ConservationCheckItem:
    check_id: str
    name: str
    passed: bool
    status: str  # "PASS" | "FAIL" | "DIAGNOSTIC_ONLY"
    detail: str


@dataclass(frozen=True)
class ConservationReport:
    all_passed: bool
    blocking_failures: tuple[str, ...]
    checks: tuple[ConservationCheckItem, ...]


@dataclass(frozen=True)
class DiagnosisClaim:
    claim_id: str
    text: str
    evidence_ids: tuple[str, ...]
    category: str = "diagnosis"


@dataclass(frozen=True)
class SoftwareRecommendation:
    rec_id: str
    action_type: str  # "tiling" | "fusion" | "scheduling" | "kv_layout" | "dtype_quant" | "profiling"
    text: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class NarrativePayload:
    diagnosis_claims: tuple[DiagnosisClaim, ...] = ()
    recommendations: tuple[SoftwareRecommendation, ...] = ()


@dataclass(frozen=True)
class GateCheckResult:
    gate_id: str
    passed: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class StateTransitionRecord:
    step: int
    from_state: StateName
    to_state: StateName
    reason: str
    revision: int


@dataclass(frozen=True)
class ResultEvidenceIR:
    run_id: str
    result_verdict: ResultVerdict
    run_mode: RunMode
    solver_mode: SolverMode
    scenario_watermark: bool
    optimality_level: OptimalityLevel
    coverage_tag: CoverageTag
    total_cycles: float
    total_time_ms: float
    total_cycles_interval: IntervalBound | None
    aggregate_mac_util: DualMacUtilization
    lower_bounds: LowerBoundBreakdown
    operator_results: tuple[OperatorResult, ...]
    waterfall_7step: tuple[WaterfallStep, ...]
    waterfall_additive: bool
    counterfactual_sensitivity: tuple[CounterfactualSensitivityItem, ...]
    counterfactual_additive: bool
    primary_bottleneck: BottleneckLabel
    recommended_profiling_counters: tuple[ProfilingCounterRec, ...]
    conservation_report: ConservationReport
    legality_diagnostics: tuple[ConstraintDiagnostic, ...]
    unresolved_items: tuple[UnresolvedItem, ...]
    missing_inputs_checklist: tuple[str, ...]
    assumption_overrides: dict[str, object]
    gate_results: tuple[GateCheckResult, ...]
    narrative: NarrativePayload
    evidence_records: tuple[EvidenceRecord, ...]
    state_trace: tuple[StateTransitionRecord, ...]


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    schema_version: str
    run_mode: RunMode
    solver_mode: SolverMode
    result_verdict: ResultVerdict
    scenario_watermark: bool
    hw_profile_id: str
    hw_cfg_commit_sha: str
    hw_cfg_files_sha256: dict[str, str]
    calibration_version: str | None
    workload_source_id: str
    workload_config_hash: str
    missing_params_log: tuple[dict[str, object], ...]
    coverage_tag_distribution: dict[str, int]
    artifact_sha256: dict[str, str]
    deterministic_signature: str
    replay_command: str
    assumption_overrides: dict[str, object] = field(default_factory=dict)
