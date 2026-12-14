"""Three-tier missing parameter governance (Tier A/B/C) and official/scenario TBD resolver (Section 2.3 & 3.2)."""

from __future__ import annotations

from dataclasses import dataclass

from perf_agent.ir.base import (
    EvidenceType,
    IntervalBound,
    RunMode,
    UnresolvedItem,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.tbd import (
    TBD_ITEM_TO_OVERRIDE_KEY,
    resolve_operator_tbd_item_ids,
)
from perf_agent.ir.workload import WorkloadIR


@dataclass(frozen=True)
class PlanningCheckResult:
    tier_a_derivations: tuple[dict[str, object], ...]
    tier_b_assumptions: tuple[dict[str, object], ...]
    tier_c_missing: tuple[str, ...]
    unresolved_items: tuple[UnresolvedItem, ...]
    triggers_partial_tbd: bool
    scenario_watermark: bool
    effective_overrides: dict[str, object]
    unresolved_tbd_item_ids: frozenset[str] = frozenset()

    @property
    def has_tier_c_blocker(self) -> bool:
        return len(self.tier_c_missing) > 0


def evaluate_planning_parameters(
    *,
    workload: WorkloadIR | None,
    hw: HardwarePerformanceIR | None,
    run_mode: RunMode,
    assumption_overrides: dict[str, object] | None = None,
    mapping: MappingIR | None = None,
) -> PlanningCheckResult:
    """Deterministically execute Tier A derivation, Tier B interval injection, Tier C blocking, and TBD governance."""
    overrides = dict(assumption_overrides or {})
    tier_a: list[dict[str, object]] = []
    tier_b: list[dict[str, object]] = []
    tier_c: list[str] = []
    unresolved: list[UnresolvedItem] = []

    # Tier C: Legality-blocking missing specs
    if hw is None:
        tier_c.append("Hardware profile is missing (specify e.g. npu_a1_perform_4slice).")
    if workload is None:
        tier_c.append("WorkloadIR is missing.")
    elif not workload.operators:
        tier_c.append("WorkloadIR contains zero operators.")
    else:
        for op in workload.operators:
            if op.is_mac_op and (op.m_tokens <= 0 or op.k_dim <= 0 or op.n_dim <= 0):
                tier_c.append(
                    f"Operator {op.op_id} has invalid/unbounded shape (M={op.m_tokens}, K={op.k_dim}, N={op.n_dim})."
                )
            elif not op.is_mac_op and op.vector_elements <= 0 and (op.m_tokens <= 0 or op.n_dim <= 0):
                tier_c.append(
                    f"Non-MAC operator {op.op_id} has zero/invalid element count (vector_elements={op.vector_elements}, M={op.m_tokens}, N={op.n_dim})."
                )

    if tier_c or hw is None or workload is None:
        return PlanningCheckResult(
            tier_a_derivations=tuple(tier_a),
            tier_b_assumptions=tuple(tier_b),
            tier_c_missing=tuple(tier_c),
            unresolved_items=tuple(unresolved),
            triggers_partial_tbd=False,
            scenario_watermark=(run_mode == RunMode.SCENARIO),
            effective_overrides=overrides,
        )

    # Tier A: Deterministic derivations from authoritative SPEC & topology
    for op in workload.operators:
        if op.is_mac_op:
            mac_core = hw.theoretical_peak.core_tae_peak_macs(op.quant_format)
            tier_a.append(
                {
                    "tier": "Tier_A",
                    "op_id": op.op_id,
                    "field": "macCore",
                    "value": mac_core,
                    "formula": f"num_slices({hw.theoretical_peak.num_slices}) * peak_macs_{op.quant_format.tae_peak_key}",
                    "evidence_type": EvidenceType.SPEC_DERIVED.value,
                }
            )

    # Tier B: Named runtime assumptions with mandatory sensitivity interval bands
    tb = hw.tier_b_assumptions
    tier_b.append(
        {
            "tier": "Tier_B",
            "field": "eta_l1",
            "default": hw.active_eta_l1,
            "interval": [tb.eta_l1_low, tb.eta_l1_high],
            "evidence_type": EvidenceType.ASSUMED.value,
        }
    )
    tier_b.append(
        {
            "tier": "Tier_B",
            "field": "ddr_n_outstanding",
            "default": hw.active_ddr_n_outstanding,
            "interval": [tb.ddr_n_outstanding_low, tb.ddr_n_outstanding_high],
            "evidence_type": EvidenceType.ASSUMED.value,
        }
    )

    # Pending TBD / CONFLICTED governance under official vs scenario
    pending_by_id = {str(item.get("item_id")): item for item in hw.pending_items}
    hit_item_ids: list[str] = []
    for op in workload.operators:
        om = mapping.mapping_for(op.op_id) if mapping is not None else None
        for tid in resolve_operator_tbd_item_ids(op, om):
            if tid not in hit_item_ids:
                hit_item_ids.append(tid)

    triggers_partial = False
    scenario_watermark = run_mode == RunMode.SCENARIO
    unresolved_ids: set[str] = set()

    for tid in hit_item_ids:
        meta = pending_by_id.get(tid, {})
        override_key = str(meta.get("scenario_override_key", TBD_ITEM_TO_OVERRIDE_KEY.get(tid, tid)))
        iv_low = float(meta.get("interval_low", 0.0))
        iv_high = float(meta.get("interval_high", 0.0))
        iv = (
            IntervalBound(
                low=iv_low,
                high=iv_high,
                unit="param_units",
                parameter=str(meta.get("interval_param", override_key)),
            )
            if iv_high >= iv_low and (iv_low != 0.0 or iv_high != 0.0)
            else None
        )
        override_applied = (
            run_mode == RunMode.SCENARIO
            and (override_key in overrides)
            and overrides[override_key] is not None
        )
        if override_applied:
            scenario_watermark = True
        else:
            # Both official mode AND scenario mode without explicit override MUST trigger PARTIAL
            triggers_partial = True
            unresolved_ids.add(tid)

        unresolved.append(
            UnresolvedItem(
                item_id=tid,
                subsystem=str(meta.get("subsystem", "UNKNOWN")),
                status=str(meta.get("status", "TBD")),
                description=str(meta.get("description", f"Pending spec item {tid}")),
                interval=iv,
                override_key=override_key,
                override_applied=override_applied,
                override_value=overrides.get(override_key) if override_applied else None,
            )
        )

    if overrides and run_mode == RunMode.SCENARIO:
        scenario_watermark = True

    return PlanningCheckResult(
        tier_a_derivations=tuple(tier_a),
        tier_b_assumptions=tuple(tier_b),
        tier_c_missing=tuple(tier_c),
        unresolved_items=tuple(unresolved),
        triggers_partial_tbd=triggers_partial,
        scenario_watermark=scenario_watermark,
        effective_overrides=overrides,
        unresolved_tbd_item_ids=frozenset(unresolved_ids),
    )
