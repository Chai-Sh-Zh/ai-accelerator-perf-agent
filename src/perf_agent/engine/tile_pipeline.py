"""Dual-mode intra-operator analytical solver: v6-compat and physics-strict (Section 4.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from perf_agent.engine.legality import compute_op_buffer_footprint
from perf_agent.engine.lower_bounds import (
    compute_littles_law_ddr_cycles,
    compute_s_hiding_line_ddr,
    compute_s_hiding_line_l0,
    compute_three_layer_lower_bounds,
)
from perf_agent.ir.base import (
    BottleneckLabel,
    ColdFetchReason,
    CoverageTag,
    EngineType,
    EvidenceRegistry,
    EvidenceType,
    IntervalBound,
    QuantFormat,
    ResidencyState,
    RunMode,
    SolverMode,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.result_evidence import (
    CapacityBudgetEntry,
    DualMacUtilization,
    LowerBoundBreakdown,
    OperatorResult,
    ThreeLevelTrafficLedger,
)
from perf_agent.ir.tbd import (
    TBD_ITEM_TO_OVERRIDE_KEY,
    resolve_operator_tbd_item_ids,
)
from perf_agent.ir.workload import OperatorNode, TensorEdge, WorkloadIR


@dataclass(frozen=True)
class SubgraphSolveOutput:
    operator_results: tuple[OperatorResult, ...]
    lower_bounds: LowerBoundBreakdown
    aggregate_mac_util: DualMacUtilization
    total_cycles: float
    total_time_ms: float
    total_cycles_interval: IntervalBound | None
    # Waterfall stage components for exact 7-step conservative decomposition
    stage_t1_useful_compute: float
    stage_t2_padded_compute: float
    stage_t3_steady_bus_ksplit: float
    stage_t4_pro_epi_ddr_lat: float
    stage_t5_desc_hsu_sync: float
    stage_t6_non_mac_exposed: float
    stage_t7_total: float


def _build_capacity_budgets(
    op: OperatorNode,
    om: OperatorMapping,
    hw: HardwarePerformanceIR,
    staging_bytes: int = 0,
) -> tuple[CapacityBudgetEntry, ...]:
    cfg = hw.configured_spec
    fp = compute_op_buffer_footprint(op, om, hw)
    entries = [
        CapacityBudgetEntry(
            memory_space="L1",
            peak_bytes=fp.l1_total_bytes + staging_bytes,
            capacity_bytes=cfg.l1_size_bytes,
            within_capacity=fp.l1_total_bytes + staging_bytes <= cfg.l1_size_bytes,
            breakdown={
                "act": fp.l1_act_bytes,
                "ldma_staging_ping_pong": staging_bytes,
                "wgt_ping_pong": fp.l1_wgt_bytes,
                "scale_ping_pong": fp.l1_scale_bytes,
                "out_ping_pong": fp.l1_out_bytes,
            },
        ),
        CapacityBudgetEntry(
            memory_space="L0",
            peak_bytes=fp.l0_total_bytes,
            capacity_bytes=cfg.l0_size_bytes,
            within_capacity=fp.l0_total_bytes <= cfg.l0_size_bytes,
            breakdown={"act": fp.l0_act_bytes, "wgt_ping_pong": fp.l0_wgt_bytes},
        ),
        CapacityBudgetEntry(
            memory_space="Scale_SRAM_WGT",
            peak_bytes=fp.scale_sram_wgt_bytes,
            capacity_bytes=cfg.l0_scale_wgt_slot_bytes,
            within_capacity=fp.scale_sram_wgt_bytes <= cfg.l0_scale_wgt_slot_bytes,
            breakdown={"wgt_scale_ping_pong": fp.scale_sram_wgt_bytes},
        ),
        CapacityBudgetEntry(
            memory_space="Scale_SRAM_TOTAL",
            peak_bytes=fp.scale_sram_total_bytes,
            capacity_bytes=cfg.l0_scale_buffer_size_bytes,
            within_capacity=fp.scale_sram_total_bytes <= cfg.l0_scale_buffer_size_bytes,
            breakdown={
                "wgt_scale_ping_pong": fp.scale_sram_wgt_bytes,
                "act_scale": fp.scale_sram_act_bytes,
            },
        ),
        CapacityBudgetEntry(
            memory_space="Online_FIFO",
            peak_bytes=om.online_fifo_fusion.microblock_bytes if om.online_fifo_fusion.enabled else 0,
            capacity_bytes=cfg.online_fifo.total_size_bytes,
            within_capacity=(
                (om.online_fifo_fusion.microblock_bytes if om.online_fifo_fusion.enabled else 0)
                <= cfg.online_fifo.total_size_bytes
            ),
            breakdown={
                "slot_bytes": cfg.online_fifo.slot_bytes,
                "slot_num": cfg.online_fifo.slot_num,
            },
        ),
    ]
    return tuple(entries)


def _solve_linear_v6_compat(
    op: OperatorNode,
    om: OperatorMapping,
    hw: HardwarePerformanceIR,
    registry: EvidenceRegistry,
    *,
    is_external_input: bool = True,
    is_external_output: bool = True,
) -> tuple[OperatorResult, dict[str, float], dict[str, float]]:
    """Exact reproduction of prefill_linear_mac_utilization_v6.html (0.00% regression target)."""
    cfg = hw.configured_spec
    s = op.m_tokens
    k = op.k_dim
    n = op.n_dim
    slices = cfg.num_slices
    mac_slice = hw.theoretical_peak.slice_tae_peak_macs(op.quant_format)
    mac_core = slices * mac_slice
    ddr_bw = float(cfg.ddr_bw_bytes)
    l1_bw = float(cfg.l1_bw_bytes)
    b_a = op.act_bytes_per_elem
    b_w = op.quant_format.weight_bytes_per_param
    b_o = op.out_bytes_per_elem

    l1_tile = om.l1_tile_n
    l0_tile = om.l0_tile_n
    first_l1_n = min(n, l1_tile)
    last_l1_n = (n % l1_tile) or min(n, l1_tile)
    first_l0_n = min(first_l1_n, l0_tile)
    l1_tiles = math.ceil(n / l1_tile)

    act_bytes = float(s * k) * b_a
    ddr_wgt_rd = 0.0
    ddr_out_wr = 0.0
    for i in range(l1_tiles):
        tile_n = min(l1_tile, n - i * l1_tile)
        ddr_wgt_rd += float(k * tile_n) * b_w
        ddr_out_wr += float(s * tile_n) * b_o

    ddr_rd = act_bytes + ddr_wgt_rd
    ddr_wr = ddr_out_wr
    ddr_tot = ddr_rd + ddr_wr

    t_tae = float(s * k * n) / float(mac_core)
    act_ddr = act_bytes / ddr_bw
    wgt_ddr = (float(k * first_l1_n) * b_w) / ddr_bw
    per_slice_tokens = math.ceil(s / slices)
    per_act = float(per_slice_tokens * k) * b_a
    per_slice_bw = l1_bw / float(slices)
    act_l0 = per_act / per_slice_bw
    wgt_l0 = (float(k * first_l0_n) * b_w) / per_slice_bw
    out_end = (float(s * last_l1_n) * b_o) / ddr_bw

    t_pro = act_ddr + wgt_ddr + act_l0 + wgt_l0
    t_epi = out_end
    t_unhidden = t_pro + t_epi
    t_total = t_tae + t_unhidden
    util = t_tae / t_total if t_total > 0 else 0.0

    # Steady margins for display
    first_tile_ddr = (float(k * first_l1_n) * b_w) + (float(s * first_l1_n) * b_o)
    l1_margin = (float(s * k * first_l1_n) / mac_core) / (first_tile_ddr / ddr_bw) if first_tile_ddr > 0 else math.inf
    l0_margin = (float(s * k * first_l0_n) / mac_core) / ((float(k * first_l0_n) * b_w) / per_slice_bw)

    s_hide_ddr = compute_s_hiding_line_ddr(
        k_dim=k, b_w=b_w, b_o=b_o, bw_ddr_eff=ddr_bw, mac_core=float(mac_core), num_slices=slices
    )
    s_hide_l0 = compute_s_hiding_line_l0(b_w=b_w, mdma_bw_per_slice=per_slice_bw, mac_core=float(mac_core))

    dual_util = DualMacUtilization(
        is_mac_op=True,
        eta_eff_engine=util,
        eta_exec_engine=util,
        eta_shape=1.0,
        eta_eff_core_tae=util,
        eta_exec_core_tae=util,
        useful_macs=s * k * n,
        executed_padded_macs=s * k * n,
        engine_peak_macs_per_cycle=float(mac_core),
        core_tae_peak_macs_per_cycle=float(mac_core),
    )

    ledger = ThreeLevelTrafficLedger(
        l1_logical_bytes={
            "Act": act_bytes,
            "Wgt": float(k * n) * op.quant_format.raw_weight_bytes_per_param,
            "Out": ddr_out_wr,
            "KV": 0.0,
            "Scale": float(k * n) * op.quant_format.scale_bytes_per_param,
        },
        l3_phys_mem_rd_bytes={
            "DDR": {"Act": act_bytes, "Wgt": ddr_wgt_rd, "Out": 0.0},
            "L1": {"Act": act_bytes, "Wgt": ddr_wgt_rd, "Out": ddr_out_wr},
            "L0": {"Act": per_act * slices, "Wgt": ddr_wgt_rd * slices, "Out": 0.0},
        },
        l3_phys_mem_wr_bytes={
            "DDR": {"Act": 0.0, "Wgt": 0.0, "Out": ddr_out_wr},
            "L1": {"Act": act_bytes, "Wgt": ddr_wgt_rd, "Out": ddr_out_wr},
            "L0": {"Act": per_act * slices, "Wgt": ddr_wgt_rd * slices, "Out": 0.0},
        },
        l3_reconciliation_terms={
            "DDR": {
                "fused_elim": 0.0,
                "cache_hit": 0.0,
                "reload": 0.0,
                "pad_align": 0.0,
                "quant_meta": float(k * n) * op.quant_format.scale_bytes_per_param,
            }
        },
        l4_link_bytes={
            "DDR": ddr_tot,
            "L1": 2.0 * (act_bytes + ddr_wgt_rd + ddr_out_wr),
            "L1_to_L0": per_act * slices + ddr_wgt_rd * slices,
            "Online_FIFO": 0.0,
        },
    )

    ev_tot = registry.register(
        namespace=op.op_id,
        metric_name="total_cycles",
        value=t_total,
        unit="cycles",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:v6-compat",
        formula="TAE + actDdr + wgtDdr + actL0 + wgtL0 + outEnd",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )
    ev_tae = registry.register(
        namespace=op.op_id,
        metric_name="tae_cycles",
        value=t_tae,
        unit="cycles",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:v6-compat",
        formula="S * K * N / macCore",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )
    ev_unh = registry.register(
        namespace=op.op_id,
        metric_name="unhidden_cycles",
        value=t_unhidden,
        unit="cycles",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:v6-compat",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )
    ev_util = registry.register(
        namespace=op.op_id,
        metric_name="mac_util_pct",
        value=util * 100.0,
        unit="%",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:v6-compat",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )
    ev_bw = registry.register(
        namespace=op.op_id,
        metric_name="ddr_avg_bw",
        value=ddr_tot / t_total if t_total > 0 else 0.0,
        unit="B/c",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:v6-compat",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )

    op_res = OperatorResult(
        op_id=op.op_id,
        op_type=op.op_type,
        engine=op.engine_hint.value,
        solver_mode=SolverMode.V6_COMPAT,
        is_mac_op=True,
        t_useful_compute=t_tae,
        t_tae_executed=t_tae,
        t_prologue=t_pro,
        t_steady=t_tae,
        t_epilogue=t_epi,
        t_unhidden=t_unhidden,
        t_total=t_total,
        t_overlap_lb=max(t_tae, ddr_tot / ddr_bw),
        ddr_read_bytes=ddr_rd,
        ddr_write_bytes=ddr_wr,
        ddr_total_bytes=ddr_tot,
        ddr_avg_bw=ddr_tot / t_total if t_total > 0 else 0.0,
        ddr_sustained_bw=ddr_bw,
        l1_steady_margin=l1_margin,
        l0_steady_margin=l0_margin,
        s_hiding_line_ddr=s_hide_ddr.s_min_exact,
        s_hiding_line_l0=s_hide_l0,
        dual_mac_util=dual_util,
        capacity_budgets=_build_capacity_budgets(op, om, hw),
        traffic_ledger=ledger,
        primary_bottleneck=BottleneckLabel.PIPELINE_BOUNDARY if t_unhidden > 0 else BottleneckLabel.COMPUTE_TENSOR,
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
        evidence_ids={
            "total_cycles": ev_tot.evidence_id,
            "tae_cycles": ev_tae.evidence_id,
            "unhidden_cycles": ev_unh.evidence_id,
            "mac_util_pct": ev_util.evidence_id,
            "ddr_avg_bw": ev_bw.evidence_id,
        },
    )
    mandatory_ddr_v6 = (
        (act_bytes if is_external_input else 0.0)
        + ddr_wgt_rd
        + (ddr_out_wr if is_external_output else 0.0)
    )
    res_work = {
        "compute_cycles": t_tae,
        "ddr_bytes": ddr_tot,
        "l1_bytes": 2.0 * (act_bytes + ddr_wgt_rd + ddr_out_wr),
        "l0_mdma_bytes": per_act + ddr_wgt_rd,
        "mandatory_ddr_bytes": mandatory_ddr_v6,
    }
    wf_parts = {
        "t1": t_tae,
        "t2": t_tae,
        "t3": t_tae,
        "t4": t_total,
        "t5": t_total,
        "t6": t_total,
    }
    return op_res, res_work, wf_parts


def _effective_unresolved_tbds(
    op: OperatorNode,
    om: OperatorMapping,
    run_mode: RunMode,
    assumption_overrides: dict[str, object],
    active_tbd_item_ids: frozenset[str] | None,
) -> frozenset[str]:
    """Single source of truth for per-operator unresolved TBD items driving interval solving."""
    op_tbds = frozenset(resolve_operator_tbd_item_ids(op, om))
    if active_tbd_item_ids is not None:
        return op_tbds & active_tbd_item_ids
    unresolved: set[str] = set()
    for tid in op_tbds:
        ov_key = TBD_ITEM_TO_OVERRIDE_KEY.get(tid)
        if (
            run_mode == RunMode.SCENARIO
            and ov_key is not None
            and ov_key in assumption_overrides
            and assumption_overrides[ov_key] is not None
        ):
            continue
        unresolved.add(tid)
    return frozenset(unresolved)


def _solve_linear_physics_strict(
    op: OperatorNode,
    om: OperatorMapping,
    hw: HardwarePerformanceIR,
    mapping: MappingIR,
    registry: EvidenceRegistry,
    *,
    run_mode: RunMode = RunMode.OFFICIAL,
    assumption_overrides: dict[str, object] | None = None,
    input_residency: ResidencyState = ResidencyState.MATERIALIZED_DDR,
    output_residency: ResidencyState = ResidencyState.MATERIALIZED_DDR,
    is_external_input: bool = True,
    is_external_output: bool = True,
    op_unresolved_tbds: frozenset[str] | None = None,
    row_alignment_per_slice: int = 1,
    _mac_core_override: float | None = None,
    _suppress_interval: bool = False,
) -> tuple[OperatorResult, dict[str, float], dict[str, float]]:
    """First-principles physics-strict nested L1/L0 3-stage pipeline solver (Section 4.3)."""
    cfg = hw.configured_spec
    slices = cfg.num_slices
    overrides = assumption_overrides or {}
    resolved_tbds = (
        op_unresolved_tbds
        if op_unresolved_tbds is not None
        else _effective_unresolved_tbds(op, om, run_mode, overrides, None)
    )
    all_op_tbds = resolve_operator_tbd_item_ids(op, om)
    is_dve = op.engine_hint == EngineType.DVE or ("TBD-DVE-SPEC" in all_op_tbds)
    dve_overridden = (
        is_dve
        and run_mode == RunMode.SCENARIO
        and "dve_peak_macs_per_cycle" in overrides
        and overrides["dve_peak_macs_per_cycle"] is not None
    )
    bq_overridden = (
        "TBD-W4A16-G128-BLOCK-QUANT" in all_op_tbds
        and run_mode == RunMode.SCENARIO
        and "w4a16_g128_block_quant_restriction" in overrides
        and overrides["w4a16_g128_block_quant_restriction"] is not None
    )

    mac_core_tae = float(hw.theoretical_peak.core_tae_peak_macs(op.quant_format))
    if _mac_core_override is not None:
        mac_core = float(_mac_core_override)
    elif dve_overridden:
        mac_core = float(overrides["dve_peak_macs_per_cycle"])  # type: ignore[arg-type]
    elif is_dve:
        mac_core = float(cfg.dve_peak_macs_per_cycle)  # conservative lower throughput bound 512 MAC/cycle
    else:
        mac_core = mac_core_tae

    ddr_bw_eff = hw.active_ddr_bw_eff
    eta_l1 = 1.0 if (mapping.ideal_overhead_ref or not mapping.enable_l1_efficiency) else hw.active_eta_l1
    l1_bw_eff = eta_l1 * float(cfg.l1_bw_bytes)

    if mapping.mdma_bw_override is not None:
        mdma_bw_per_slice = float(mapping.mdma_bw_override)
    elif mapping.ideal_overhead_ref:
        mdma_bw_per_slice = float(cfg.l1_bw_bytes) / float(slices)
    else:
        mdma_bw_per_slice = float(cfg.effective_mdma_l0_write_bw)

    enable_ddr_lat = (not mapping.ideal_overhead_ref) and mapping.enable_ddr_latency
    enable_desc = (not mapping.ideal_overhead_ref) and mapping.enable_descriptor_overhead
    enable_startup = (not mapping.ideal_overhead_ref) and mapping.enable_op_startup_teardown

    b_req = om.ddr_req_bytes or hw.tier_b_assumptions.ddr_req_bytes_default
    n_out = om.ddr_n_outstanding or hw.active_ddr_n_outstanding
    l_ddr = hw.active_ddr_latency_cycles

    b_a = op.act_bytes_per_elem
    b_w = op.quant_format.weight_bytes_per_param
    b_o = op.out_bytes_per_elem

    s_total = op.m_tokens
    k_total = op.k_dim
    n_total = op.n_dim

    # Clamped tile dimensions
    s_tile = min(s_total, om.s_tile) if om.s_tile is not None else s_total
    k_tile = min(k_total, om.k_tile) if om.k_tile is not None else k_total
    n1_cfg = min(n_total, om.l1_tile_n)
    n0_cfg = min(n1_cfg, om.l0_tile_n)

    s_passes = math.ceil(s_total / s_tile)
    k_passes = math.ceil(k_total / k_tile)
    l1_tiles = math.ceil(n_total / n1_cfg)
    l1_widths = [min(n1_cfg, n_total - i * n1_cfg) for i in range(l1_tiles)]

    # Per-tile descriptor overhead (TAE 1236 B fetched over L1/HSU)
    t_desc_per_subtile = (
        float(cfg.tae_description_size_bytes) / float(cfg.slice_link_bw_bytes)
        if enable_desc
        else 0.0
    )
    startup = hw.active_dve_startup_cycles if is_dve else hw.active_tae_startup_cycles
    t_op_startup = startup if enable_startup else 0.0
    t_op_teardown = float(hw.tier_b_assumptions.tae_op_teardown_cycles) if enable_startup else 0.0
    t_k_split_drain = float(hw.tae_efficiency.k_split_drain_cycles) if k_passes > 1 else 0.0

    # Accumulators across S-passes and K-passes
    total_useful_macs = s_total * k_total * n_total
    total_padded_macs = 0
    total_t_pro = 0.0
    total_t_steady = 0.0
    total_t_steady_no_desc = 0.0
    total_t_steady_no_lat_no_desc = 0.0
    total_t_epi = 0.0
    total_t_epi_no_lat = 0.0
    total_t_pro_no_lat = 0.0
    total_desc_cycles = 0.0
    total_k_split_cycles = 0.0
    total_ddr_rd = 0.0
    total_ddr_wr = 0.0
    total_l1_rd_act = 0.0
    total_l1_rd_wgt = 0.0
    total_l1_rd_out = 0.0
    total_l1_wr_act = 0.0
    total_l1_wr_wgt = 0.0
    total_l1_wr_out = 0.0
    total_l0_mdma_act = 0.0
    total_l0_mdma_wgt = 0.0
    min_ddr_sust_bw = ddr_bw_eff
    first_l1_margin = math.inf
    first_l0_margin = math.inf

    act_from_ddr = input_residency == ResidencyState.MATERIALIZED_DDR
    out_to_ddr = output_residency == ResidencyState.MATERIALIZED_DDR

    for sp in range(s_passes):
        s_cur = min(s_tile, s_total - sp * s_tile)
        per_slice_tokens = math.ceil(s_cur / slices)
        s_padded = math.ceil(per_slice_tokens / row_alignment_per_slice) * row_alignment_per_slice * slices

        for kp in range(k_passes):
            k_cur = min(k_tile, k_total - kp * k_tile)
            total_padded_macs += s_padded * k_cur * n_total
            is_last_k_pass = kp == k_passes - 1

            act_bytes_pass = float(s_cur * k_cur) * b_a
            per_slice_act_bytes = float(per_slice_tokens * k_cur) * b_a
            first_n1 = l1_widths[0]
            first_n0 = min(first_n1, n0_cfg)
            wgt0_ddr_bytes = float(k_cur * first_n1) * b_w
            wgt00_l0_bytes = float(k_cur * first_n0) * b_w

            # Prologue: Act_0 + Wgt_0 from DDR, Act_0 + Wgt_{0,0} L1->L0
            pro_act_ddr = act_bytes_pass if act_from_ddr else 0.0
            pro_ddr_bytes = pro_act_ddr + wgt0_ddr_bytes
            cold_reason = op.cold_fetch_reason if (sp == 0 and kp == 0) else ColdFetchReason.NONE
            pro_ddr_res = compute_littles_law_ddr_cycles(
                b_tile_ddr=pro_ddr_bytes,
                bw_ddr_eff=ddr_bw_eff,
                l_ddr=l_ddr,
                b_req=b_req,
                n_outstanding=n_out,
                cold_fetch_reason=cold_reason,
                enable_latency=enable_ddr_lat,
            )
            min_ddr_sust_bw = min(min_ddr_sust_bw, pro_ddr_res.bw_ddr_sustained)
            t_pro_ddr = pro_ddr_res.t_ddr_bus_cycles
            t_pro_ddr_nolat = pro_ddr_bytes / ddr_bw_eff if pro_ddr_bytes > 0 else 0.0

            l1_wgt_fanout = 1 if om.mdma_broadcast else slices
            t_act_l0 = per_slice_act_bytes / mdma_bw_per_slice
            t_wgt00_l0 = (wgt00_l0_bytes * l1_wgt_fanout) / mdma_bw_per_slice
            t_pro_l1_l0 = max(t_act_l0, t_wgt00_l0) if om.overlap_pro_act_wgt else t_act_l0 + t_wgt00_l0

            total_t_pro += t_pro_ddr + t_pro_l1_l0
            total_t_pro_no_lat += t_pro_ddr_nolat + t_pro_l1_l0

            total_ddr_rd += pro_ddr_bytes
            total_l1_wr_act += pro_act_ddr
            total_l1_wr_wgt += wgt0_ddr_bytes
            total_l1_rd_act += act_bytes_pass
            total_l1_rd_wgt += wgt00_l0_bytes * l1_wgt_fanout
            total_l0_mdma_act += per_slice_act_bytes
            total_l0_mdma_wgt += wgt00_l0_bytes

            # Steady-state L1 outer tiles & L0 inner subtiles
            for i, w_n1 in enumerate(l1_widths):
                l0_tiles = math.ceil(w_n1 / n0_cfg)
                l0_widths = [min(n0_cfg, w_n1 - j * n0_cfg) for j in range(l0_tiles)]

                t_comp_l0 = 0.0
                t_comp_l0_nodesc = 0.0
                b_mdma_rd_tile = 0.0
                b_odma_wr_tile = 0.0

                for j, w_n0 in enumerate(l0_widths):
                    t_tae_sub = float(s_padded * k_cur * w_n0) / mac_core
                    is_last_global = (i == l1_tiles - 1) and (j == l0_tiles - 1)

                    if not is_last_global:
                        next_n0 = l0_widths[j + 1] if j + 1 < l0_tiles else min(l1_widths[i + 1], n0_cfg)
                        wgt_next_bytes = float(k_cur * next_n0) * b_w
                        t_mdma_sub = (wgt_next_bytes * l1_wgt_fanout) / mdma_bw_per_slice
                        b_mdma_rd_tile += wgt_next_bytes
                        total_l0_mdma_wgt += wgt_next_bytes
                    else:
                        t_mdma_sub = 0.0

                    # Shadow PSUM drain of previous subtile on final K-pass (global first subtile has no drain)
                    if is_last_k_pass and not (i == 0 and j == 0):
                        if j > 0:
                            prev_n0 = l0_widths[j - 1]
                        else:
                            prev_n0 = (l1_widths[i - 1] % n0_cfg) or min(l1_widths[i - 1], n0_cfg)
                        out_prev_bytes = float(s_cur * prev_n0) * b_o
                        b_odma_wr_tile += out_prev_bytes
                        if om.online_fifo_fusion.enabled:
                            t_drain_sub = out_prev_bytes / hw.active_online_fifo_bw
                        else:
                            t_drain_sub = 0.0  # shadowed into L1 write bus
                    else:
                        t_drain_sub = 0.0

                    if i == 0 and j == 0 and sp == 0 and kp == 0 and t_mdma_sub > 0:
                        first_l0_margin = t_tae_sub / t_mdma_sub

                    sub_base = max(t_tae_sub, t_mdma_sub, t_drain_sub)
                    t_comp_l0_nodesc += sub_base
                    t_comp_l0 += sub_base + t_desc_per_subtile
                    total_desc_cycles += t_desc_per_subtile

                # Outer L1 tile concurrent shared DDR & L1 traffic
                b_ddr_rd_next = float(k_cur * l1_widths[i + 1]) * b_w if i + 1 < l1_tiles else 0.0
                b_ddr_wr_prev = (
                    float(s_cur * l1_widths[i - 1]) * b_o
                    if (i > 0 and out_to_ddr and is_last_k_pass)
                    else 0.0
                )
                b_tile_ddr = b_ddr_rd_next + b_ddr_wr_prev
                b_mdma_l1_rd_tile = b_mdma_rd_tile * l1_wgt_fanout
                b_tile_l1 = (b_ddr_rd_next + b_mdma_l1_rd_tile + b_ddr_wr_prev
                             + (0.0 if om.online_fifo_fusion.enabled else b_odma_wr_tile))

                total_ddr_rd += b_ddr_rd_next
                total_ddr_wr += b_ddr_wr_prev
                total_l1_wr_wgt += b_ddr_rd_next
                total_l1_wr_out += b_odma_wr_tile
                total_l1_rd_wgt += b_mdma_l1_rd_tile
                total_l1_rd_out += b_ddr_wr_prev

                # Steady prefetch is streaming -> dependent_cold_fetch = False unless indirect deref
                steady_cold = (
                    ColdFetchReason.INDIRECT_DEREF_COLD_FETCH
                    if op.cold_fetch_reason == ColdFetchReason.INDIRECT_DEREF_COLD_FETCH
                    else ColdFetchReason.NONE
                )
                ddr_tile_res = compute_littles_law_ddr_cycles(
                    b_tile_ddr=b_tile_ddr,
                    bw_ddr_eff=ddr_bw_eff,
                    l_ddr=l_ddr,
                    b_req=b_req,
                    n_outstanding=n_out,
                    cold_fetch_reason=steady_cold,
                    enable_latency=enable_ddr_lat,
                )
                min_ddr_sust_bw = min(min_ddr_sust_bw, ddr_tile_res.bw_ddr_sustained)

                t_l1_bus = b_tile_l1 / l1_bw_eff if l1_bw_eff > 0 else 0.0
                t_ddr_bus = ddr_tile_res.t_ddr_bus_cycles
                t_ddr_bus_nolat = b_tile_ddr / ddr_bw_eff if b_tile_ddr > 0 else 0.0

                if i == 1 and sp == 0 and kp == 0 and t_ddr_bus_nolat > 0:
                    first_l1_margin = t_comp_l0_nodesc / t_ddr_bus_nolat
                elif i == 0 and l1_tiles == 1 and sp == 0 and kp == 0:
                    first_l1_margin = math.inf

                t_l1_steady = max(t_comp_l0, t_l1_bus, t_ddr_bus)
                t_l1_steady_nodesc = max(t_comp_l0_nodesc, t_l1_bus, t_ddr_bus)
                t_l1_steady_nolat = max(t_comp_l0_nodesc, t_l1_bus, t_ddr_bus_nolat)

                total_t_steady += t_l1_steady
                total_t_steady_no_desc += t_l1_steady_nodesc
                total_t_steady_no_lat_no_desc += t_l1_steady_nolat

            # K-split drain boundary between K-passes
            if kp + 1 < k_passes:
                total_k_split_cycles += t_k_split_drain

            # Epilogue on final K-pass: T_drain(Out_last_sub) + T_DDR(Out_last_L1)
            if is_last_k_pass:
                last_sub_n0 = (l1_widths[-1] % n0_cfg) or min(l1_widths[-1], n0_cfg)
                last_sub_out_bytes = float(s_cur * last_sub_n0) * b_o
                total_l1_wr_out += last_sub_out_bytes

                if om.online_fifo_fusion.enabled:
                    t_drain_last = last_sub_out_bytes / hw.active_online_fifo_bw
                elif not mapping.ideal_overhead_ref:
                    t_drain_last = last_sub_out_bytes / l1_bw_eff if l1_bw_eff > 0 else 0.0
                else:
                    t_drain_last = 0.0
                total_t_epi += t_drain_last
                total_t_epi_no_lat += t_drain_last

                if out_to_ddr:
                    last_out_bytes = float(s_cur * l1_widths[-1]) * b_o
                    epi_ddr_res = compute_littles_law_ddr_cycles(
                        b_tile_ddr=last_out_bytes,
                        bw_ddr_eff=ddr_bw_eff,
                        l_ddr=l_ddr,
                        b_req=b_req,
                        n_outstanding=n_out,
                        cold_fetch_reason=ColdFetchReason.NONE,
                        enable_latency=enable_ddr_lat,
                    )
                    min_ddr_sust_bw = min(min_ddr_sust_bw, epi_ddr_res.bw_ddr_sustained)
                    total_t_epi += epi_ddr_res.t_ddr_bus_cycles
                    total_t_epi_no_lat += last_out_bytes / ddr_bw_eff
                    total_ddr_wr += last_out_bytes
                    total_l1_rd_out += last_out_bytes

    if om.online_fifo_fusion.enabled:
        total_l1_wr_out = 0.0
    total_l1_rd = total_l1_rd_act + total_l1_rd_wgt + total_l1_rd_out
    total_l1_wr = total_l1_wr_act + total_l1_wr_wgt + total_l1_wr_out
    total_l0_mdma = total_l0_mdma_act + total_l0_mdma_wgt

    # Per-op startup + teardown counted ONCE per operator (Section 4.3)
    total_t_pro += t_op_startup
    total_t_epi += t_op_teardown
    total_t_steady += total_k_split_cycles

    t_useful = float(total_useful_macs) / mac_core
    t_executed = float(total_padded_macs) / mac_core
    t_total = total_t_pro + total_t_steady + total_t_epi
    t_unhidden = max(0.0, t_total - t_executed)

    # Guard physical lower bound on single-op window
    ddr_total_bytes = total_ddr_rd + total_ddr_wr
    l1_total_bytes = total_l1_rd + total_l1_wr
    peak = hw.theoretical_peak
    t_overlap_lb = max(
        t_useful,
        ddr_total_bytes / peak.ddr_bw_bytes_per_cycle,
        l1_total_bytes / peak.l1_bw_bytes_per_cycle,
        total_l0_mdma / peak.l0_write_bw_bytes_per_slice,
    )

    # Monotonic waterfall checkpoints for this operator
    wf_t1 = t_useful
    wf_t2 = max(wf_t1, t_executed)
    wf_t3 = max(wf_t2, total_t_steady_no_lat_no_desc + total_k_split_cycles)
    wf_t4 = max(
        wf_t3,
        (total_t_pro - t_op_startup) + total_t_steady_no_desc + total_k_split_cycles + (total_t_epi - t_op_teardown),
    )
    wf_t5 = max(wf_t4, t_total)
    # Clamp wf_t3 and wf_t4 strictly <= t_total for exact 100% monotonic waterfall
    wf_t3 = min(wf_t3, wf_t5)
    wf_t4 = min(wf_t4, wf_t5)

    eta_eff_eng = float(total_useful_macs) / (t_total * mac_core) if t_total > 0 else 0.0
    eta_exec_eng = float(total_padded_macs) / (t_total * mac_core) if t_total > 0 else 0.0
    eta_shape = (eta_eff_eng / eta_exec_eng) if eta_exec_eng > 0 else None
    eta_eff_tae = float(total_useful_macs) / (t_total * mac_core_tae) if t_total > 0 else 0.0
    eta_exec_tae = float(total_padded_macs) / (t_total * mac_core_tae) if t_total > 0 else 0.0

    dual_util = DualMacUtilization(
        is_mac_op=True,
        eta_eff_engine=eta_eff_eng,
        eta_exec_engine=eta_exec_eng,
        eta_shape=eta_shape,
        eta_eff_core_tae=eta_eff_tae,
        eta_exec_core_tae=eta_exec_tae,
        useful_macs=total_useful_macs,
        executed_padded_macs=total_padded_macs,
        engine_peak_macs_per_cycle=mac_core,
        core_tae_peak_macs_per_cycle=mac_core_tae,
    )

    s_hide_ddr = compute_s_hiding_line_ddr(
        k_dim=k_total, b_w=b_w, b_o=b_o, bw_ddr_eff=ddr_bw_eff, mac_core=mac_core, num_slices=slices
    )
    s_hide_l0 = compute_s_hiding_line_l0(b_w=b_w, mdma_bw_per_slice=mdma_bw_per_slice, mac_core=mac_core)

    # Determine primary bottleneck cleanly
    if (wf_t3 - wf_t2) > max(wf_t4 - wf_t3, wf_t2 - wf_t1, wf_t5 - wf_t4) and (wf_t3 - wf_t2) > 0.05 * t_total:
        bottleneck = (
            BottleneckLabel.STEADY_DDR_WEIGHT
            if (ddr_total_bytes / ddr_bw_eff >= l1_total_bytes / l1_bw_eff)
            else BottleneckLabel.STEADY_L1L0
        )
    elif (wf_t2 - wf_t1) > max(wf_t4 - wf_t3, wf_t3 - wf_t2) and (wf_t2 - wf_t1) > 0.05 * t_total:
        bottleneck = BottleneckLabel.LOAD_IMBALANCE_ALIGNMENT
    elif (wf_t5 - wf_t4) > max(wf_t4 - wf_t3, wf_t3 - wf_t2) and (wf_t5 - wf_t4) > 0.05 * t_total:
        bottleneck = BottleneckLabel.HSU_LAUNCH_SYNC
    elif (wf_t4 - wf_t3) > 0.15 * t_total:
        bottleneck = BottleneckLabel.PIPELINE_BOUNDARY
    else:
        bottleneck = BottleneckLabel.COMPUTE_TENSOR

    logical_act = float(s_total * k_total) * b_a
    logical_wgt_raw = float(k_total * n_total) * op.quant_format.raw_weight_bytes_per_param
    logical_scale = float(k_total * n_total) * op.quant_format.scale_bytes_per_param
    logical_out = float(s_total * n_total) * b_o
    wgt_reload_ddr = max(0.0, (s_passes - 1) * float(k_total * n_total) * b_w)
    act_fused_elim = 0.0 if act_from_ddr else logical_act
    out_fused_elim = 0.0 if out_to_ddr else logical_out

    l0_act_total = logical_act
    l0_wgt_total = total_l0_mdma_wgt * slices

    ledger = ThreeLevelTrafficLedger(
        l1_logical_bytes={
            "Act": logical_act,
            "Wgt": logical_wgt_raw,
            "Out": logical_out,
            "KV": 0.0,
            "Scale": logical_scale,
        },
        l3_phys_mem_rd_bytes={
            "DDR": {
                "Act": logical_act if act_from_ddr else 0.0,
                "Wgt": float(s_passes * k_total * n_total) * b_w,
                "Out": 0.0,
            },
            "L1": {"Act": total_l1_rd_act, "Wgt": total_l1_rd_wgt, "Out": total_l1_rd_out},
            "L0": {"Act": l0_act_total, "Wgt": l0_wgt_total, "Out": 0.0},
        },
        l3_phys_mem_wr_bytes={
            "DDR": {"Act": 0.0, "Wgt": 0.0, "Out": total_ddr_wr},
            "L1": {"Act": total_l1_wr_act, "Wgt": total_l1_wr_wgt, "Out": total_l1_wr_out},
            "L0": {"Act": l0_act_total, "Wgt": l0_wgt_total, "Out": 0.0},
        },
        l3_reconciliation_terms={
            "DDR": {
                "fused_elim": act_fused_elim + out_fused_elim,
                "cache_hit": 0.0,
                "reload": wgt_reload_ddr,
                "pad_align": 0.0,
                "quant_meta": logical_scale,
            }
        },
        l4_link_bytes={
            "DDR": ddr_total_bytes,
            "L1": l1_total_bytes,
            "L1_to_L0": l0_act_total + l0_wgt_total,
            "Online_FIFO": logical_out if om.online_fifo_fusion.enabled else 0.0,
        },
    )

    # Unresolved TBD interval bounds (driven exclusively by Planning/SSOT resolved_tbds)
    t_interval: IntervalBound | None = None
    dve_unresolved = "TBD-DVE-SPEC" in resolved_tbds
    bq_unresolved = "TBD-W4A16-G128-BLOCK-QUANT" in resolved_tbds
    if (dve_unresolved or bq_unresolved) and not _suppress_interval and _mac_core_override is None:
        candidate_totals = [t_total]
        interval_params: list[str] = []
        if dve_unresolved:
            interval_params.append("dve_peak_macs_per_cycle")
            opt_res, _, _ = _solve_linear_physics_strict(
                op,
                om,
                hw,
                mapping,
                EvidenceRegistry(),
                run_mode=run_mode,
                assumption_overrides=assumption_overrides,
                input_residency=input_residency,
                output_residency=output_residency,
                is_external_input=is_external_input,
                is_external_output=is_external_output,
                op_unresolved_tbds=resolved_tbds,
                _mac_core_override=576.0,
                _suppress_interval=True,
                row_alignment_per_slice=row_alignment_per_slice,
            )
            candidate_totals.append(opt_res.t_total)
        if bq_unresolved:
            interval_params.append("w4a16_g128_block_quant_restriction")
            # Compare unrestricted (broadcast enabled) vs restricted (unicast L1->L0 fallback)
            alt_om = replace(
                om,
                mdma_broadcast=False,
                tiny_mode_enabled=False,
                mdma_bwp_en=False,
            )
            restricted_res, _, _ = _solve_linear_physics_strict(
                op,
                alt_om,
                hw,
                mapping,
                EvidenceRegistry(),
                run_mode=run_mode,
                assumption_overrides=assumption_overrides,
                input_residency=input_residency,
                output_residency=output_residency,
                is_external_input=is_external_input,
                is_external_output=is_external_output,
                op_unresolved_tbds=resolved_tbds,
                _suppress_interval=True,
                row_alignment_per_slice=row_alignment_per_slice,
            )
            candidate_totals.append(restricted_res.t_total)
        t_interval = IntervalBound(
            low=min(candidate_totals),
            high=max(candidate_totals),
            nominal=t_total,
            unit="cycles",
            parameter=",".join(interval_params),
        )

    cov = (
        CoverageTag.REF_ALIGNED_ONLY
        if mapping.ideal_overhead_ref
        else CoverageTag.EXTRAPOLATED
        if hw.measured_effective.calibration_version is None
        else hw.measured_effective.coverage_tag
    )
    ev_type_tot = (
        EvidenceType.TBD
        if t_interval is not None
        else (EvidenceType.ASSUMED if (dve_overridden or bq_overridden) else EvidenceType.ANALYTICAL_DERIVATION)
    )
    ev_tot = registry.register(
        namespace=op.op_id,
        metric_name="total_cycles",
        value=t_total,
        unit="cycles",
        evidence_type=ev_type_tot,
        source="tile_pipeline:physics-strict",
        formula="T_pro + sum_i T_L1_steady(i) + T_epi",
        coverage_tag=cov,
        interval=t_interval,
    )
    ev_tae = registry.register(
        namespace=op.op_id,
        metric_name="tae_useful_cycles",
        value=t_useful,
        unit="cycles",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:physics-strict",
        coverage_tag=cov,
    )
    ev_util = registry.register(
        namespace=op.op_id,
        metric_name="eta_eff_pct",
        value=eta_eff_eng * 100.0,
        unit="%",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:physics-strict",
        coverage_tag=cov,
    )
    ev_exec = registry.register(
        namespace=op.op_id,
        metric_name="eta_exec_pct",
        value=eta_exec_eng * 100.0,
        unit="%",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:physics-strict",
        coverage_tag=cov,
    )
    ev_bw = registry.register(
        namespace=op.op_id,
        metric_name="ddr_avg_bw",
        value=ddr_total_bytes / t_total if t_total > 0 else 0.0,
        unit="B/c",
        evidence_type=EvidenceType.ANALYTICAL_DERIVATION,
        source="tile_pipeline:physics-strict",
        coverage_tag=cov,
    )

    op_res = OperatorResult(
        op_id=op.op_id,
        op_type=op.op_type,
        engine=op.engine_hint.value,
        solver_mode=SolverMode.PHYSICS_STRICT,
        is_mac_op=True,
        t_useful_compute=t_useful,
        t_tae_executed=t_executed,
        t_prologue=total_t_pro,
        t_steady=total_t_steady,
        t_epilogue=total_t_epi,
        t_unhidden=t_unhidden,
        t_total=t_total,
        t_overlap_lb=t_overlap_lb,
        ddr_read_bytes=total_ddr_rd,
        ddr_write_bytes=total_ddr_wr,
        ddr_total_bytes=ddr_total_bytes,
        ddr_avg_bw=ddr_total_bytes / t_total if t_total > 0 else 0.0,
        ddr_sustained_bw=min_ddr_sust_bw,
        l1_steady_margin=first_l1_margin,
        l0_steady_margin=first_l0_margin,
        s_hiding_line_ddr=s_hide_ddr.s_min_exact,
        s_hiding_line_l0=s_hide_l0,
        dual_mac_util=dual_util,
        capacity_budgets=_build_capacity_budgets(op, om, hw),
        traffic_ledger=ledger,
        primary_bottleneck=bottleneck,
        coverage_tag=cov,
        t_total_interval=t_interval,
        evidence_ids={
            "total_cycles": ev_tot.evidence_id,
            "tae_useful_cycles": ev_tae.evidence_id,
            "eta_eff_pct": ev_util.evidence_id,
            "eta_exec_pct": ev_exec.evidence_id,
            "ddr_avg_bw": ev_bw.evidence_id,
        },
    )

    # Mapping-independent mandatory external DDR traffic (external graph inputs + unique weights + external outputs)
    mandatory_ddr = (
        (logical_act if is_external_input else 0.0)
        + float(k_total * n_total) * b_w
        + (logical_out if is_external_output else 0.0)
    )
    res_work = {
        "compute_cycles": t_useful,
        "ddr_bytes": ddr_total_bytes,
        "l1_bytes": l1_total_bytes,
        "l0_mdma_bytes": total_l0_mdma,
        "mandatory_ddr_bytes": mandatory_ddr,
    }
    wf_parts = {
        "t1": wf_t1,
        "t2": wf_t2,
        "t3": wf_t3,
        "t4": wf_t4,
        "t5": wf_t5,
        "t6": wf_t5,
    }
    return op_res, res_work, wf_parts


def _solve_non_mac_op(
    op: OperatorNode,
    om: OperatorMapping,
    hw: HardwarePerformanceIR,
    run_mode: RunMode,
    assumption_overrides: dict[str, object],
    registry: EvidenceRegistry,
    *,
    input_residency: ResidencyState,
    output_residency: ResidencyState,
    is_external_input: bool = True,
    is_external_output: bool = True,
    op_unresolved_tbds: frozenset[str] | None = None,
    input_edges: tuple[TensorEdge, ...] = (),
    output_edges: tuple[TensorEdge, ...] = (),
    workload: WorkloadIR | None = None,
    enable_startup: bool = True,
) -> tuple[OperatorResult, dict[str, float], dict[str, float]]:
    """Solve pure non-MAC operator (VAE / TRANS / RVV), emitting N/A MAC util & official TBD intervals."""
    cfg = hw.configured_spec
    elems = float(op.vector_elements or (op.m_tokens * op.n_dim))
    is_view = op.op_type in {"split_view", "last_token_view"}
    in_bytes = elems * op.act_bytes_per_elem
    out_bytes = elems * op.out_bytes_per_elem

    ddr_rd = in_bytes if input_residency == ResidencyState.MATERIALIZED_DDR else 0.0
    ddr_wr = out_bytes if output_residency == ResidencyState.MATERIALIZED_DDR else 0.0
    if input_edges:
        in_bytes = sum(edge.logical_bytes for edge in input_edges)
        ddr_rd = sum(edge.logical_bytes for edge in input_edges
                     if edge.residency_state == ResidencyState.MATERIALIZED_DDR)
    if output_edges:
        # Each output tensor is written once even when several consumers read it.
        tensors = {}
        for edge in output_edges:
            tensors.setdefault(edge.tensor_id, []).append(edge)
        out_bytes = sum(max(edge.logical_bytes for edge in group) for group in tensors.values())
        ddr_wr = sum(max(edge.logical_bytes for edge in group) for group in tensors.values()
                     if any(edge.residency_state == ResidencyState.MATERIALIZED_DDR for edge in group))
    attention_macs = 0
    matrix_cycles = 0.0
    historical_kv = 0
    reduction_bytes = 0
    if op.op_type in {"causal_flash_attention", "split_kv_attention",
                      "attention_sigmoid_gate"}:
        if workload is None:
            raise ValueError("Attention requires workload sequence and KV context")
        # QK and AV, with the causal diagonal included for prefill. The graph
        # width is Hq*dh. Historical K/V has two KV heads of width 128.
        pairs = (workload.seq_len * (workload.seq_len + 1) // 2
                 if op.op_type in {"causal_flash_attention", "attention_sigmoid_gate"} and not workload.kv_len
                 else workload.kv_len + 1)
        attention_macs = workload.batch_size * 2 * op.n_dim * pairs
        historical_kv = workload.batch_size * workload.kv_len * 2 * 2 * 128 * 2
        in_bytes += historical_kv
        ddr_rd += historical_kv
        if op.op_type == "split_kv_attention" or (op.op_type == "attention_sigmoid_gate" and workload.kv_len):
            # FP32 partial output and two LSE statistics per query head.
            reduction_bytes = workload.batch_size * (op.n_dim // 128) * 130 * 4 * cfg.num_slices
    if is_view:
        # Views carry dependency metadata and alias the source allocation.
        # Consumers account for their actual reads.
        elems = in_bytes = out_bytes = ddr_rd = ddr_wr = 0.0
    if op.op_type == "embedding":
        # Only selected vocabulary rows are fetched. The complete table remains
        # in parameter scope without becoming per-request memory traffic.
        in_bytes = op.m_tokens * op.n_dim * op.quant_format.weight_bytes_per_param
        ddr_rd = in_bytes
    norm_weights = ((op.param_count if op.param_count is not None else op.n_dim) * op.quant_format.weight_bytes_per_param
                    if op.op_type in {"rmsnorm", "residual_add_rmsnorm"} else 0.0)
    # A broadcast bias is a model parameter and its read is external DDR traffic.
    # Keep the additional vector separate from the activation and output ledgers.
    pointwise_weights = (op.param_count * op.quant_format.weight_bytes_per_param
                         if op.op_type == "add" and op.param_count is not None else 0.0)
    non_mac_weights = norm_weights + pointwise_weights
    kv_write = 0.0
    if op.op_type in {"kv_append", "rope_kv_append"}:
        # Frozen MiniCPM5 has two KV heads of width 128, K and V, in BF16.
        kv_write = op.m_tokens * 2 * 2 * 128 * 2
    # Materialization already writes the current KV (or the combined QKV tensor).
    extra_kv_write = max(0.0, kv_write - ddr_wr)
    ddr_wr += extra_kv_write
    out_bytes += extra_kv_write
    ddr_rd += non_mac_weights
    ddr_tot = ddr_rd + ddr_wr

    resolved_tbds = (
        op_unresolved_tbds
        if op_unresolved_tbds is not None
        else _effective_unresolved_tbds(op, om, run_mode, assumption_overrides, None)
    )

    t_ddr = ddr_tot / hw.active_ddr_bw_eff if ddr_tot > 0 else 0.0
    fifo_input = (sum(edge.logical_bytes for edge in input_edges
                      if edge.residency_state == ResidencyState.FUSED_ONLINE_FIFO)
                  if input_edges else
                  (in_bytes if input_residency == ResidencyState.FUSED_ONLINE_FIFO else 0.0))
    l1_input = in_bytes - fifo_input
    t_l1 = (l1_input + non_mac_weights + out_bytes + ddr_rd + ddr_wr + 2 * reduction_bytes) / (hw.active_eta_l1 * cfg.l1_bw_bytes)

    t_interval: IntervalBound | None = None
    interval_param: str | None = None
    t_low_comp: float | None = None
    t_high_comp: float | None = None

    if op.engine_hint == EngineType.VAE:
        slices = cfg.num_slices
        # Nonlinear transcendental ops (silu/sigmoid/rmsnorm/rope) take ~4 vector instructions per element
        vector_instructions = {
            "silu": 4.0, "sigmoid": 4.0, "rmsnorm": 4.0,
            "rope": 4.0, "softmax": 4.0,
            "swiglu": 5.0, "packed_swiglu": 5.0,
            "sigmoid_mul": 5.0, "residual_add_rmsnorm": 5.0,
            "sigmoid_bias": 5.0, "gather_normalize_scale": 7.0,
        }
        ops_per_elem = vector_instructions.get(op.op_type, 1.0)
        vec_ops = elems * ops_per_elem
        if op.op_type == "rope_kv_append":
            # Only Q and K are rotated. V is copied into the append buffer.
            vec_ops = op.m_tokens * ((op.n_dim - 256) * 4 + 256)
        if attention_macs:
            # Softmax works on Hq scores for every query/key pair.
            vec_ops = workload.batch_size * (op.n_dim // 128) * pairs * 4
            if op.op_type == "attention_sigmoid_gate":
                vec_ops += elems * 5
        if (
            run_mode == RunMode.SCENARIO
            and "vae_elem_per_cycle_per_slice" in assumption_overrides
            and assumption_overrides["vae_elem_per_cycle_per_slice"] is not None
        ):
            rate = float(assumption_overrides["vae_elem_per_cycle_per_slice"]) * slices  # type: ignore[arg-type]
            t_comp = vec_ops / rate
        else:
            t_low_comp = vec_ops / (64.0 * slices)
            t_high_comp = vec_ops / (32.0 * slices)
            t_comp = t_high_comp
            if "TBD-VAE-SPEC" in resolved_tbds:
                interval_param = "vae_elem_per_cycle_per_slice"
        bottleneck = BottleneckLabel.COMPUTE_VECTOR_SFU
        peak_rate = 64.0 * slices
    elif op.engine_hint == EngineType.TRANS:
        if (
            run_mode == RunMode.SCENARIO
            and "trans_l1_bw_bytes" in assumption_overrides
            and assumption_overrides["trans_l1_bw_bytes"] is not None
        ):
            bw = float(assumption_overrides["trans_l1_bw_bytes"])  # type: ignore[arg-type]
            t_comp = (in_bytes + out_bytes) / bw
        else:
            t_low_comp = (in_bytes + out_bytes) / 128.0
            t_high_comp = (in_bytes + out_bytes) / 32.0
            t_comp = t_high_comp
            if "TBD-TRANS-BW" in resolved_tbds:
                interval_param = "trans_l1_bw_bytes"
        bottleneck = BottleneckLabel.DISPATCH_LAYOUT_OVERHEAD
        peak_rate = 128.0
    elif op.engine_hint in {EngineType.LDMA0, EngineType.LDMA1}:
        t_comp = 0.0
        peak_rate = 1.0
        bottleneck = BottleneckLabel.STEADY_DDR_WEIGHT
    else:
        # RVV fallback
        if (
            run_mode == RunMode.SCENARIO
            and "rvv_fallback_cycles" in assumption_overrides
            and assumption_overrides["rvv_fallback_cycles"] is not None
        ):
            value = assumption_overrides["rvv_fallback_cycles"]
            t_comp = 0.0 if value == "parametric_excluded" else float(value)  # type: ignore[arg-type]
        else:
            t_low_comp, t_high_comp = 256.0, 4096.0
            t_comp = t_high_comp
            if "TBD-RVV-ABI" in resolved_tbds:
                interval_param = "rvv_fallback_cycles"
        bottleneck = BottleneckLabel.COMPUTE_VECTOR_SFU
        peak_rate = 1.0

    matrix_peak = float(hw.theoretical_peak.core_tae_peak_macs(QuantFormat.W16A16))
    if attention_macs:
        # Attention's matrix work uses BF16 TAE throughput. The vector phase
        # remains exposed in this Level 1 serialized analytical schedule.
        matrix_cycles = attention_macs / matrix_peak
        t_comp += matrix_cycles
        if t_low_comp is not None and t_high_comp is not None:
            t_low_comp += matrix_cycles
            t_high_comp += matrix_cycles
        bottleneck = BottleneckLabel.COMPUTE_TENSOR

    t_overlap_lb = max(
        matrix_cycles,
        elems / peak_rate if op.engine_hint == EngineType.VAE else 0.0,
        ddr_tot / hw.theoretical_peak.ddr_bw_bytes_per_cycle,
        (l1_input + non_mac_weights + out_bytes + ddr_rd + ddr_wr + 2 * reduction_bytes) / hw.theoretical_peak.l1_bw_bytes_per_cycle,
    )
    startup = hw.active_vae_startup_cycles if enable_startup and op.engine_hint == EngineType.VAE and not is_view else 0.0
    t_steady = max(t_comp, t_ddr, t_l1, t_overlap_lb)
    t_total = startup + t_steady
    if interval_param is not None and t_low_comp is not None and t_high_comp is not None:
        t_interval = IntervalBound(
            low=startup + max(t_low_comp, t_ddr, t_l1, t_overlap_lb),
            high=startup + max(t_high_comp, t_ddr, t_l1, t_overlap_lb),
            nominal=t_total,
            unit="cycles",
            parameter=interval_param,
        )

    matrix_util = matrix_cycles / t_total if attention_macs else None
    dual_util = DualMacUtilization(
        is_mac_op=bool(attention_macs),
        eta_eff_engine=matrix_util,
        eta_exec_engine=matrix_util,
        eta_shape=1.0 if attention_macs else None,
        eta_eff_core_tae=matrix_util,
        eta_exec_core_tae=matrix_util,
        useful_macs=attention_macs,
        executed_padded_macs=attention_macs,
        engine_peak_macs_per_cycle=matrix_peak if attention_macs else 0.0,
        core_tae_peak_macs_per_cycle=float(hw.theoretical_peak.core_tae_peak_macs(op.quant_format)),
        vector_or_bw_util=min(1.0, (t_comp - matrix_cycles) / t_total) if t_total > 0 else 0.0,
    )

    ledger = ThreeLevelTrafficLedger(
        l1_logical_bytes={"Act": in_bytes, "Wgt": non_mac_weights, "Out": out_bytes, "KV": 0.0, "Scale": 0.0},
        l3_phys_mem_rd_bytes={
            "DDR": {"Act": ddr_rd - non_mac_weights, "Wgt": non_mac_weights, "Out": 0.0},
            "L1": {"Act": l1_input, "Wgt": non_mac_weights, "Out": ddr_wr, "Reduction": reduction_bytes},
            "L0": {"Act": 0.0, "Wgt": 0.0, "Out": 0.0},
        },
        l3_phys_mem_wr_bytes={
            "DDR": {"Act": 0.0, "Wgt": 0.0, "Out": ddr_wr},
            "L1": {"Act": ddr_rd - non_mac_weights, "Wgt": non_mac_weights, "Out": out_bytes, "Reduction": reduction_bytes},
            "L0": {"Act": 0.0, "Wgt": 0.0, "Out": 0.0},
        },
        l3_reconciliation_terms={
            "DDR": {
                "fused_elim": (in_bytes + non_mac_weights - ddr_rd) + (out_bytes - ddr_wr),
                "cache_hit": 0.0,
                "reload": 0.0,
                "pad_align": 0.0,
                "quant_meta": 0.0,
            }
        },
        l4_link_bytes={
            "DDR": ddr_tot,
            "L1": l1_input + non_mac_weights + out_bytes + ddr_rd + ddr_wr + 2 * reduction_bytes,
            "L1_to_L0": 0.0,
            "Online_FIFO": fifo_input,
        },
    )

    ev_tot = registry.register(
        namespace=op.op_id,
        metric_name="total_cycles",
        value=t_total,
        unit="cycles",
        evidence_type=EvidenceType.TBD if t_interval is not None else EvidenceType.ASSUMED,
        source=f"non_mac_solver:{op.engine_hint.value}",
        coverage_tag=CoverageTag.EXTRAPOLATED,
        interval=t_interval,
    )

    op_res = OperatorResult(
        op_id=op.op_id,
        op_type=op.op_type,
        engine=op.engine_hint.value,
        solver_mode=SolverMode.PHYSICS_STRICT,
        is_mac_op=bool(attention_macs),
        t_useful_compute=matrix_cycles,
        t_tae_executed=matrix_cycles,
        t_prologue=startup,
        t_steady=t_steady,
        t_epilogue=0.0,
        t_unhidden=t_total - matrix_cycles,
        t_total=t_total,
        t_overlap_lb=t_overlap_lb,
        ddr_read_bytes=ddr_rd,
        ddr_write_bytes=ddr_wr,
        ddr_total_bytes=ddr_tot,
        ddr_avg_bw=ddr_tot / t_total if t_total > 0 else 0.0,
        ddr_sustained_bw=hw.active_ddr_bw_eff,
        l1_steady_margin=math.inf,
        l0_steady_margin=math.inf,
        s_hiding_line_ddr=0.0,
        s_hiding_line_l0=0.0,
        dual_mac_util=dual_util,
        capacity_budgets=_build_capacity_budgets(
            op, om, hw, 2 * sum(edge.ldma_staging_tile_bytes for edge in (*input_edges, *output_edges)
                                 if edge.residency_state == ResidencyState.MATERIALIZED_DDR)
            if op.engine_hint == EngineType.TRANS else 0),
        traffic_ledger=ledger,
        primary_bottleneck=bottleneck,
        coverage_tag=CoverageTag.EXTRAPOLATED,
        t_total_interval=t_interval,
        evidence_ids={"total_cycles": ev_tot.evidence_id},
    )
    mandatory_ddr_non_mac = ((in_bytes if is_external_input else historical_kv)
                             + non_mac_weights + (out_bytes if is_external_output else kv_write))
    res_work = {
        "compute_cycles": max(elems / peak_rate if op.engine_hint == EngineType.VAE else 0.0, matrix_cycles),
        "useful_matrix_cycles": matrix_cycles,
        "ddr_bytes": ddr_tot,
        "l1_bytes": l1_input + non_mac_weights + out_bytes + ddr_rd + ddr_wr + 2 * reduction_bytes,
        "l0_mdma_bytes": 0.0,
        "mandatory_ddr_bytes": mandatory_ddr_non_mac,
    }
    wf_parts = {key: matrix_cycles for key in ("t1", "t2", "t3", "t4", "t5")}
    wf_parts["t6"] = t_total - matrix_cycles
    return op_res, res_work, wf_parts


def _solve_grouped_linear(
    op: OperatorNode, om: OperatorMapping, hw: HardwarePerformanceIR, mapping: MappingIR,
    registry: EvidenceRegistry, *, workload: WorkloadIR, run_mode: RunMode,
    assumption_overrides: dict[str, object], input_residency: ResidencyState,
    output_residency: ResidencyState, is_external_input: bool, is_external_output: bool,
    op_unresolved_tbds: frozenset[str],
) -> tuple[OperatorResult, dict[str, float], dict[str, float]]:
    """Execute each nonempty expert with its own row alignment and weights."""
    if workload.moe_spec is None:
        raise ValueError("Grouped linear requires MoESpec")
    histogram = workload.moe_spec.execution_histogram(op.op_id)
    if sum(histogram) != op.m_tokens or not any(histogram):
        raise ValueError("Grouped linear rows must equal executed expert assignments")
    solved = {}
    for rows in sorted(set(histogram) - {0}):
        expert = replace(op, op_id=f"{op.op_id}.rows_{rows}", op_type="linear",
                         m_tokens=rows, param_count=op.k_dim * op.n_dim)
        solved[rows] = _solve_linear_physics_strict(
            expert, replace(om, op_id=expert.op_id), hw, mapping, registry, run_mode=run_mode,
            row_alignment_per_slice=hw.tae_efficiency.m_align_slice,
            assumption_overrides=assumption_overrides, input_residency=input_residency,
            output_residency=output_residency, is_external_input=is_external_input,
            is_external_output=is_external_output, op_unresolved_tbds=op_unresolved_tbds,
        )
    parts = [solved[rows] for rows in histogram if rows]
    results = [part[0] for part in parts]

    def sum_maps(maps):
        keys = set().union(*(value.keys() for value in maps))
        return {key: (sum_maps([value.get(key, {}) for value in maps])
                      if isinstance(next(value[key] for value in maps if key in value), dict)
                      else sum(value.get(key, 0.0) for value in maps)) for key in sorted(keys)}

    total = sum(result.t_total for result in results)
    useful = sum(result.dual_mac_util.useful_macs for result in results)
    padded = sum(result.dual_mac_util.executed_padded_macs for result in results)
    util = results[0].dual_mac_util
    peak = util.engine_peak_macs_per_cycle
    core_peak = util.core_tae_peak_macs_per_cycle
    util = replace(util, useful_macs=useful, executed_padded_macs=padded,
                   eta_eff_engine=useful / peak / total, eta_exec_engine=padded / peak / total,
                   eta_shape=useful / padded, eta_eff_core_tae=useful / core_peak / total,
                   eta_exec_core_tae=padded / core_peak / total)
    ledger = ThreeLevelTrafficLedger(**{
        name: sum_maps([getattr(result.traffic_ledger, name) for result in results])
        for name in ThreeLevelTrafficLedger.__dataclass_fields__
    })
    additive = ("t_useful_compute", "t_tae_executed", "t_prologue", "t_steady",
                "t_epilogue", "t_unhidden", "t_overlap_lb", "ddr_read_bytes",
                "ddr_write_bytes", "ddr_total_bytes")
    metrics = {name: sum(getattr(result, name) for result in results) for name in additive}
    interval = None
    if any(result.t_total_interval is not None for result in results):
        interval = IntervalBound(
            low=sum(result.t_total_interval.low if result.t_total_interval else result.t_total for result in results),
            high=sum(result.t_total_interval.high if result.t_total_interval else result.t_total for result in results),
            nominal=total, unit="cycles", parameter="grouped_expert_tbds")
    evidence = registry.register(namespace=op.op_id, metric_name="total_cycles", value=total,
                                 unit="cycles", evidence_type=EvidenceType.ASSUMED,
                                 source="grouped_expert_analytical_schedule",
                                 coverage_tag=CoverageTag.EXTRAPOLATED, interval=interval)
    result = replace(results[0], op_id=op.op_id, op_type=op.op_type, t_total=total,
                     **metrics, dual_mac_util=util, traffic_ledger=ledger, t_total_interval=interval,
                     ddr_avg_bw=metrics["ddr_total_bytes"] / total,
                     capacity_budgets=tuple(max((result.capacity_budgets[index] for result in results),
                                               key=lambda entry: entry.peak_bytes)
                                            for index in range(len(results[0].capacity_budgets))),
                     evidence_ids={"total_cycles": evidence.evidence_id})
    return result, sum_maps([part[1] for part in parts]), sum_maps([part[2] for part in parts])


def solve_workload(
    *,
    workload: WorkloadIR,
    hw: HardwarePerformanceIR,
    mapping: MappingIR,
    run_mode: RunMode,
    assumption_overrides: dict[str, object],
    registry: EvidenceRegistry,
    active_tbd_item_ids: frozenset[str] | None = None,
) -> SubgraphSolveOutput:
    """Solve all operators in a WorkloadIR and assemble aggregate metrics, lower bounds, and waterfall components."""
    in_edges: dict[str, list[TensorEdge]] = {}
    out_edges: dict[str, list[TensorEdge]] = {}
    for edge in workload.edges:
        in_edges.setdefault(edge.dst_op, []).append(edge)
        out_edges.setdefault(edge.src_op, []).append(edge)

    def residency(edges: list[TensorEdge]) -> ResidencyState:
        # Any materialized dependency requires a DDR path. Preserve the stricter
        # storage policy independently of the order in which edges were supplied.
        states = {edge.residency_state for edge in edges}
        if not states or ResidencyState.MATERIALIZED_DDR in states:
            return ResidencyState.MATERIALIZED_DDR
        if ResidencyState.RESIDENT_L1 in states:
            return ResidencyState.RESIDENT_L1
        return ResidencyState.FUSED_ONLINE_FIFO
    dst_ops = {e.dst_op for e in workload.edges}
    src_ops = {e.src_op for e in workload.edges}

    op_results: list[OperatorResult] = []
    per_op_work: dict[str, dict[str, float]] = {}

    sum_t1 = 0.0
    sum_t2 = 0.0
    sum_t3 = 0.0
    sum_t4 = 0.0
    sum_t5 = 0.0
    sum_non_mac = 0.0
    has_interval = False

    for op in workload.operators:
        om = mapping.mapping_for(op.op_id)
        in_res = residency(in_edges.get(op.op_id, []))
        out_res = residency(out_edges.get(op.op_id, []))
        is_ext_in = op.op_id not in dst_ops
        is_ext_out = op.op_id not in src_ops
        op_unresolved_tbds = _effective_unresolved_tbds(
            op, om, run_mode, assumption_overrides, active_tbd_item_ids
        )

        if op.op_type == "grouped_linear":
            res, work, wf = _solve_grouped_linear(
                op, om, hw, mapping, registry, workload=workload, run_mode=run_mode,
                assumption_overrides=assumption_overrides, input_residency=in_res,
                output_residency=out_res, is_external_input=is_ext_in, is_external_output=is_ext_out,
                op_unresolved_tbds=op_unresolved_tbds,
            )
        elif op.is_mac_op and mapping.solver_mode == SolverMode.V6_COMPAT:
            res, work, wf = _solve_linear_v6_compat(
                op,
                om,
                hw,
                registry,
                is_external_input=is_ext_in,
                is_external_output=is_ext_out,
            )
        elif op.is_mac_op:
            res, work, wf = _solve_linear_physics_strict(
                op,
                om,
                hw,
                mapping,
                registry,
                run_mode=run_mode,
                assumption_overrides=assumption_overrides,
                input_residency=in_res,
                output_residency=out_res,
                is_external_input=is_ext_in,
                is_external_output=is_ext_out,
                op_unresolved_tbds=op_unresolved_tbds,
                row_alignment_per_slice=(hw.tae_efficiency.m_align_slice
                                         if op.op_id.endswith((".shared_gate", ".shared_up", ".shared_down")) else 1),
            )
        else:
            res, work, wf = _solve_non_mac_op(
                op,
                om,
                hw,
                run_mode,
                assumption_overrides,
                registry,
                input_residency=in_res,
                output_residency=out_res,
                is_external_input=is_ext_in,
                is_external_output=is_ext_out,
                op_unresolved_tbds=op_unresolved_tbds,
                input_edges=tuple(in_edges.get(op.op_id, ())),
                output_edges=tuple(out_edges.get(op.op_id, ())),
                workload=workload,
                enable_startup=mapping.enable_op_startup_teardown and not mapping.ideal_overhead_ref,
            )

        op_results.append(res)
        per_op_work[op.op_id] = work

        if res.is_mac_op:
            sum_t1 += wf["t1"]
            sum_t2 += wf["t2"]
            sum_t3 += wf["t3"]
            sum_t4 += wf["t4"]
            sum_t5 += wf["t5"]
        if not op.is_mac_op:
            sum_non_mac += wf["t6"]

        if res.t_total_interval is not None:
            has_interval = True

    total_cycles = math.fsum(r.t_total for r in op_results)
    sum_low = math.fsum(r.t_total_interval.low if r.t_total_interval else r.t_total for r in op_results)
    sum_high = math.fsum(r.t_total_interval.high if r.t_total_interval else r.t_total for r in op_results)
    # 1 GHz => 1e6 cycles = 1 ms
    total_time_ms = total_cycles / (hw.configured_spec.clock_ghz * 1e6)

    lower_bounds = compute_three_layer_lower_bounds(
        workload=workload,
        hw=hw,
        mapping=mapping,
        per_op_resource_work=per_op_work,
        assumption_overrides=assumption_overrides if run_mode == RunMode.SCENARIO else None,
    )

    # Mixed-precision precision-normalized aggregate MAC utilization (Section 4.4)
    mac_ops = [r for r in op_results if r.is_mac_op]
    if mac_ops and total_cycles > 0.0:
        useful_ideal_cyc = sum(
            r.dual_mac_util.useful_macs / r.dual_mac_util.engine_peak_macs_per_cycle for r in mac_ops
        )
        exec_ideal_cyc = sum(
            r.dual_mac_util.executed_padded_macs / r.dual_mac_util.engine_peak_macs_per_cycle
            for r in mac_ops
        )
        useful_tae_cyc = sum(
            r.dual_mac_util.useful_macs / r.dual_mac_util.core_tae_peak_macs_per_cycle for r in mac_ops
        )
        exec_tae_cyc = sum(
            r.dual_mac_util.executed_padded_macs / r.dual_mac_util.core_tae_peak_macs_per_cycle
            for r in mac_ops
        )
        agg_eff = useful_ideal_cyc / total_cycles
        agg_exec = exec_ideal_cyc / total_cycles
        agg_util = DualMacUtilization(
            is_mac_op=True,
            eta_eff_engine=agg_eff,
            eta_exec_engine=agg_exec,
            eta_shape=(agg_eff / agg_exec) if agg_exec > 0 else None,
            eta_eff_core_tae=useful_tae_cyc / total_cycles,
            eta_exec_core_tae=exec_tae_cyc / total_cycles,
            useful_macs=sum(r.dual_mac_util.useful_macs for r in mac_ops),
            executed_padded_macs=sum(r.dual_mac_util.executed_padded_macs for r in mac_ops),
            engine_peak_macs_per_cycle=mac_ops[0].dual_mac_util.engine_peak_macs_per_cycle,
            core_tae_peak_macs_per_cycle=mac_ops[0].dual_mac_util.core_tae_peak_macs_per_cycle,
        )
    else:
        agg_util = DualMacUtilization(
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
        )

    t6 = sum_t5 + sum_non_mac
    t7 = max(t6, total_cycles)

    interval = (
        IntervalBound(low=sum_low, high=sum_high, nominal=total_cycles, unit="cycles", parameter="tbd_engines")
        if has_interval
        else None
    )

    return SubgraphSolveOutput(
        operator_results=tuple(op_results),
        lower_bounds=lower_bounds,
        aggregate_mac_util=agg_util,
        total_cycles=total_cycles,
        total_time_ms=total_time_ms,
        total_cycles_interval=interval,
        stage_t1_useful_compute=sum_t1,
        stage_t2_padded_compute=max(sum_t1, sum_t2),
        stage_t3_steady_bus_ksplit=max(sum_t2, sum_t3),
        stage_t4_pro_epi_ddr_lat=max(sum_t3, sum_t4),
        stage_t5_desc_hsu_sync=max(sum_t4, sum_t5),
        stage_t6_non_mac_exposed=t6,
        stage_t7_total=t7,
    )
