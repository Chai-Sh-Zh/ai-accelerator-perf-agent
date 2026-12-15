"""Three-layer Graham lower bounds, Roofline ridge points, S hiding line, and Little's Law DDR model."""

from __future__ import annotations

import math
from dataclasses import dataclass

from perf_agent.ir.base import ColdFetchReason, EngineType, QuantFormat
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.result_evidence import LowerBoundBreakdown
from perf_agent.ir.workload import OperatorNode, WorkloadIR


@dataclass(frozen=True)
class RooflineRidgePoint:
    quant_format: QuantFormat
    core_peak_macs_per_cycle: int
    core_peak_ops_per_cycle: int
    ddr_peak_bw_bytes_per_cycle: float
    ridge_macs_per_byte: float
    ridge_ops_per_byte: float


@dataclass(frozen=True)
class SHidingLineResult:
    s_min_exact: float  # integer value or math.inf on singularity
    s_min_slice_aligned: float  # aligned to num_slices or math.inf
    denominator: float
    singularity_triggered: bool
    singularity_reason: str = ""


@dataclass(frozen=True)
class LittlesLawDdrResult:
    t_ddr_bus_cycles: float
    bw_ddr_sustained: float
    b_hide_bytes: float
    in_flight_cap_bytes: float
    cold_fetch_applied: bool
    cold_fetch_reason: ColdFetchReason


def compute_roofline_ridge_point(hw: HardwarePerformanceIR, quant: QuantFormat) -> RooflineRidgePoint:
    """Compute Roofline ridge point against DDR shared bandwidth using theoretical_peak track."""
    core_macs = hw.theoretical_peak.core_tae_peak_macs(quant)
    core_ops = 2 * core_macs
    ddr_bw = hw.theoretical_peak.ddr_bw_bytes_per_cycle
    return RooflineRidgePoint(
        quant_format=quant,
        core_peak_macs_per_cycle=core_macs,
        core_peak_ops_per_cycle=core_ops,
        ddr_peak_bw_bytes_per_cycle=ddr_bw,
        ridge_macs_per_byte=core_macs / ddr_bw,
        ridge_ops_per_byte=core_ops / ddr_bw,
    )


def compute_s_hiding_line_ddr(
    *,
    k_dim: int,
    b_w: float,
    b_o: float,
    bw_ddr_eff: float,
    mac_core: float,
    num_slices: int = 4,
) -> SHidingLineResult:
    """Compute steady-state shared DDR S hiding line with denominator singularity guard (Section 5.1).

    S >= ceil( (K * b_w) / (K * BW_DDR_eff / macCore - b_o) ) if denom > 0 else +inf.
    """
    denom = (float(k_dim) * bw_ddr_eff) / mac_core - b_o
    if denom <= 0.0:
        return SHidingLineResult(
            s_min_exact=math.inf,
            s_min_slice_aligned=math.inf,
            denominator=denom,
            singularity_triggered=True,
            singularity_reason=(
                f"Singularity: K*BW_DDR_eff/macCore ({k_dim * bw_ddr_eff / mac_core:.6f}) "
                f"<= b_o ({b_o:.6f}); output DDR write-back alone exceeds TAE compute rate for any S."
            ),
        )
    raw = (float(k_dim) * b_w) / denom
    s_min = float(math.ceil(raw - 1e-12))
    s_aligned = float(math.ceil(s_min / num_slices) * num_slices)
    return SHidingLineResult(
        s_min_exact=s_min,
        s_min_slice_aligned=s_aligned,
        denominator=denom,
        singularity_triggered=False,
    )


def compute_s_hiding_line_l0(
    *,
    b_w: float,
    mdma_bw_per_slice: float,
    mac_core: float,
) -> float:
    """Compute L1->L0 weight prefetch hiding threshold S >= ceil(macCore * b_w / mdma_bw_per_slice)."""
    if mdma_bw_per_slice <= 0.0:
        return math.inf
    return float(math.ceil((mac_core * b_w) / mdma_bw_per_slice - 1e-12))


def compute_littles_law_ddr_cycles(
    *,
    b_tile_ddr: float,
    bw_ddr_eff: float,
    l_ddr: int,
    b_req: int,
    n_outstanding: int,
    cold_fetch_reason: ColdFetchReason = ColdFetchReason.NONE,
    enable_latency: bool = True,
) -> LittlesLawDdrResult:
    """Little's Law DDR latency & sustained bandwidth model with 2 cold-fetch predicates (Section 4.3)."""
    b_hide = bw_ddr_eff * float(l_ddr)
    in_flight_cap = float(b_req * n_outstanding)

    if b_tile_ddr <= 0.0:
        return LittlesLawDdrResult(
            t_ddr_bus_cycles=0.0,
            bw_ddr_sustained=bw_ddr_eff,
            b_hide_bytes=b_hide,
            in_flight_cap_bytes=in_flight_cap,
            cold_fetch_applied=False,
            cold_fetch_reason=cold_fetch_reason,
        )

    if not enable_latency or l_ddr <= 0:
        return LittlesLawDdrResult(
            t_ddr_bus_cycles=b_tile_ddr / bw_ddr_eff,
            bw_ddr_sustained=bw_ddr_eff,
            b_hide_bytes=b_hide,
            in_flight_cap_bytes=in_flight_cap,
            cold_fetch_applied=False,
            cold_fetch_reason=ColdFetchReason.NONE,
        )

    bw_sust = min(bw_ddr_eff, in_flight_cap / float(l_ddr))
    is_cold = cold_fetch_reason in {
        ColdFetchReason.PROLOGUE_COLD_FETCH,
        ColdFetchReason.INDIRECT_DEREF_COLD_FETCH,
    }
    if is_cold and b_tile_ddr <= in_flight_cap:
        t_bus = max(float(l_ddr), b_tile_ddr / bw_ddr_eff)
    else:
        t_bus = (b_tile_ddr / bw_sust) + (float(l_ddr) if is_cold else 0.0)

    return LittlesLawDdrResult(
        t_ddr_bus_cycles=t_bus,
        bw_ddr_sustained=bw_sust,
        b_hide_bytes=b_hide,
        in_flight_cap_bytes=in_flight_cap,
        cold_fetch_applied=is_cold,
        cold_fetch_reason=cold_fetch_reason,
    )


def _op_theoretical_compute_cycles(
    op: OperatorNode,
    hw: HardwarePerformanceIR,
    assumption_overrides: dict[str, object] | None = None,
) -> float:
    peak = hw.theoretical_peak
    if op.is_mac_op:
        if op.engine_hint == EngineType.DVE or "TBD-DVE-SPEC" in op.tbd_item_ids:
            dve_ceil = max(576.0, float(peak.dve_peak_macs_per_cycle))
            if assumption_overrides and assumption_overrides.get("dve_peak_macs_per_cycle") is not None:
                dve_ceil = max(dve_ceil, float(assumption_overrides["dve_peak_macs_per_cycle"]))  # type: ignore[arg-type]
            return float(op.useful_macs) / dve_ceil
        return float(op.useful_macs) / float(peak.core_tae_peak_macs(op.quant_format))
    # Non-MAC vector/transpose theoretical peak work
    if op.engine_hint == EngineType.VAE:
        peak_vec_elems = float(peak.num_slices * hw.configured_spec.vae_lanes_per_slice)
        return float(op.vector_elements) / peak_vec_elems if peak_vec_elems > 0 else 0.0
    if op.engine_hint == EngineType.TRANS:
        trans_bytes = float(op.vector_elements) * op.act_bytes_per_elem * 2.0
        return trans_bytes / peak.l1_bw_bytes_per_cycle
    return 0.0


def _longest_path_dag(
    node_ids: list[str],
    weights: dict[str, float],
    edges: list[tuple[str, str]],
) -> float:
    """Compute exact critical path length on a precedence DAG via Kahn topological DP."""
    if not node_ids:
        return 0.0
    adj: dict[str, list[str]] = {n: [] for n in node_ids}
    indeg: dict[str, int] = {n: 0 for n in node_ids}
    for u, v in edges:
        if u in adj and v in adj and u != v:
            adj[u].append(v)
            indeg[v] += 1

    ready = sorted(n for n, d in indeg.items() if d == 0)
    dp: dict[str, float] = {n: weights[n] for n in node_ids}
    visited = 0
    while ready:
        u = ready.pop(0)
        visited += 1
        for v in sorted(adj[u]):
            cand = dp[u] + weights[v]
            if cand > dp[v]:
                dp[v] = cand
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                ready.sort()

    if visited != len(node_ids):
        raise ValueError("Precedence graph contains a cycle; DAG lower bound undefined")
    return max(dp.values())


def compute_three_layer_lower_bounds(
    *,
    workload: WorkloadIR,
    hw: HardwarePerformanceIR,
    mapping: MappingIR,
    per_op_resource_work: dict[str, dict[str, float]],
    candidate_t_lbs: list[float] | None = None,
    assumption_overrides: dict[str, object] | None = None,
) -> LowerBoundBreakdown:
    """Compute Layer 1 strict 3-tier Graham lower bounds using theoretical_peak track (Section 4.3).

    per_op_resource_work[op_id] maps resource name -> bytes or cycles normalized work:
      - "compute_cycles": exact useful compute cycles at theoretical peak
      - "ddr_bytes": total DDR R+W bytes under mapping pi
      - "l1_bytes": total L1 R+W bytes under mapping pi
      - "l0_mdma_bytes": per-slice MDMA L1->L0 bytes under mapping pi
      - "mandatory_ddr_bytes": non-eliminable external DDR bytes (unique weights + external graph I/O + KV)
    """
    peak = hw.theoretical_peak
    ops = workload.operators

    # 1. Mapping-independent absolute physical lower bound T_phys_abs_lb(G)
    total_useful_compute_cyc = sum(
        (per_op_resource_work[op.op_id]["compute_cycles"]
         if op.op_type in {"causal_flash_attention", "split_kv_attention", "attention_sigmoid_gate"}
         else _op_theoretical_compute_cycles(op, hw, assumption_overrides)) for op in ops
    )
    total_mandatory_ddr_bytes = sum(
        per_op_resource_work[op.op_id].get("mandatory_ddr_bytes", 0.0) for op in ops
    )
    t_abs_ddr = total_mandatory_ddr_bytes / peak.ddr_bw_bytes_per_cycle

    if total_useful_compute_cyc >= t_abs_ddr:
        t_phys_abs_lb = total_useful_compute_cyc
        limiting_abs = "Useful_Model_Compute"
    else:
        t_phys_abs_lb = t_abs_ddr
        limiting_abs = "Mandatory_External_DDR"

    # 2. Per-window overlap lower bound T_overlap_lb(w; pi) and total work lower bound T_work_lb(G; pi)
    resource_rates: dict[str, float] = {
        "compute_cycles": 1.0,
        "ddr_bytes": peak.ddr_bw_bytes_per_cycle,
        "l1_bytes": peak.l1_bw_bytes_per_cycle,
        "l0_mdma_bytes": peak.l0_write_bw_bytes_per_slice,
    }
    total_work_by_res: dict[str, float] = {r: 0.0 for r in resource_rates}
    per_window_lb: dict[str, float] = {}

    for op in ops:
        w = per_op_resource_work[op.op_id]
        win_terms: list[float] = []
        for res, rate in resource_rates.items():
            val = w.get(res, 0.0)
            total_work_by_res[res] += val
            win_terms.append(val / rate if rate > 0 else 0.0)
        per_window_lb[op.op_id] = max(win_terms) if win_terms else 0.0

    work_lb_by_res = {
        res: (total_work_by_res[res] / rate if rate > 0 else 0.0)
        for res, rate in resource_rates.items()
    }
    limiting_work = max(work_lb_by_res, key=lambda r: work_lb_by_res[r])
    t_work_lb = work_lb_by_res[limiting_work]

    # 3. Span lower bound T_span_lb(G; pi) over G_prec = (V, E_data U E_mutex)
    node_ids = [op.op_id for op in ops]
    prec_edges: list[tuple[str, str]] = [(e.src_op, e.dst_op) for e in workload.edges]
    # Single-core same-group mutex serialization (HSU G2 TAE/DVE serial order)
    g2_ops = [op.op_id for op in ops if op.engine_hint in {EngineType.TAE, EngineType.DVE}]
    for idx in range(len(g2_ops) - 1):
        prec_edges.append((g2_ops[idx], g2_ops[idx + 1]))

    t_span_lb = _longest_path_dag(node_ids, per_window_lb, prec_edges)
    t_lb_pi = max(t_work_lb, t_span_lb, t_phys_abs_lb)

    # 4. Searched best lower bound T_lb_best_found
    t_lb_best = min(candidate_t_lbs) if candidate_t_lbs else t_lb_pi

    return LowerBoundBreakdown(
        t_phys_abs_lb=t_phys_abs_lb,
        t_work_lb=t_work_lb,
        t_span_lb=t_span_lb,
        t_lb_pi=t_lb_pi,
        t_lb_best_found=t_lb_best,
        optimality_level=mapping.optimality_level,
        limiting_resource_abs=limiting_abs,
        limiting_resource_work=limiting_work,
        per_window_overlap_lb=per_window_lb,
    )
