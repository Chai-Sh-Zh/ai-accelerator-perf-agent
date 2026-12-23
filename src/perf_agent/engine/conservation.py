"""Gate 2 five-fold semantic conservation validator (Section 3.3)."""

from __future__ import annotations

import math
import re

from perf_agent.ir.base import EPS_REL, ResidencyState, SolverMode
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.result_evidence import (
    ConservationCheckItem,
    ConservationReport,
    DualMacUtilization,
    LowerBoundBreakdown,
    OperatorResult,
)
from perf_agent.ir.workload import MoESpec, WorkloadIR


def _check_moe_three_stage(moe: MoESpec, num_slices: int) -> tuple[bool, str]:
    """Validate 3-stage MoE token conservation (valid/batch_pad, logical, execution, hw_padded)."""
    t_valid = sum(moe.batch_seq_lens)
    s_max = max(moe.batch_seq_lens) if moe.batch_seq_lens else 0
    t_batch_pad = len(moe.batch_seq_lens) * s_max - t_valid
    if t_batch_pad < 0:
        return False, f"Negative batch padding ({t_batch_pad})"

    expected_routed = moe.top_k * t_valid
    expected_shared = moe.shared_experts * t_valid
    for counts in (moe.expert_tokens_logical, moe.expert_tokens_exec):
        if len(counts) != moe.num_experts or any(type(n) is not int or not 0 <= n <= t_valid for n in counts):
            return False, "Top-K requires distinct experts per token and a complete expert histogram"
    sum_logical = sum(moe.expert_tokens_logical)
    if sum_logical != expected_routed:
        return False, f"Logical routed tokens {sum_logical} != K*T_valid ({expected_routed})"
    if moe.shared_tokens_logical != expected_shared:
        return False, f"Logical shared tokens {moe.shared_tokens_logical} != E_shared*T_valid ({expected_shared})"

    sum_exec = sum(moe.expert_tokens_exec)
    if sum_exec + moe.dropped_tokens != expected_routed:
        return (
            False,
            f"Execution routed tokens ({sum_exec}) + dropped ({moe.dropped_tokens}) != K*T_valid ({expected_routed})",
        )
    if moe.shared_tokens_exec != expected_shared:
        return False, f"Execution shared tokens {moe.shared_tokens_exec} != E_shared*T_valid ({expected_shared})"

    if moe.layer_histograms:
        if len(moe.layer_histograms) != 27:
            return False, f"Captured MiniCPM5 routing has {len(moe.layer_histograms)} layer histograms, expected 27"
        if (not isinstance(moe.routing_dataset_id, str) or not moe.routing_dataset_id.strip()
                or not isinstance(moe.routing_dataset_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", moe.routing_dataset_sha256) is None
                or moe.routing_source not in {"inference", "synthetic"}
                or moe.routing_split not in {"train", "validation", "test"}):
            return False, "Captured MiniCPM5 routing requires a dataset ID, SHA-256 and source/split provenance"
        for layer, counts in enumerate(moe.layer_histograms, 1):
            if (len(counts) != moe.num_experts
                    or any(type(n) is not int or not 0 <= n <= t_valid for n in counts)
                    or sum(counts) != expected_routed):
                return False, f"Layer {layer} routing histogram violates distinct top-k or token conservation"

    # Hardware padded check (must be >= exec and aligned to slices * M_align_slice)
    m_align = max(1, moe.m_align_slice)
    total_padded = 0
    for s_exec in moe.expert_tokens_exec:
        s_pad = num_slices * math.ceil(math.ceil(s_exec / num_slices) / m_align) * m_align if s_exec > 0 else 0
        if s_pad < s_exec:
            return False, f"Hardware padded tokens ({s_pad}) < exec ({s_exec})"
        total_padded += s_pad

    per_layer = (f", per-layer routed totals={[sum(counts) for counts in moe.layer_histograms]}"
                 if moe.layer_histograms else "")
    return (
        True,
        f"MoE 3-stage closed: T_valid={t_valid}, batch_pad={t_batch_pad}, "
        f"logical={sum_logical}+{moe.shared_tokens_logical}={sum_logical + moe.shared_tokens_logical}, "
        f"exec={sum_exec}+dropped={moe.dropped_tokens}, hw_padded={total_padded}{per_layer}.",
    )


class ConservationValidator:
    """Mechanically executes the 5 semantic conservation checks of Gate 2 (eps = 1e-9)."""

    def validate(
        self,
        *,
        workload: WorkloadIR,
        hw: HardwarePerformanceIR,
        solver_mode: SolverMode,
        operator_results: tuple[OperatorResult, ...],
        aggregate_mac_util: DualMacUtilization,
        lower_bounds: LowerBoundBreakdown,
        total_cycles: float,
    ) -> ConservationReport:
        checks: list[ConservationCheckItem] = []
        blocking: list[str] = []

        # Check 1: Scoped parameter closure (±0)
        parsed_params = workload.parsed_total_params()
        expected_params = workload.expected_total_params
        from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
        from perf_agent.engine.legality import is_minicpm5_full_graph

        p_ok = parsed_params == expected_params
        if is_minicpm5_full_graph(workload):
            p_ok = p_ok and expected_params == sum(load_minicpm5_topology().parameter_groups().values())
        checks.append(
            ConservationCheckItem(
                check_id="GATE2_1_PARAM_CLOSURE",
                name="Scoped Parameter Closure",
                passed=p_ok,
                status="PASS" if p_ok else "FAIL",
                detail=f"parsed={parsed_params}, expected={expected_params} (source={workload.source_id})",
            )
        )
        if not p_ok:
            blocking.append("GATE2_1_PARAM_CLOSURE")

        # Check 2: Three-stage MoE Token conservation
        if workload.moe_spec is not None:
            moe_ok, moe_detail = _check_moe_three_stage(workload.moe_spec, hw.configured_spec.num_slices)
        else:
            has_moe = any(
                op.op_type in {"grouped_linear", "dispatch", "weighted_scatter_add", "packed_swiglu"}
                for op in workload.operators
            )
            moe_ok = not has_moe
            moe_detail = (
                "MoE operators require an explicit three-stage token specification."
                if has_moe else "Non-MoE workload; MoE 3-stage conservation trivially satisfied."
            )
        if workload.moe_spec and workload.moe_spec.m_align_slice != hw.tae_efficiency.m_align_slice:
            moe_ok, moe_detail = False, "MoE alignment differs from hardware"
        if is_minicpm5_full_graph(workload):
            by_id = {op.op_id: op for op in workload.operators}
            parents = {oid: set() for oid in by_id}
            for edge in workload.edges:
                if edge.dst_op in parents and edge.src_op in by_id:
                    parents[edge.dst_op].add(edge.src_op)
            for oid, op in by_id.items():
                if op.op_type != "embedding" and not parents[oid]:
                    moe_ok, moe_detail = False, f"Missing tensor inputs for {oid}"
                    break
                if oid.endswith(".attention") and not any(
                    source.endswith((".kv_append", ".kv_state_view")) for source in parents[oid]
                ):
                    moe_ok, moe_detail = False, f"Missing KV dependency for {oid}"
                    break
            if moe_ok and workload.moe_spec:
                alignment = hw.configured_spec.num_slices * hw.tae_efficiency.m_align_slice
                grouped_padding = {}
                for op in workload.operators:
                    if op.op_type == "grouped_linear":
                        counts = workload.moe_spec.execution_histogram(op.op_id)
                        grouped_padding[op.op_id] = sum(
                            math.ceil(n / alignment) * alignment for n in counts if n
                        )
                shared = math.ceil(workload.moe_spec.shared_tokens_exec / alignment) * alignment
                moe_detail += f" shared_hw_padded={shared}, captured_grouped_hw_padded={grouped_padding}."
                for res in operator_results:
                    op = by_id[res.op_id]
                    expected_rows = grouped_padding.get(op.op_id, 0) if op.op_type == "grouped_linear" else shared
                    if ((op.op_type == "grouped_linear" or op.op_id.endswith((".shared_gate", ".shared_up", ".shared_down")))
                            and res.dual_mac_util.executed_padded_macs != expected_rows * op.k_dim * op.n_dim):
                        moe_ok, moe_detail = False, f"Executed MACs disagree with hardware padding for {op.op_id}"
                        break
        checks.append(
            ConservationCheckItem(
                check_id="GATE2_2_MOE_3STAGE",
                name="Three-Stage MoE Token Conservation",
                passed=moe_ok,
                status="PASS" if moe_ok else "FAIL",
                detail=moe_detail,
            )
        )
        if not moe_ok:
            blocking.append("GATE2_2_MOE_3STAGE")

        # Check 3: Independent L2 capacity budget + 3-level traffic reconciliation
        cap_violations: list[str] = []
        traffic_violations: list[str] = []
        for res in operator_results:
            for cap in res.capacity_budgets:
                if not cap.within_capacity:
                    cap_violations.append(
                        f"{res.op_id}:{cap.memory_space}({cap.peak_bytes}>{cap.capacity_bytes})"
                    )
            led = res.traffic_ledger
            l1_log = led.l1_logical_bytes
            ddr_rd = sum(led.l3_phys_mem_rd_bytes.get("DDR", {}).values())
            ddr_wr = sum(led.l3_phys_mem_wr_bytes.get("DDR", {}).values())
            ddr_l3 = ddr_rd + ddr_wr
            ddr_l4 = led.l4_link_bytes.get("DDR", 0.0)
            if abs(ddr_l3 - ddr_l4) > max(1.0, ddr_l3) * EPS_REL:
                traffic_violations.append(f"{res.op_id}:L3_DDR({ddr_l3})!=L4_DDR({ddr_l4})")
            rec = led.l3_reconciliation_terms.get("DDR", {})
            logical_sum = l1_log.get("Act", 0.0) + l1_log.get("Wgt", 0.0) + l1_log.get("Out", 0.0)
            expected_ddr = (
                logical_sum
                - rec.get("fused_elim", 0.0)
                - rec.get("cache_hit", 0.0)
                + rec.get("reload", 0.0)
                + rec.get("pad_align", 0.0)
                + rec.get("quant_meta", 0.0)
            )
            if abs(ddr_l3 - expected_ddr) > max(1.0, expected_ddr) * 1e-6:
                traffic_violations.append(
                    f"{res.op_id}:DDR_reconcile({ddr_l3:.2f}!={expected_ddr:.2f})"
                )

            # L1 and L0 physical-to-link byte conservation checks (Section 4.4 / P0-3)
            l1_rd = sum(led.l3_phys_mem_rd_bytes.get("L1", {}).values())
            l1_wr = sum(led.l3_phys_mem_wr_bytes.get("L1", {}).values())
            l1_l3 = l1_rd + l1_wr
            l1_l4 = led.l4_link_bytes.get("L1", 0.0)
            if abs(l1_l3 - l1_l4) > max(1.0, l1_l3) * EPS_REL:
                traffic_violations.append(f"{res.op_id}:L3_L1({l1_l3:.2f})!=L4_L1({l1_l4:.2f})")

            l0_wr_map = led.l3_phys_mem_wr_bytes.get("L0", {})
            l0_rd_map = led.l3_phys_mem_rd_bytes.get("L0", {})
            l0_wr = sum(l0_wr_map.values())
            l0_l4 = led.l4_link_bytes.get("L1_to_L0", 0.0)
            if abs(l0_wr - l0_l4) > max(1.0, l0_wr) * EPS_REL:
                traffic_violations.append(f"{res.op_id}:L3_L0_wr({l0_wr:.2f})!=L4_L1_to_L0({l0_l4:.2f})")
            if abs(l0_rd_map.get("Wgt", 0.0) - l0_wr_map.get("Wgt", 0.0)) > max(1.0, l0_wr_map.get("Wgt", 0.0)) * EPS_REL:
                traffic_violations.append(
                    f"{res.op_id}:L0_Wgt_rd({l0_rd_map.get('Wgt', 0.0):.2f})!=wr({l0_wr_map.get('Wgt', 0.0):.2f})"
                )
            # Ensure L0 Wgt does not double-count L0 Act when MAC op has positive Act
            # (broadcast: L0_Wgt == L1_rd_Wgt * slices; unicast: L0_Wgt == L1_rd_Wgt)
            if res.is_mac_op and l0_wr_map.get("Wgt", 0.0) > 0.0:
                l1_rd_wgt = led.l3_phys_mem_rd_bytes.get("L1", {}).get("Wgt", 0.0)
                slices = hw.configured_spec.num_slices
                matches_broadcast = abs(l0_wr_map["Wgt"] - l1_rd_wgt * slices) <= max(1.0, l0_wr_map["Wgt"]) * EPS_REL
                matches_unicast = abs(l0_wr_map["Wgt"] - l1_rd_wgt) <= max(1.0, l0_wr_map["Wgt"]) * EPS_REL
                if not (matches_broadcast or matches_unicast):
                    traffic_violations.append(
                        f"{res.op_id}:L0_Wgt({l0_wr_map['Wgt']:.2f})!=L1_rd_Wgt*fanout({l1_rd_wgt:.2f}*{slices}|1)"
                    )

        by_result = {r.op_id: r for r in operator_results}
        for edge in workload.edges:
            if edge.residency_state == ResidencyState.FUSED_ONLINE_FIFO:
                for oid in (edge.src_op, edge.dst_op):
                    result = by_result.get(oid)
                    if result is None or result.traffic_ledger.l4_link_bytes.get("Online_FIFO", 0) != edge.logical_bytes:
                        traffic_violations.append(f"{oid}:FIFO bytes disagree with {edge.edge_id}")
        c3_ok = (len(cap_violations) == 0) and (len(traffic_violations) == 0)
        c3_status = (
            "PASS"
            if c3_ok
            else ("DIAGNOSTIC_ONLY" if solver_mode == SolverMode.V6_COMPAT and not traffic_violations else "FAIL")
        )
        checks.append(
            ConservationCheckItem(
                check_id="GATE2_3_CAPACITY_AND_TRAFFIC",
                name="Independent L2 Capacity & 3-Level Traffic Ledger",
                passed=c3_ok,
                status=c3_status,
                detail=(
                    "All L2 buffer peaks <= capacity and L1->L3->L4 traffic ledgers reconciled."
                    if c3_ok
                    else f"cap_violations={cap_violations}, traffic_violations={traffic_violations}"
                ),
            )
        )
        if c3_status == "FAIL":
            blocking.append("GATE2_3_CAPACITY_AND_TRAFFIC")

        # Check 4: Physical rate & mixed-precision utilization inequalities
        ddr_peak = hw.theoretical_peak.ddr_bw_bytes_per_cycle
        rate_util_violations: list[str] = []
        for res in operator_results:
            if res.ddr_avg_bw > ddr_peak * (1.0 + EPS_REL):
                rate_util_violations.append(
                    f"{res.op_id}:ddr_avg_bw({res.ddr_avg_bw:.3f})>peak({ddr_peak:.3f})"
                )
            u = res.dual_mac_util
            if u.is_mac_op:
                if u.eta_eff_engine is None or u.eta_exec_engine is None:
                    rate_util_violations.append(f"{res.op_id}:missing_mac_util")
                elif not (
                    -EPS_REL <= u.eta_eff_engine <= u.eta_exec_engine + EPS_REL
                    and u.eta_exec_engine <= 1.0 + EPS_REL
                ):
                    rate_util_violations.append(
                        f"{res.op_id}:util_inequality(eff={u.eta_eff_engine:.6f},exec={u.eta_exec_engine:.6f})"
                    )
            else:
                if u.eta_eff_engine is not None or u.eta_exec_engine is not None:
                    rate_util_violations.append(f"{res.op_id}:non_mac_must_report_NA")

        if aggregate_mac_util.is_mac_op:
            aeff = aggregate_mac_util.eta_eff_engine or 0.0
            aexec = aggregate_mac_util.eta_exec_engine or 0.0
            if not (-EPS_REL <= aeff <= aexec + EPS_REL and aexec <= 1.0 + EPS_REL):
                rate_util_violations.append(f"aggregate:util_inequality(eff={aeff:.6f},exec={aexec:.6f})")

        c4_ok = len(rate_util_violations) == 0
        c4_status = "PASS" if c4_ok else ("DIAGNOSTIC_ONLY" if solver_mode == SolverMode.V6_COMPAT else "FAIL")
        checks.append(
            ConservationCheckItem(
                check_id="GATE2_4_RATE_AND_UTIL",
                name="Physical Rate & Mixed-Precision Utilization Inequalities",
                passed=c4_ok,
                status=c4_status,
                detail="All BW <= peak and 0 <= eta_eff <= eta_exec <= 100% (non-MAC=N/A)."
                if c4_ok
                else "; ".join(rate_util_violations),
            )
        )
        if c4_status == "FAIL":
            blocking.append("GATE2_4_RATE_AND_UTIL")

        # Check 5: Same-scope Graham lower bound hard block (physics-strict) / DIAGNOSTIC_ONLY (v6-compat)
        lb_violations: list[str] = []
        tol = max(1.0, lower_bounds.t_lb_pi) * EPS_REL
        if lower_bounds.t_lb_pi + tol < lower_bounds.t_phys_abs_lb:
            lb_violations.append(
                f"T_lb({lower_bounds.t_lb_pi:.3f}) < T_phys_abs_lb({lower_bounds.t_phys_abs_lb:.3f})"
            )
        if total_cycles + tol < lower_bounds.t_lb_pi:
            lb_violations.append(
                f"T_pred({total_cycles:.3f}) < T_lb({lower_bounds.t_lb_pi:.3f})"
            )
        for res in operator_results:
            wtol = max(1.0, res.t_overlap_lb) * EPS_REL
            if abs(lower_bounds.per_window_overlap_lb.get(res.op_id, -1) - res.t_overlap_lb) > wtol:
                lb_violations.append(f"{res.op_id}:window lower bound identity mismatch")
            if abs(res.t_tae_executed + res.t_unhidden - res.t_total) > max(1.0, res.t_total) * EPS_REL:
                lb_violations.append(f"{res.op_id}:TAE + unhidden cycle partition mismatch")
            if res.t_total + wtol < res.t_overlap_lb:
                lb_violations.append(
                    f"{res.op_id}:T_pred({res.t_total:.3f}) < T_overlap_lb({res.t_overlap_lb:.3f})"
                )

        c5_ok = len(lb_violations) == 0
        c5_status = "PASS" if c5_ok else ("DIAGNOSTIC_ONLY" if solver_mode == SolverMode.V6_COMPAT else "FAIL")
        checks.append(
            ConservationCheckItem(
                check_id="GATE2_5_GRAHAM_LOWER_BOUND",
                name="Same-Scope Graham Lower Bound Hierarchy",
                passed=c5_ok,
                status=c5_status,
                detail=(
                    f"T_pred({total_cycles:.2f}) >= T_lb({lower_bounds.t_lb_pi:.2f}) >= "
                    f"T_phys_abs_lb({lower_bounds.t_phys_abs_lb:.2f})."
                    if c5_ok
                    else "; ".join(lb_violations)
                ),
            )
        )
        if c5_status == "FAIL":
            blocking.append("GATE2_5_GRAHAM_LOWER_BOUND")

        return ConservationReport(
            all_passed=len(blocking) == 0,
            blocking_failures=tuple(blocking),
            checks=tuple(checks),
        )
