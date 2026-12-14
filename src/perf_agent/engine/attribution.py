"""Dual-view attribution: 100% conservative 7-step waterfall + non-additive counterfactual sensitivity (Section 4.4)."""

from __future__ import annotations

from dataclasses import replace

from perf_agent.engine.tile_pipeline import SubgraphSolveOutput, solve_workload
from perf_agent.ir.base import (
    BottleneckLabel,
    EvidenceRegistry,
    RunMode,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.result_evidence import (
    CounterfactualSensitivityItem,
    ProfilingCounterRec,
    WaterfallStep,
)
from perf_agent.ir.workload import WorkloadIR


def build_seven_step_waterfall(solve_out: SubgraphSolveOutput) -> tuple[WaterfallStep, ...]:
    """Construct the exact 100% conservative 7-step ordered waterfall (sum_{j=2..7} delta_eta_j == 1 - eta_eff)."""
    t_total = solve_out.stage_t7_total
    stages = [
        (1, "Ideal Useful Compute (T_useful)", solve_out.stage_t1_useful_compute),
        (2, "Shape / Alignment / Slice Imbalance Padding", solve_out.stage_t2_padded_compute),
        (3, "Intra-Op Steady DMA / Shared Bus Contention & K-Split", solve_out.stage_t3_steady_bus_ksplit),
        (4, "Prologue / Epilogue / DDR 1024c Latency Exposure", solve_out.stage_t4_pro_epi_ddr_lat),
        (5, "Descriptor / HSU G2 / ESU Launch & Sync Overhead", solve_out.stage_t5_desc_hsu_sync),
        (6, "Pure Non-MAC Operators (Vector / SFU / TRANS / RVV) Exposed", solve_out.stage_t6_non_mac_exposed),
        (7, "Inter-Op Serial Dependencies", solve_out.stage_t7_total),
    ]

    steps: list[WaterfallStep] = []
    prev = 0.0
    for idx, name, cum in stages:
        cum_clamped = max(prev, cum)
        delta = cum_clamped - prev if idx > 1 else cum_clamped
        delta_util = (delta / t_total) if (idx > 1 and t_total > 0.0) else 0.0
        steps.append(
            WaterfallStep(
                step_index=idx,
                name=name,
                cumulative_cycles=cum_clamped,
                delta_cycles=delta,
                delta_util_loss=delta_util,
            )
        )
        prev = cum_clamped
    return tuple(steps)


def build_counterfactual_marginal_sensitivity(
    *,
    workload: WorkloadIR,
    hw: HardwarePerformanceIR,
    mapping: MappingIR,
    run_mode: RunMode,
    assumption_overrides: dict[str, object],
    baseline: SubgraphSolveOutput,
) -> tuple[CounterfactualSensitivityItem, ...]:
    """Compute independent non-additive counterfactual marginal sensitivities (Section 4.4)."""
    base_cyc = baseline.total_cycles
    base_util = baseline.aggregate_mac_util.eta_eff_engine or 0.0

    experiments: list[tuple[str, MappingIR]] = [
        (
            "Eliminate DDR 1024c Latency Exposure",
            replace(mapping, enable_ddr_latency=False),
        ),
        (
            "Eliminate L1 Efficiency Penalty (eta_L1 -> 1.0)",
            replace(mapping, enable_l1_efficiency=False),
        ),
        (
            "Eliminate Per-Tile Descriptor Overhead",
            replace(mapping, enable_descriptor_overhead=False),
        ),
        (
            "Eliminate Per-Op Startup & Teardown Overhead",
            replace(mapping, enable_op_startup_teardown=False),
        ),
        (
            "Upgrade L1->L0 MDMA Path to Full Macro Port (256 B/c/s)",
            replace(mapping, mdma_bw_override=float(hw.configured_spec.l0_write_bw_bytes)),
        ),
    ]

    items: list[CounterfactualSensitivityItem] = []
    for label, cf_mapping in experiments:
        tmp_reg = EvidenceRegistry()
        cf_out = solve_workload(
            workload=workload,
            hw=hw,
            mapping=cf_mapping,
            run_mode=run_mode,
            assumption_overrides=assumption_overrides,
            registry=tmp_reg,
        )
        cf_util = cf_out.aggregate_mac_util.eta_eff_engine or 0.0
        items.append(
            CounterfactualSensitivityItem(
                loss_source=label,
                marginal_delta_cycles=max(0.0, base_cyc - cf_out.total_cycles),
                marginal_delta_util=max(0.0, cf_util - base_util),
                baseline_cycles=base_cyc,
                counterfactual_cycles=cf_out.total_cycles,
                additive=False,
            )
        )

    items.sort(key=lambda x: (-x.marginal_delta_cycles, x.loss_source))
    return tuple(items)


def classify_primary_bottleneck(solve_out: SubgraphSolveOutput) -> BottleneckLabel:
    """Identify the dominant bottleneck across the solved subgraph."""
    if not solve_out.operator_results:
        return BottleneckLabel.COMPUTE_TENSOR
    heaviest = max(solve_out.operator_results, key=lambda r: r.t_total)
    return heaviest.primary_bottleneck


def build_recommended_profiling_counters(
    bottleneck: BottleneckLabel,
    sensitivity: tuple[CounterfactualSensitivityItem, ...],
) -> tuple[ProfilingCounterRec, ...]:
    """Generate uncertainty-prioritized hardware profiling counter recommendations."""
    recs: list[ProfilingCounterRec] = [
        ProfilingCounterRec(
            counter_name="DDR_RD_WR_BURST_EFF",
            priority=1,
            rationale="Calibrate effective DDR burst bandwidth and Little's Law N_outstanding on NPU-A1.",
            target_subsystem="DDR",
        ),
        ProfilingCounterRec(
            counter_name="L1_BANK_CONFLICT_CYC",
            priority=2,
            rationale="Replace Tier B eta_L1=0.85 [0.75, 0.95] assumption with measured L1 efficiency.",
            target_subsystem="L1_SRAM",
        ),
        ProfilingCounterRec(
            counter_name="HSU_G2_STALL_CYC",
            priority=3,
            rationale="Measure HSU group G2={TAE0..3, DVE} FIFO dispatch and descriptor overhead.",
            target_subsystem="HSU",
        ),
        ProfilingCounterRec(
            counter_name="ESU_WAIT_CYC",
            priority=4,
            rationale="Quantify ESU 16-counter synchronization stall exposure between tiles and operators.",
            target_subsystem="ESU",
        ),
    ]
    if bottleneck in {BottleneckLabel.DISPATCH_LAYOUT_OVERHEAD, BottleneckLabel.COMPUTE_VECTOR_SFU}:
        recs.insert(
            0,
            ProfilingCounterRec(
                counter_name="TRANS_DISPATCH_CYC",
                priority=1,
                rationale="Measure TRANS/VAEC non-MAC execution cycles to resolve TBD engine bounds.",
                target_subsystem="TRANS/VAE",
            ),
        )
    # Re-index priorities deterministically
    return tuple(
        ProfilingCounterRec(
            counter_name=r.counter_name,
            priority=i + 1,
            rationale=r.rationale,
            target_subsystem=r.target_subsystem,
        )
        for i, r in enumerate(recs)
    )
