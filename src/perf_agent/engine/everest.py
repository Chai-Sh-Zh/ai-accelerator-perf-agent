"""Independent RTL task scheduling for the frozen raw-W4 overlap scope."""

from dataclasses import dataclass, replace
from math import ceil

from perf_agent.engine.legality import LegalityChecker
from perf_agent.ir.base import QuantFormat
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import WorkloadIR


@dataclass(frozen=True)
class TaskConfig:
    positions: int
    l0_passes: int
    l1_passes: int
    odma_bw: float
    dispatch: float
    start: float
    mac: float
    fetch: float
    post: float
    response: float


def solve_task(
    workload: WorkloadIR,
    hw: HardwarePerformanceIR,
    policy: MappingIR,
    config: TaskConfig,
) -> tuple[dict[str, float | str], OperatorMapping]:
    """Schedule one continuous TAE task, evaluating both legal residency orders."""
    if hw.profile_id != "everest_rtl_2slice" or len(workload.operators) != 1:
        raise ValueError("Frozen two-slice overlap scope required")
    op = workload.operators[0]
    if op.quant_format != QuantFormat.W4A16_RAW:
        raise ValueError("Raw W4A16 required")
    m, k, n = op.m_tokens, op.k_dim, op.n_dim
    slices = hw.configured_spec.num_slices
    positions = config.positions
    mc = mk = 64
    l0 = hw.configured_spec.l0_size_bytes
    l1 = hw.configured_spec.l1_size_bytes
    act_ring = 2 * config.l0_passes * positions * mc * 2
    wgt_ring = 2 * config.l0_passes * mc * mk / 2
    if act_ring + wgt_ring > l0:
        raise ValueError("L0 streaming ring exceeds capacity")
    mt, nt, kt = ceil(m / positions), ceil(n / mk), ceil(k / mc)
    tiles = ceil(mt * nt / slices)
    n_slice = ceil(nt / slices)
    rows = m / mt
    act, weight, output = m * k * 2, k * n / 2, m * n * 2
    act_tile, wgt_tile = rows * k * 2, k * mk / 2
    act_window_tile = positions * k * 2
    kslice = config.l1_passes * mc * mk * slices / 2
    window = min(mt, max(1, (l1 - 2 * kslice) // act_window_tile))
    act_l1 = min(act, window * act_window_tile)
    weight_reads = 1 if weight <= l1 - act_l1 else ceil(mt / window)
    act_reads_b = (
        1
        if act <= l1 - k * mk * slices / 2
        else max(1, ceil(weight / max(k * mk * slices / 2, l1 - 2 * act_window_tile)))
    )
    a_act = act_tile / n_slice if act_tile + wgt_ring <= l0 else act_tile
    a_wgt = wgt_tile / mt if weight / slices + act_ring <= l0 else wgt_tile
    b_act = act_tile / n_slice if act + wgt_ring <= l0 else act_tile
    b_wgt = wgt_tile / mt if wgt_tile + act_ring <= l0 else wgt_tile
    bw0 = hw.configured_spec.effective_mdma_l0_write_bw
    bw1 = bw0

    def mdma(activation_bytes: float, weight_bytes: float) -> float:
        shared_bytes = min(activation_bytes, weight_bytes)
        remaining_bytes = max(activation_bytes, weight_bytes) - shared_bytes
        return shared_bytes / bw1 + remaining_bytes / (bw0 + bw1)

    issue = positions * kt
    out = rows * ceil(min(n, mk) * 2 / config.odma_bw)
    tail = config.mac + config.fetch + config.post + out + config.response
    core = config.start + issue + max(0, tiles - 1) * max(issue, out) + tail
    ddr_bw = hw.theoretical_peak.ddr_bw_bytes_per_cycle
    can_stream = (act + weight) / ddr_bw <= core
    lead = 1 if can_stream else max(1, ceil((kslice / ddr_bw) / (positions * config.l1_passes)))
    first_act = min(act_l1, act_l1 * config.l1_passes / kt) if can_stream else act_l1
    startup = config.dispatch + min(first_act + lead * kslice, act + weight) / ddr_bw
    choices = []
    for strategy, ar, wr, ma, mw in (
        ("A", 1, weight_reads, a_act, a_wgt),
        ("B", act_reads_b, 1, b_act, b_wgt),
    ):
        dma_tile = mdma(ma, mw)
        tae = config.start + issue + max(0, tiles - 1) * max(issue, out, dma_tile) + tail
        read = ar * act + wr * weight
        ddr = (read + output) / ddr_bw
        compute, memory = startup + tae, config.dispatch + ddr + positions + tail
        choices.append(
            dict(
                strategy="A_act_outer" if strategy == "A" else "B_wgt_outer",
                act_reads=ar,
                weight_reads=wr,
                tae_cycles=tae,
                mdma_cycles=slices * tiles * dma_tile,
                ddr_cycles=ddr,
                ddr_read_bytes=read,
                ddr_write_bytes=output,
                startup_cycles=startup,
                drain_cycles=tail,
                compute_cycles=compute,
                memory_cycles=memory,
                total_cycles=max(compute, memory),
                tiles_per_slice=tiles,
                issue_cycles=tiles * issue,
            )
        )
    result = min(choices, key=lambda x: x["total_cycles"])
    # The four ablations affect independently attributable native overheads.
    extra = 0.0
    if policy.enable_descriptor_overhead:
        extra += (
            hw.configured_spec.tae_description_size_bytes / hw.configured_spec.slice_link_bw_bytes * tiles
        )
    if policy.enable_ddr_latency:
        extra += hw.configured_spec.ddr_latency_cycles
    if policy.enable_l1_efficiency:
        extra += result["mdma_cycles"] * (1 / hw.active_eta_l1 - 1)
    if policy.enable_op_startup_teardown:
        extra += config.start + tail
    result["total_cycles"] += extra
    tile = OperatorMapping(
        op_id=op.op_id,
        s_tile=min(m, positions),
        k_tile=min(k, mc * config.l0_passes),
        l0_tile_n=mk,
        l1_tile_n=mk,
    )
    legal = LegalityChecker().check(workload, hw, replace(policy, operator_mappings=(tile,)))
    if not legal.is_legal:
        raise ValueError(legal.diagnostics)
    return result, tile
