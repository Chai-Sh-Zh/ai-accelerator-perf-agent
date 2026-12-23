"""MiniCPM5 scenario sweep (Level 1, single core).

Build and validate each full graph shape once. Adjacent MoE layers share the
same mapping and representative routing histogram. Evaluate layer 0 and one
MoE layer and repeat the latter 27 times. Attention is the only context-
dependent segment. Recompute it at every decode step and every prefill chunk,
including the causal diagonal and the full history. Emit both a first-segment
operator trace and the full system schedule with repeated MoE layers compressed.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from functools import cache

from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.attribution import build_recommended_profiling_counters
from perf_agent.engine.coarse_des import DESEvent, DESTask, simulate_tasks, sustained_ddr_rate, workload_tasks
from perf_agent.engine.legality import LegalityChecker, auto_retile_mapping, graph_ddr_footprint_bytes
from perf_agent.engine.moe_attention import decode_step, prefill_bound, routing_summary
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import (
    BottleneckLabel,
    ColdFetchReason,
    EngineType,
    EvidenceRegistry,
    QuantFormat,
    RunMode,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OnlineFifoFusionConfig, OperatorMapping
from perf_agent.ir.result_evidence import OperatorResult

SCENARIO_OVERRIDES = {
    'vae_elem_per_cycle_per_slice': 64,
    'trans_l1_bw_bytes': 64,
    'rvv_fallback_cycles': 'parametric_excluded',
    'w4a16_g128_block_quant_restriction': False,
}
PREFILL_SEQUENCES = (512, 4096, 32768, 131072)
CHUNK_SIZES = (512, 1024, 2048, 4096)
DECODE_BATCHES = (1, 4, 8, 16, 32, 64, 128)
DECODE_CONTEXTS = (1024, 8192, 32768, 131072, 524288)
_TOPOLOGY = load_minicpm5_topology()
_KV_BYTES_LAYER = 2 * _TOPOLOGY.kv_heads * _TOPOLOGY.head_dim * 2


@dataclass(frozen=True)
class _LayerGroup:
    name: str
    copies: int
    layer_cycles: float
    events: tuple[DESEvent, ...]


@dataclass(frozen=True)
class _Segment:
    cycles: float
    read: float
    write: float
    l1: float
    useful: float
    executed: float
    groups: tuple[_LayerGroup, ...]


class _InvalidMapping(ValueError):
    pass


def _grouped_duration(r: OperatorResult, active_experts: int, hw: HardwarePerformanceIR) -> float:
    """Two-buffer steady recurrence. Each group has one startup and drain.

    M1b independently charges prologue + execution + epilogue for each expert.
    Use mean durations for ragged groups, overlapping the *next* prologue and
    previous drain with execution. The DES still charges all R+W traffic.
    """
    a = hw.tier_b_assumptions
    startup = hw.active_tae_startup_cycles
    pro = max(0.0, r.t_prologue / active_experts - startup)
    epi = max(0.0, r.t_epilogue / active_experts - a.tae_op_teardown_cycles)
    steady = r.t_steady / active_experts
    return (startup + pro + (active_experts - 1) * max(pro, steady, epi)
            + steady + epi + a.tae_op_teardown_cycles)


def _active_experts_for_task(task_id: str, graph) -> int:
    """Return the active expert count for a captured MoE layer."""
    spec = graph.moe_spec
    if spec is None:
        return 0
    histogram = spec.execution_histogram(task_id)
    return sum(count > 0 for count in histogram)


def _compile(hw: HardwarePerformanceIR, batch: int, length: int, decode: bool,
             alpha: float, mask: tuple[bool, ...]):
    # A decode template uses exactly one history token. Actual histories
    # replace its attention task and capacity check when evaluated below.
    graph = build_minicpm5_graph(hw, batch=batch, sequence=length, past=int(decode),
                                 alpha=alpha, fusion_mask_7bit=mask)
    mapping = MappingIR(mapping_id='m2_minicpm5', enable_auto_retile=True, fusion_mask_7bit=mask,
                        operator_mappings=tuple(OperatorMapping(
                            op_id=op.op_id, assigned_engine=op.engine_hint, scale_in_l1=True,
                            online_fifo_fusion=OnlineFifoFusionConfig(
                                enabled=mask[5] and op.op_id.endswith('.experts_gate_up')),
                        ) for op in graph.operators))
    mapping, _ = auto_retile_mapping(graph, hw, mapping)
    # Capacity-driven retile may cut a hardware row (e.g. 248 tokens).
    # Round down before validating so the existing L0/L1 fit is preserved.
    align = hw.configured_spec.num_slices * hw.tae_efficiency.m_align_slice
    mapping = replace(mapping, operator_mappings=tuple(
        replace(om, s_tile=om.s_tile // align * align)
        if (op.op_type == 'grouped_linear' or op.op_id.endswith(('.shared_gate', '.shared_up', '.shared_down')))
        and om.s_tile and align <= om.s_tile < op.m_tokens else om
        for op, om in zip(graph.operators, mapping.operator_mappings, strict=True)))
    legality = LegalityChecker().check(graph, hw, mapping, run_mode=RunMode.SCENARIO,
                                      assumption_overrides=SCENARIO_OVERRIDES)
    if not legality.is_legal:
        raise _InvalidMapping(', '.join(sorted({d.code for d in legality.diagnostics})))
    ops = tuple(op for op in graph.operators if not op.op_id.startswith('layer_')
                or op.op_id.startswith(('layer_00.', 'layer_01.')))
    ids = {op.op_id for op in ops}
    edges = tuple(replace(e, src_op=e.src_op.replace('layer_27.', 'layer_01.'))
                  for e in graph.edges if e.dst_op in ids)
    representative = replace(graph, operators=ops, edges=edges,
                             expected_total_params=sum(op.effective_param_count for op in ops))
    solved = solve_workload(workload=representative, hw=hw, mapping=mapping,
                            run_mode=RunMode.SCENARIO, assumption_overrides=SCENARIO_OVERRIDES,
                            registry=EvidenceRegistry())
    results = {r.op_id: r for r in solved.operator_results}
    tasks = {'embedding': [], 'dense': [], 'moe': [], 'head': []}

    def layer_group(name):
        if name.startswith('layer_00.'):
            return 'dense'
        if name.startswith('layer_01.'):
            return 'moe'
        return 'embedding' if name == 'embedding' else 'head'

    for task in workload_tasks(representative, solved.operator_results, mapping):
        group = layer_group(task.task_id)
        # A layer boundary is a barrier. Only local predecessors enter its queue.
        deps = tuple(p for p in task.predecessors if layer_group(p) == group)
        result = results[task.task_id]
        duration = result.t_total
        if result.op_type == 'grouped_linear':
            count = _active_experts_for_task(task.task_id, graph)
            duration = _grouped_duration(result, count, hw)
        tasks[group].append(replace(task, predecessors=deps, duration_cycles=duration))
    # Issue router GEMM before Shared, so its score/dispatch chain can run
    # concurrently with Shared GEMMs. Both matrix branches still share G2.
    moe = tasks['moe']
    shared = next(i for i, task in enumerate(moe) if task.task_id.endswith('.shared_gate'))
    router = next(i for i, task in enumerate(moe) if task.task_id.endswith('.router'))
    end = next(i for i, task in enumerate(moe) if task.task_id.endswith('.dispatch')) + 1
    tasks['moe'] = moe[:shared] + moe[router:end] + moe[shared:router] + moe[end:]
    return tasks, results, graph_ddr_footprint_bytes(graph) - graph.extra_ddr_footprint_bytes


def _attention(task: DESTask, hw: HardwarePerformanceIR, batch: int, length: int, past: int,
               decode: bool, gated: bool) -> tuple[list[DESTask], float, float]:
    """GQA grouped by KV head, with equal-duration slices set by the longest partition."""
    t = _TOPOLOGY
    slices = hw.configured_spec.num_slices
    grouped_m = t.query_heads // t.kv_heads
    matrix_peak = hw.theoretical_peak.core_tae_peak_macs(QuantFormat.W16A16)
    pairs = length * past + length * (length + 1) // 2
    issued_pairs = math.ceil(pairs / slices) * slices if decode else pairs
    mac_factor = 2 * batch * grouped_m * t.kv_heads * t.head_dim
    useful = pairs * mac_factor / matrix_peak
    executed = issued_pairs * mac_factor / matrix_peak
    # Replace the single history token used for the decode template.
    history = batch * (past - int(decode)) * _KV_BYTES_LAYER
    partial = batch * t.query_heads * (t.head_dim + 2) * 4 * slices if decode else 0
    matrix = replace(task, engine=EngineType.TAE, vae_mode=0, duration_cycles=executed,
                     ddr_read_bytes=task.ddr_read_bytes + history,
                     l1_bytes=task.l1_bytes + 2 * (history - partial),
                     cold_fetch=ColdFetchReason.INDIRECT_DEREF_COLD_FETCH if decode else task.cold_fetch)
    # Expose online softmax after matrix service, preserving the M1b
    # conservative serialized SFU policy. Mode 5 bypasses ESU.
    vec_ops = batch * t.query_heads * (4 * pairs + (5 * length * t.head_dim if gated else 0))
    if decode:
        vec_ops += batch * t.query_heads * (slices - 1) * (2 * t.head_dim + 2)
    vec = DESTask(task.task_id + '.softmax_lse', EngineType.VAE,
                  vec_ops / (SCENARIO_OVERRIDES['vae_elem_per_cycle_per_slice'] * slices),
                  (task.task_id,), l1_bytes=2 * partial, vae_mode=5)
    return [matrix, vec], useful, executed


def _schedule(hw, tasks, results, batch, length, past, decode, mask, include_head):
    total = read = write = l1 = useful = executed = 0.0
    groups = []
    for group, template in tasks.items():
        if group == 'head' and not include_head:
            continue
        copies = _TOPOLOGY.layers - 1 if group == 'moe' else 1
        work = []
        for task in template:
            if task.task_id.endswith('.attention'):
                attn, eff, padded = _attention(task, hw, batch, length, past, decode, mask[3])
                work.extend(attn)
            else:
                eff, padded = results[task.task_id].t_useful_compute, results[task.task_id].t_tae_executed
                if any(p.endswith('.attention') for p in task.predecessors):
                    task = replace(task, predecessors=tuple(p + '.softmax_lse' if p.endswith('.attention') else p
                                                            for p in task.predecessors))
                work.append(task)
            useful += copies * eff
            executed += copies * padded
        schedule = simulate_tasks(work, hw)
        groups.append(_LayerGroup(group, copies, schedule.makespan, schedule.events))
        total += schedule.makespan * copies
        read += schedule.ddr_read_bytes * copies
        write += schedule.ddr_write_bytes * copies
        l1 += schedule.l1_bytes * copies
    return _Segment(total, read, write, l1, useful, executed, tuple(groups))


def _representative_trace(segment: _Segment) -> list[dict]:
    """Retain the original, single-copy timeline for cross-point comparisons."""
    timeline = []
    offset = 0.0
    for group in segment.groups:
        timeline.extend({**asdict(e), 'start': e.start + offset, 'end': e.end + offset,
                         'layer': group.name if group.name in ('moe', 'dense') else 'io'} for e in group.events)
        offset += group.layer_cycles
    return timeline


def _system_timeline(segments: list[_Segment], first_past: int, length: int) -> dict:
    """Absolute barrier intervals and layer-local DES events for every chunk or step.

    Reuse event metadata only when order, blockers and criticality all match.
    This keeps each segment's own timing without duplicating 27 MoE schedules.
    Compute prefix boundaries with the same summation as prediction_cycles.
    """
    templates = []
    template_index = {}
    intervals = []
    durations = []
    start = 0.0
    for i, segment in enumerate(segments):
        durations.append(segment.cycles)
        end = math.fsum(durations)
        groups = []
        offset = 0.0
        for group in segment.groups:
            key = tuple((e.op_id, e.engine, e.blocked_by, e.critical) for e in group.events)
            if key not in template_index:
                template_index[key] = len(templates)
                templates.append([dict(op_id=e.op_id, engine=e.engine, blocked_by=e.blocked_by,
                                       critical=e.critical) for e in group.events])
            left = start + offset
            offset += group.layer_cycles * group.copies
            groups.append(dict(name=group.name, copies=group.copies, start=left,
                               end=end if offset == segment.cycles else start + offset,
                               layer_cycles=group.layer_cycles, template=template_index[key],
                               times=[[e.start, e.end] for e in group.events]))
        intervals.append(dict(index=i + 1, past_tokens=first_past + i * length, query_tokens=length,
                              start=start, end=end, groups=groups))
        start = end
    return dict(templates=templates, segments=intervals)


def scan_grid(hw: HardwarePerformanceIR, *, alpha: float = 1.0,
              fusion_mask: str = '1111111') -> list[dict]:
    """Evaluate the 56 frozen scenario points in fixed order.

    Single-step Decode L includes the current token (decode_step convention).
    The separate B=1 accumulation row starts after L0 existing tokens and
    generates 128 more. Keep infeasible cells to preserve the rectangular grid.
    Template and segment caches belong to this call, isolating each hardware,
    routing and fusion configuration from every other scan.
    """
    routing_summary(1, alpha, hw=hw)  # validate before building any templates
    if not isinstance(fusion_mask, str) or len(fusion_mask) != 7 or set(fusion_mask) - {'0', '1'}:
        raise ValueError('fusion_mask must be a seven-bit string')
    mask = tuple(bit == '1' for bit in fusion_mask)

    @cache
    def compile_shape(batch, length, decode):
        return _compile(hw, batch, length, decode, alpha, mask)

    @cache
    def segment(batch, length, past, decode, head):
        tasks, results, _ = compile_shape(batch, length, decode)
        return _schedule(hw, tasks, results, batch, length, past, decode, mask, head)

    def point(batch, sequence, chunk, context, output):
        decode = bool(output)
        length = 1 if decode else min(sequence, chunk)
        row = dict(phase='decode' if decode else 'prefill', batch=batch, sequence=sequence,
                   chunk_size=chunk, effective_chunk_size=0 if decode else length,
                   context=context, output_tokens=output, verdict='INVALID', coverage_tag='extrapolated',
                   prediction_cycles=None, bound_cycles=None, bottleneck='', diagnostics=[],
                   timeline=[], system_timeline={}, step_cycles=[], ddr_read_bytes=None, ddr_write_bytes=None,
                   l1_bytes=None, useful_cycles=None, executed_cycles=None,
                   recommended_profiling_counters=[], best_chunk=False)
        # Decode single-step and accumulation have different input conventions.
        first_past = context - 1 if output == 1 else context
        last = first_past + output if decode else sequence
        if last > 524288:
            row['diagnostics'].append('CONTEXT_WINDOW_EXCEEDED')
            return row
        try:
            _, _, base_bytes = compile_shape(batch, length, decode)
        except _InvalidMapping as exc:
            row['diagnostics'].extend(str(exc).split(', '))
            return row
        kv_bytes = batch * last * _TOPOLOGY.layers * _KV_BYTES_LAYER
        if base_bytes + kv_bytes > hw.configured_spec.ddr_capacity_bytes:
            row['diagnostics'].append('DDR_CAPACITY_OOM')
            return row
        if decode:
            segments = [segment(batch, 1, past, True, True)
                        for past in range(first_past, last)]
            bound = math.fsum(decode_step(batch, past + 1, alpha, hw=hw)['physical_abs_lb_cycles']
                              for past in range(first_past, last))
            row['step_cycles'] = [s.cycles for s in segments]
            history_bytes = math.fsum(batch * past * _TOPOLOGY.layers * _KV_BYTES_LAYER
                                      for past in range(first_past, last))
        else:
            # The fixed powers-of-two grid only has full chunks after clamping.
            segments = [segment(batch, length, start, False, start + length == sequence)
                        for start in range(0, sequence, length)]
            bounds = prefill_bound(batch, sequence, chunk_size=length, alpha=alpha, hw=hw)
            bound = bounds['physical_abs_lb_cycles']
            history_bytes = bounds['traffic_ledger']['logical']['KV_read']
        total = math.fsum(s.cycles for s in segments)
        read = math.fsum(s.read for s in segments)
        write = math.fsum(s.write for s in segments)
        l1 = math.fsum(s.l1 for s in segments)
        useful = math.fsum(s.useful for s in segments)
        executed = math.fsum(s.executed for s in segments)
        if not 0 < bound <= total or not 0 < useful <= executed <= total:
            raise ArithmeticError('Sweep prediction violates physical or utilization bounds')
        # Resource with the highest normalized service demand over all chunks/steps.
        ddr_label = (BottleneckLabel.STEADY_DDR_KV if history_bytes > read - history_bytes
                     else BottleneckLabel.STEADY_DDR_WEIGHT)
        compute_label = (BottleneckLabel.LOAD_IMBALANCE_ALIGNMENT if executed - useful > useful
                         else BottleneckLabel.COMPUTE_TENSOR)
        demand = {compute_label: executed, ddr_label: (read + write) / sustained_ddr_rate(hw),
                  BottleneckLabel.STEADY_L1L0: l1 / (hw.configured_spec.l1_bw_bytes * hw.active_eta_l1)}
        primary = max(demand, key=demand.get)
        counters = build_recommended_profiling_counters(primary, ())
        row.update(verdict='COMPLETE', prediction_cycles=total, bound_cycles=bound,
                   bottleneck=primary.value, timeline=_representative_trace(segments[0]),
                   system_timeline=_system_timeline(segments, first_past if decode else 0, length),
                   ddr_read_bytes=read, ddr_write_bytes=write, l1_bytes=l1,
                   useful_cycles=useful, executed_cycles=executed,
                   recommended_profiling_counters=[rec.counter_name for rec in counters])
        return row

    rows = []
    for sequence in PREFILL_SEQUENCES:
        candidates = [point(1, sequence, chunk, 0, 0) for chunk in CHUNK_SIZES]
        valid = [r for r in candidates if r['verdict'] == 'COMPLETE']
        if valid:
            best = min(valid, key=lambda r: (r['prediction_cycles'], r['chunk_size']))
            best['best_chunk'] = True
        rows.extend(candidates)
    for batch in DECODE_BATCHES:
        rows.extend(point(batch, 1, 0, context, 1) for context in DECODE_CONTEXTS)
    rows.extend(point(1, 1, 0, context, 128) for context in DECODE_CONTEXTS)
    return rows
