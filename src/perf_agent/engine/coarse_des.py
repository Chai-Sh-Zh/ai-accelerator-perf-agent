"""Single-core event simulation for operator/tile tasks in HSU submission order.

A task's private pipeline (possibly the existing nested-tile prediction) and
its traffic run concurrently. Memory ports use a fluid round-robin model.
Bus service ends as soon as the bytes are transferred. A task retires only
when both its private pipeline and its transfers are complete. This avoids
charging uncontended memory time twice when reusing an analytical result.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, replace

from perf_agent.engine.lower_bounds import compute_littles_law_ddr_cycles
from perf_agent.ir.base import ColdFetchReason, EngineType
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.result_evidence import OperatorResult
from perf_agent.ir.workload import WorkloadIR


@dataclass(frozen=True)
class DESTask:
    task_id: str
    engine: EngineType
    duration_cycles: float
    predecessors: tuple[str, ...] = ()
    ddr_read_bytes: float = 0.0
    ddr_write_bytes: float = 0.0
    l1_bytes: float = 0.0
    esu_counters: int = 1
    vae_mode: int = 0
    cold_fetch: ColdFetchReason = ColdFetchReason.NONE

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id or not isinstance(self.engine, EngineType):
            raise ValueError('Expected task ID and an EngineType')
        if type(self.esu_counters) is not int or self.esu_counters < 0:
            raise ValueError('Invalid ESU counter count')
        if not isinstance(self.cold_fetch, ColdFetchReason):
            raise ValueError('Invalid cold-fetch reason')
        for demand in (self.duration_cycles, self.ddr_read_bytes, self.ddr_write_bytes, self.l1_bytes):
            if type(demand) not in (int, float) or not math.isfinite(demand) or demand < 0:
                raise ValueError('Task durations and traffic must be finite and non-negative')


@dataclass(frozen=True)
class DESEvent:
    op_id: str
    engine: str
    start: float
    end: float
    blocked_by: str | None
    critical: bool = False


@dataclass(frozen=True)
class CoarseDESResult:
    makespan: float
    events: tuple[DESEvent, ...]
    critical_path: tuple[str, ...]
    ddr_read_bytes: float
    ddr_write_bytes: float
    l1_bytes: float


@dataclass
class _Active:
    task: DESTask
    start: float
    private_end: float
    ddr: float
    l1: float
    counters: int
    blocker: str | None
    ddr_ready: float


def sustained_ddr_rate(hw: HardwarePerformanceIR) -> float:
    """Shared read/write throughput limited by port rate and in-flight bytes."""
    cfg = hw.configured_spec
    inflight = hw.active_ddr_n_outstanding * hw.tier_b_assumptions.ddr_req_bytes_default
    latency = hw.active_ddr_latency_cycles
    return min(hw.active_ddr_bw_eff, cfg.ddr_bw_bytes,
               inflight / latency if latency else math.inf)


def simulate_tasks(tasks: Iterable[DESTask], hw: HardwarePerformanceIR) -> CoarseDESResult:
    """Return a deterministic schedule or raise ValueError on invalid/blocked command streams.

    A group can dispatch the next command once its head starts. G2 also
    serializes execution. TAE and VAE each reserve all slices as a unit.
    Critical path follows the actual last release (dependency, engine, ESU
    or FIFO) for each start, including transfer contention in event lengths.
    """
    tasks = tuple(tasks)
    ids = {t.task_id for t in tasks}
    if len(ids) != len(tasks):
        raise ValueError('Duplicate task ID')
    cfg = hw.configured_spec
    # Free counters in order of release. The last counter required for a
    # launch identifies the actual ESU blocker, even with simultaneous ends.
    counters = deque([(0.0, None)] * hw.esu_spec.num_counters)
    groups = {member: group for group, members in hw.hsu_spec.dispatch_groups.items() for member in members}
    groups.update({'TAE': 'G2', 'DVE': 'G2', 'VAE': 'G3'})
    queues: dict[str, deque[DESTask]] = defaultdict(deque)
    for task in tasks:
        if any(dep not in ids for dep in task.predecessors):
            raise ValueError(f'{task.task_id}: unknown predecessor')
        engine = task.engine.value
        group = groups.get(engine, groups.get(engine + '0', engine))
        queues[group].append(task)
    rate_ddr = sustained_ddr_rate(hw)
    rate_l1 = cfg.l1_bw_bytes * min(hw.active_eta_l1, 1.0)
    if not all(math.isfinite(rate) and rate > 0 for rate in (rate_l1, rate_ddr)):
        raise ValueError('Positive bus rates required')
    active: dict[str, _Active] = {}
    finished: dict[str, DESEvent] = {}
    released: dict[str, str] = {}
    now = 0.0
    last_release = None
    while len(finished) < len(tasks):
        for group, queue in queues.items():
            fifo_blocker = None
            while queue:
                task = queue[0]
                resource = 'G2' if group == 'G2' else task.engine.value
                count = (0 if task.engine == EngineType.VAE and task.vae_mode in hw.esu_spec.vae_bypass_operator_modes
                         else task.esu_counters)
                if count > hw.esu_spec.num_counters:
                    raise ValueError(f'{task.task_id}: ESU capacity exceeded')
                if resource in active or len(counters) < count or any(dep not in finished for dep in task.predecessors):
                    break
                queue.popleft()
                blocker = next((dep for dep in task.predecessors if finished[dep].end == now), None)
                previous = released.get(resource)
                if previous and finished[previous].end == now:
                    blocker = blocker or previous
                for _ in range(count):
                    freed_at, owner = counters.popleft()
                    if freed_at == now:
                        blocker = blocker or owner
                # Independent commands behind a stalled FIFO head inherit its
                # launch constraint even if they use different engines.
                blocker = blocker or fifo_blocker
                fifo_blocker = blocker
                ddr_ready = now
                ddr = task.ddr_read_bytes + task.ddr_write_bytes
                duration = task.duration_cycles
                if task.cold_fetch != ColdFetchReason.NONE and task.ddr_read_bytes:
                    cold = compute_littles_law_ddr_cycles(
                        b_tile_ddr=task.ddr_read_bytes, bw_ddr_eff=hw.active_ddr_bw_eff,
                        l_ddr=hw.active_ddr_latency_cycles, b_req=hw.tier_b_assumptions.ddr_req_bytes_default,
                        n_outstanding=hw.active_ddr_n_outstanding, cold_fetch_reason=task.cold_fetch)
                    if task.ddr_read_bytes > cold.in_flight_cap_bytes:
                        # A long dependent burst waits for the first response.
                        # Other streams may use the port during the latency.
                        ddr_ready += hw.active_ddr_latency_cycles
                    else:
                        duration = max(duration, cold.t_ddr_bus_cycles)
                active[resource] = _Active(task, now, now + duration, ddr, task.l1_bytes, count, blocker,
                                           ddr_ready)
        if not active:
            raise ValueError('Cyclic dependency or HSU FIFO head-of-line deadlock')
        # A bus completion changes the other clients' shares, even if the
        # corresponding engine is still running its private pipeline.
        ddr_share = rate_ddr / max(1, sum(a.ddr > 0 and a.ddr_ready <= now for a in active.values()))
        l1_share = rate_l1 / max(1, sum(a.l1 > 0 for a in active.values()))
        dt = math.inf
        for a in active.values():
            if a.ddr:
                dt = min(dt, a.ddr / ddr_share if a.ddr_ready <= now else a.ddr_ready - now)
            if a.l1:
                dt = min(dt, a.l1 / l1_share)
            if not a.ddr and not a.l1:
                dt = min(dt, max(0.0, a.private_end - now))
        previous_time = now
        now += dt
        for resource, a in tuple(active.items()):
            if a.ddr_ready <= previous_time:
                a.ddr = 0.0 if a.ddr / ddr_share <= dt else max(0.0, a.ddr - dt * ddr_share)
            a.l1 = 0.0 if a.l1 / l1_share <= dt else max(0.0, a.l1 - dt * l1_share)
            if a.ddr or a.l1 or now < a.private_end:
                continue
            del active[resource]
            released[resource] = a.task.task_id
            counters.extend([(now, a.task.task_id)] * a.counters)
            last_release = a.task.task_id
            finished[last_release] = DESEvent(last_release, a.task.engine.value, a.start, now, a.blocker)
    critical = []
    while last_release is not None:
        critical.append(last_release)
        last_release = finished[last_release].blocked_by
    for name in critical:
        finished[name] = replace(finished[name], critical=True)
    return CoarseDESResult(now, tuple(sorted(finished.values(), key=lambda e: e.start)),
                           tuple(reversed(critical)), math.fsum(t.ddr_read_bytes for t in tasks),
                           math.fsum(t.ddr_write_bytes for t in tasks), math.fsum(t.l1_bytes for t in tasks))


def workload_tasks(workload: WorkloadIR, operator_results: Iterable[OperatorResult],
                   mapping: MappingIR | None = None) -> tuple[DESTask, ...]:
    """Convert a validated analytical solve to a stream, folding zero-cost tensor views."""
    results = tuple(operator_results)
    by_id = {r.op_id: r for r in results}
    op_ids = {op.op_id for op in workload.operators}
    if len(by_id) != len(results) or set(by_id) != op_ids:
        raise ValueError('Expected exactly one analytical result per operator')
    incoming = defaultdict(list)
    for edge in workload.edges:
        if edge.src_op in op_ids and edge.dst_op in op_ids:
            incoming[edge.dst_op].append(edge.src_op)
    tasks = []
    aliases = {}
    for op in workload.operators:
        oid = op.op_id
        deps = tuple(dict.fromkeys(aliases.get(p, p) for p in incoming[oid]))
        if op.op_type in {'split_view', 'last_token_view'}:
            if len(deps) != 1:
                raise ValueError(f'{oid}: expected one source for tensor view')
            aliases[oid] = deps[0]
            continue
        result = by_id[oid]
        if op.engine_hint.value != result.engine:
            raise ValueError(f'{oid}: operator result has an inconsistent engine')
        tasks.append(DESTask(
            oid, op.engine_hint, result.t_total, deps, result.ddr_read_bytes, result.ddr_write_bytes,
            result.traffic_ledger.l4_link_bytes.get('L1', 0.0),
            mapping.mapping_for(oid).scheduling.esu_counters_used if mapping else 1,
            op.vae_operator_mode, ColdFetchReason.NONE if op.is_mac_op else op.cold_fetch_reason))
    return tuple(tasks)


def schedule_workload(workload: WorkloadIR, hw: HardwarePerformanceIR,
                      operator_results: Iterable[OperatorResult], mapping: MappingIR | None = None
                      ) -> CoarseDESResult:
    """Schedule solved operators in WorkloadIR order, treating external inputs as ready."""
    return simulate_tasks(workload_tasks(workload, operator_results, mapping), hw)
