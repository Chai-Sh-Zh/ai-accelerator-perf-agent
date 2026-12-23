"""Level 2 simulation using a frozen arrival trace and exact per-batch timing table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from perf_agent.ir.base import CoverageTag, ResultVerdict, sha256_obj


def _integer(value: int, label: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


@dataclass(frozen=True)
class Request:
    """Prefill yields the first token. decode_steps counts subsequent forward passes."""

    request_id: str
    arrival_ns: int
    prompt_tokens: int
    decode_steps: int
    prefix_id: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.request_id, "request_id")
        _integer(self.arrival_ns, "arrival_ns", 0)
        _integer(self.prompt_tokens, "prompt_tokens")
        _integer(self.decode_steps, "decode_steps", 0)
        if self.prefix_id is not None:
            _identifier(self.prefix_id, "prefix_id")


@dataclass(frozen=True)
class Scheduler:
    policy: str
    max_batch_size: int
    kv_capacity_bytes: int
    kv_bytes_per_token: int
    pinned_prefixes: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if self.policy != "fifo_prefill_first":
            raise ValueError("Only fifo_prefill_first scheduling is supported")
        _integer(self.max_batch_size, "max_batch_size")
        _integer(self.kv_capacity_bytes, "kv_capacity_bytes")
        _integer(self.kv_bytes_per_token, "kv_bytes_per_token")
        ids = set()
        for key, tokens in self.pinned_prefixes:
            _identifier(key, "prefix_id")
            _integer(tokens, "prefix_tokens")
            if key in ids:
                raise ValueError(f"Duplicate pinned prefix {key}")
            ids.add(key)


@dataclass(frozen=True)
class StepTiming:
    phase: str
    query_tokens: tuple[int, ...]
    past_tokens: tuple[int, ...]
    duration_ns: int

    def __post_init__(self) -> None:
        if self.phase not in ("prefill", "decode"):
            raise ValueError("Unknown phase")
        if not self.query_tokens or len(self.query_tokens) != len(self.past_tokens):
            raise ValueError("Query and past shape vectors must have the same nonzero length")
        for query, past in zip(self.query_tokens, self.past_tokens, strict=True):
            _integer(query, "query_tokens")
            _integer(past, "past_tokens", 0)
            if self.phase == "decode" and (query != 1 or not past):
                raise ValueError("Decode requires one token and a nonempty context per request")
        _integer(self.duration_ns, "duration_ns")


@dataclass(frozen=True)
class ServingScenario:
    source_id: str
    scheduler: Scheduler
    arrivals: tuple[Request, ...]
    timings: tuple[StepTiming, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ServingScenario:
        """Read the JSON contract. Missing shapes, timing and policy have no inferred defaults."""
        try:
            raw = dict(payload)
            scheduler = dict(raw.pop("scheduler"))
            prefixes = scheduler.pop("pinned_prefixes")
            if not isinstance(prefixes, dict):
                raise ValueError("pinned_prefixes must map ids to token counts")
            arrivals = tuple(Request(**r) for r in raw.pop("arrivals"))
            timings = tuple(StepTiming(**{**t, "query_tokens": tuple(t["query_tokens"]),
                                         "past_tokens": tuple(t["past_tokens"])}) for t in raw.pop("timings"))
            return cls(scheduler=Scheduler(pinned_prefixes=tuple(sorted(prefixes.items())), **scheduler),
                       arrivals=arrivals, timings=timings, **raw)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid serving input ({exc})") from exc


def _quantiles(samples: list[int | float]) -> dict[str, int | float | None]:
    ordered = sorted(samples)
    return {f"p{p}": ordered[(p * len(ordered) - 1) // 100] if ordered else None for p in (50, 95, 99)}


def simulate_serving(scenario: ServingScenario) -> dict[str, Any]:
    """Reconsider admission after every batch, retaining active decode KV between steps.

    Reserve all future private KV at admission so that a batch can always drain.
    Prefixes are pinned throughout and count once against physical capacity.
    Tied arrivals preserve input order. A waiting request cannot bypass a blocked head.
    """
    _identifier(scenario.source_id, "source_id")
    scheduler, arrivals = scenario.scheduler, scenario.arrivals
    if not arrivals or len({r.request_id for r in arrivals}) != len(arrivals):
        raise ValueError("A nonempty arrival trace with unique request ids is required")
    if any(a.arrival_ns > b.arrival_ns for a, b in zip(arrivals, arrivals[1:], strict=False)):
        raise ValueError("Arrivals must be in nondecreasing time order")
    times = {(t.phase, t.query_tokens, t.past_tokens): t.duration_ns for t in scenario.timings}
    if len(times) != len(scenario.timings):
        raise ValueError("Duplicate timing shape")

    prefixes = dict(scheduler.pinned_prefixes)
    token_bytes = scheduler.kv_bytes_per_token
    pinned = sum(prefixes.values()) * token_bytes
    cached, private = {}, {}
    for r in arrivals:
        if r.prefix_id is not None and r.prefix_id not in prefixes:
            raise ValueError(f"Missing pinned prefix {r.prefix_id}")
        cached[r] = prefixes[r.prefix_id] if r.prefix_id is not None else 0
        if cached[r] >= r.prompt_tokens:
            raise ValueError("A cached prefix must leave at least one token for prefill logits")
        private[r] = (r.prompt_tokens - cached[r] + r.decode_steps) * token_bytes
        if pinned + private[r] > scheduler.kv_capacity_bytes:
            raise ValueError(f"Insufficient KV capacity for {r.request_id}")

    active: list[Request] = []
    steps = dict.fromkeys(arrivals, 0)
    starts: dict[Request, int] = {}
    first: dict[Request, int] = {}
    ends: dict[Request, int] = {}
    events = []
    now = arrivals[0].arrival_ns
    cursor = 0
    reserved = pinned
    while cursor < len(arrivals) or active:
        if not active:
            now = max(now, arrivals[cursor].arrival_ns)
        admitted = []
        # A free slot can admit a new prompt between any two decode iterations.
        while cursor < len(arrivals) and len(active) < scheduler.max_batch_size:
            r = arrivals[cursor]
            if r.arrival_ns > now or reserved + private[r] > scheduler.kv_capacity_bytes:
                break
            admitted.append(r)
            active.append(r)
            reserved += private[r]
            cursor += 1
        batch = admitted or active.copy()
        phase = "prefill" if admitted else "decode"
        query = tuple(r.prompt_tokens - cached[r] if admitted else 1 for r in batch)
        past = tuple(cached[r] if admitted else r.prompt_tokens + steps[r] for r in batch)
        duration = times.get((phase, query, past))
        if duration is None:
            raise ValueError(f"Missing {phase} duration_ns for query_tokens={query}, past_tokens={past}")
        end = now + duration
        for r in batch:
            if admitted:
                starts[r], first[r] = now, end
            else:
                steps[r] += 1
        live = pinned + token_bytes * sum(r.prompt_tokens - cached[r] + steps[r] for r in active)
        events.append(dict(phase=phase, request_ids=[r.request_id for r in batch],
                           start_ns=now, end_ns=end, query_tokens=query, past_tokens=past,
                           kv_live_bytes=live, kv_reserved_bytes=reserved, coverage_tag=CoverageTag.EXTRAPOLATED))
        for r in batch:
            if steps[r] == r.decode_steps:
                ends[r] = end
                reserved -= private[r]
        active = [r for r in active if r not in ends]
        now = end

    requests = [dict(request_id=r.request_id, arrival_ns=r.arrival_ns, start_ns=starts[r],
                     first_token_ns=first[r], completion_ns=ends[r], cached_tokens=cached[r],
                     queue_ns=starts[r] - r.arrival_ns, ttft_ns=first[r] - r.arrival_ns,
                     latency_ns=ends[r] - r.arrival_ns, output_tokens=1 + r.decode_steps,
                     avg_tpot_ns=(ends[r] - first[r]) / r.decode_steps if r.decode_steps else None,
                     coverage_tag=CoverageTag.EXTRAPOLATED) for r in arrivals]
    quantiles = {key: _quantiles([row[key] for row in requests if row[key] is not None])
                 for key in ("queue_ns", "ttft_ns", "latency_ns", "avg_tpot_ns")}
    span = now - arrivals[0].arrival_ns
    summary = dict(request_count=len(arrivals), makespan_ns=span, quantile_method="nearest_rank",
                   output_tokens_per_s=sum(row["output_tokens"] for row in requests) * 1e9 / span,
                   peak_kv_live_bytes=max(event["kv_live_bytes"] for event in events),
                   peak_kv_reserved_bytes=max(event["kv_reserved_bytes"] for event in events), **quantiles)
    return dict(level=2, run_mode="scenario", watermark="SCENARIO_ASSUMED", source_id=scenario.source_id,
                policy=scheduler.policy, scenario_hash=sha256_obj(scenario), result_verdict=ResultVerdict.COMPLETE,
                coverage_tag=CoverageTag.EXTRAPOLATED, summary=summary, requests=requests, events=events,
                recommended_profiling_counters=["request_queue_ns", "batch_duration_ns", "prefix_hit_tokens",
                                                 "kv_live_bytes", "kv_reserved_bytes"])
