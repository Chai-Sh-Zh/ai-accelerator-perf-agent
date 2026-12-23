"""Level 2 simulation with reproducible arrivals, scheduling and explicit service costs."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from random import Random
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


def sample_arrivals(*, seed: int, count: int, start_ns: int, interarrival_ns: list[int],
                    templates: list[dict[str, Any]]) -> tuple[Request, ...]:
    """Sample independent empirical gaps and prompt types with replacement."""
    _integer(seed, "seed", 0)
    _integer(count, "count")
    _integer(start_ns, "start_ns", 0)
    if not isinstance(interarrival_ns, list) or not interarrival_ns or not isinstance(templates, list) or not templates:
        raise ValueError("Expected nonempty interarrival_ns and templates arrays")
    for gap in interarrival_ns:
        _integer(gap, "interarrival_ns", 0)
    for template in templates:
        Request("validate", 0, **template)
    rng = Random(seed)
    now = start_ns
    arrivals = []
    for i in range(count):
        if i:
            now += rng.choice(interarrival_ns)
        arrivals.append(Request(f"r{i}", now, **rng.choice(templates)))
    return tuple(arrivals)


@dataclass(frozen=True)
class Scheduler:
    policy: str
    max_batch_size: int
    kv_capacity_bytes: int
    kv_bytes_per_token: int
    pinned_prefixes: tuple[tuple[str, int], ...]
    max_batch_tokens: int | None = None
    reusable_prefixes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _integer(self.max_batch_size, "max_batch_size")
        if self.policy == "decode_first_chunked":
            # One token per active slot guarantees progress of every admitted request.
            _integer(self.max_batch_tokens, "max_batch_tokens", self.max_batch_size)
        elif self.policy != "fifo_prefill_first" or self.max_batch_tokens is not None:
            raise ValueError("Expected fifo_prefill_first or decode_first_chunked with max_batch_tokens")
        _integer(self.kv_capacity_bytes, "kv_capacity_bytes")
        _integer(self.kv_bytes_per_token, "kv_bytes_per_token")
        ids = set()
        for key, tokens in (*self.pinned_prefixes, *self.reusable_prefixes):
            _identifier(key, "prefix_id")
            _integer(tokens, "prefix_tokens")
            if key in ids:
                raise ValueError(f"Duplicate prefix {key}")
            ids.add(key)


@dataclass(frozen=True)
class StepTiming:
    phase: str
    query_tokens: tuple[int, ...]
    past_tokens: tuple[int, ...]
    duration_ns: int
    row_phases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.phase == "mixed":
            if len(self.row_phases) != len(self.query_tokens) or set(self.row_phases) != {"prefill", "decode"}:
                raise ValueError("Mixed timing needs one phase per row including prefill and decode")
        elif self.phase not in ("prefill", "decode") or self.row_phases:
            raise ValueError("Unknown phase")
        if not self.query_tokens or len(self.query_tokens) != len(self.past_tokens):
            raise ValueError("Query and past shape vectors must have the same nonzero length")
        for i, (query, past) in enumerate(zip(self.query_tokens, self.past_tokens, strict=True)):
            _integer(query, "query_tokens")
            _integer(past, "past_tokens", 0)
            if (self.row_phases[i] if self.row_phases else self.phase) == "decode" and (query != 1 or not past):
                raise ValueError("Decode requires one token and a nonempty context per request")
        _integer(self.duration_ns, "duration_ns")


@dataclass(frozen=True)
class ServiceCosts:
    """Caller-provided analytical scenario, all coefficients in nanoseconds."""

    batch_ns: int
    prefill_token_ns: int
    decode_token_ns: int
    attention_pair_ns: int

    def __post_init__(self) -> None:
        _integer(self.batch_ns, "batch_ns", 0)
        _integer(self.prefill_token_ns, "prefill_token_ns")
        _integer(self.decode_token_ns, "decode_token_ns")
        _integer(self.attention_pair_ns, "attention_pair_ns", 0)

    def duration(self, phases: tuple[str, ...], query: tuple[int, ...], past: tuple[int, ...]) -> int:
        total = self.batch_ns
        for phase, q, p in zip(phases, query, past, strict=True):
            total += q * (self.decode_token_ns if phase == "decode" else self.prefill_token_ns)
            total += (q * p + q * (q + 1) // 2) * self.attention_pair_ns
        return total


@dataclass(frozen=True)
class ServingScenario:
    source_id: str
    scheduler: Scheduler
    arrivals: tuple[Request, ...]
    timings: tuple[StepTiming, ...] = ()
    service_costs: ServiceCosts | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ServingScenario:
        """Read the JSON contract. Missing shapes, timing and policy have no inferred defaults."""
        try:
            raw = dict(payload)
            scheduler = dict(raw.pop("scheduler"))
            prefixes = scheduler.pop("pinned_prefixes")
            reusable = scheduler.pop("reusable_prefixes", {})
            if not isinstance(prefixes, dict) or not isinstance(reusable, dict):
                raise ValueError("Prefix tables must map ids to token counts")
            if ("arrival_distribution" in raw) == ("arrivals" in raw):
                raise ValueError("Specify exactly one of arrivals and arrival_distribution")
            arrivals = (sample_arrivals(**raw.pop("arrival_distribution")) if "arrival_distribution" in raw
                        else tuple(Request(**r) for r in raw.pop("arrivals")))
            if ("service_costs" in raw) == ("timings" in raw):
                raise ValueError("Specify exactly one of timings and service_costs")
            costs = ServiceCosts(**raw.pop("service_costs")) if "service_costs" in raw else None
            timings = tuple(StepTiming(**{**t, "query_tokens": tuple(t["query_tokens"]),
                                         "past_tokens": tuple(t["past_tokens"]), "row_phases": tuple(t.get("row_phases", []))})
                            for t in raw.pop("timings", ()))
            return cls(scheduler=Scheduler(pinned_prefixes=tuple(sorted(prefixes.items())),
                                           reusable_prefixes=tuple(sorted(reusable.items())), **scheduler),
                       arrivals=arrivals, timings=timings, service_costs=costs, **raw)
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
    if (scenario.service_costs is None) == (not scenario.timings):
        raise ValueError("Specify exactly one of timings and service_costs")
    if not arrivals or len({r.request_id for r in arrivals}) != len(arrivals):
        raise ValueError("A nonempty arrival trace with unique request ids is required")
    if any(a.arrival_ns > b.arrival_ns for a, b in zip(arrivals, arrivals[1:], strict=False)):
        raise ValueError("Arrivals must be in nondecreasing time order")
    times = {(t.phase, t.query_tokens, t.past_tokens, t.row_phases): t.duration_ns for t in scenario.timings}
    if len(times) != len(scenario.timings):
        raise ValueError("Duplicate timing shape")

    prefixes = dict(scheduler.pinned_prefixes)
    reusable = dict(scheduler.reusable_prefixes)
    token_bytes = scheduler.kv_bytes_per_token
    pinned = sum(prefixes.values()) * token_bytes
    private = {}
    for r in arrivals:
        if r.prefix_id is not None and r.prefix_id not in prefixes and r.prefix_id not in reusable:
            raise ValueError(f"Missing pinned or reusable prefix {r.prefix_id}")
        initial = prefixes.get(r.prefix_id, 0)
        if r.prefix_id in reusable and reusable[r.prefix_id] >= r.prompt_tokens:
            raise ValueError("Reusable prefix must leave at least one token for prefill logits")
        if initial >= r.prompt_tokens:
            raise ValueError("A cached prefix must leave at least one token for prefill logits")
        private[r] = (r.prompt_tokens - initial + r.decode_steps) * token_bytes
        if pinned + private[r] > scheduler.kv_capacity_bytes:
            raise ValueError(f"Insufficient KV capacity for {r.request_id}")

    active: list[Request] = []
    steps = dict.fromkeys(arrivals, 0)
    remaining_prefill = {}
    initial_cached = {}
    current_cached = {}
    starts: dict[Request, int] = {}
    first: dict[Request, int] = {}
    ends: dict[Request, int] = {}
    events = []
    now = arrivals[0].arrival_ns
    cursor = 0
    reserved = pinned
    cache: OrderedDict[str, int] = OrderedDict()
    cache_users: dict[str, set[Request]] = {}
    cache_evictions = 0
    prefix_hit_tokens = 0

    def cache_tokens() -> int:
        return sum(cache.values())

    def release_cache_user(request: Request) -> None:
        if request.prefix_id in cache_users:
            cache_users[request.prefix_id].discard(request)

    def admit(request: Request) -> bool:
        nonlocal reserved, prefix_hit_tokens, cache_evictions
        key = request.prefix_id
        hit = prefixes.get(key, 0) if key is not None else 0
        if key in cache:
            hit = cache[key]
            cache.move_to_end(key)
        need = (request.prompt_tokens - hit + request.decode_steps) * token_bytes
        while reserved + need > scheduler.kv_capacity_bytes:
            victim = next((name for name in cache if name != key and not cache_users.get(name)), None)
            if victim is None:
                return False
            del cache[victim]
            cache_users.pop(victim, None)
            reserved -= reusable[victim] * token_bytes
            cache_evictions += 1
        if key in cache and request not in cache_users.get(key, set()):
            cache_users.setdefault(key, set()).add(request)
        private[request] = need
        initial_cached[request] = hit
        current_cached[request] = hit
        remaining_prefill[request] = request.prompt_tokens - hit
        reserved += need
        if key is not None and hit:
            prefix_hit_tokens += hit
            if key in cache:
                cache_users.setdefault(key, set()).add(request)
        active.append(request)
        return True

    def duration_for(phases: tuple[str, ...], query: tuple[int, ...], past: tuple[int, ...]) -> tuple[str, int]:
        phase = phases[0] if len(set(phases)) == 1 else "mixed"
        if scenario.service_costs is not None:
            return phase, scenario.service_costs.duration(phases, query, past)
        key = (phase, query, past, phases if phase == "mixed" else ())
        duration = times.get(key)
        if duration is None:
            raise ValueError(f"Missing {phase} duration_ns for query_tokens={query}, past_tokens={past}, row_phases={phases}")
        return phase, duration

    while cursor < len(arrivals) or active:
        if not active:
            now = max(now, arrivals[cursor].arrival_ns)
        # Admission is reconsidered at every batch boundary. A blocked head retains FIFO order.
        while cursor < len(arrivals) and len(active) < scheduler.max_batch_size:
            r = arrivals[cursor]
            if r.arrival_ns > now or not admit(r):
                break
            cursor += 1

        if scheduler.policy == "fifo_prefill_first":
            # Preserve the original homogeneous FIFO prefill / decode behavior.
            prefill = [r for r in active if remaining_prefill[r] > 0]
            decode = [r for r in active if remaining_prefill[r] == 0]
            if prefill:
                chosen = prefill[:scheduler.max_batch_size]
                phases = tuple("prefill" for _ in chosen)
                query = tuple(remaining_prefill[r] for r in chosen)
                past = tuple(current_cached[r] + (r.prompt_tokens - initial_cached[r] - remaining_prefill[r]) for r in chosen)
            else:
                chosen = decode[:scheduler.max_batch_size]
                phases = tuple("decode" for _ in chosen)
                query = tuple(1 for _ in chosen)
                past = tuple(r.prompt_tokens + steps[r] for r in chosen)
        else:
            pending = [r for r in active if remaining_prefill[r] > 0]
            decoding = [r for r in active if remaining_prefill[r] == 0 and steps[r] < r.decode_steps]
            budget = scheduler.max_batch_tokens
            assert budget is not None
            # Leave one token for the oldest pending prompt whenever the budget allows.
            slots = scheduler.max_batch_size
            decode_limit = min(len(decoding), slots, budget - (1 if pending else 0))
            chosen = decoding[:decode_limit]
            phases_list = ["decode"] * len(chosen)
            query_list = [1] * len(chosen)
            past_list = [r.prompt_tokens + steps[r] for r in chosen]
            budget -= len(chosen)
            slots -= len(chosen)
            for r in pending:
                if budget <= 0 or slots <= 0:
                    break
                q = min(remaining_prefill[r], budget)
                chosen.append(r)
                phases_list.append("prefill")
                query_list.append(q)
                past_list.append(current_cached[r] + (r.prompt_tokens - initial_cached[r] - remaining_prefill[r]))
                budget -= q
                slots -= 1
            phases, query, past = tuple(phases_list), tuple(query_list), tuple(past_list)
        if not chosen:
            raise ValueError("Scheduler made no progress")
        phase, duration = duration_for(phases, query, past)
        end = now + duration
        for r, row_phase, q in zip(chosen, phases, query, strict=True):
            if row_phase == "prefill":
                starts.setdefault(r, now)
                remaining_prefill[r] -= q
                if remaining_prefill[r] == 0:
                    first[r] = end
                    key = r.prefix_id
                    if key in reusable and key not in cache:
                        prefix_tokens = reusable[key]
                        cache[key] = prefix_tokens
                        cache_users.setdefault(key, set()).add(r)
                        private[r] -= prefix_tokens * token_bytes
                        current_cached[r] = prefix_tokens
                        reserved -= prefix_tokens * token_bytes
                        reserved += prefix_tokens * token_bytes
                    elif key in reusable and key in cache and r not in cache_users.get(key, set()):
                        # A concurrent cold request did its own prefill while another populated the cache.
                        current_cached[r] = cache[key]
                        private[r] -= cache[key] * token_bytes
                        cache_users.setdefault(key, set()).add(r)
                        reserved -= cache[key] * token_bytes
                        reserved += cache[key] * token_bytes
            else:
                steps[r] += 1
        live = pinned + cache_tokens() * token_bytes + sum(
            max(0, r.prompt_tokens - initial_cached[r] - remaining_prefill[r] - max(0, current_cached[r] - initial_cached[r]))
            + steps[r] for r in active
        ) * token_bytes
        events.append(dict(phase=phase, row_phases=list(phases), request_ids=[r.request_id for r in chosen],
                           start_ns=now, end_ns=end, query_tokens=query, past_tokens=past,
                           queue_depth=sum(1 for r in arrivals[cursor:] if r.arrival_ns <= now),
                           kv_live_bytes=live, kv_reserved_bytes=reserved, coverage_tag=CoverageTag.EXTRAPOLATED))
        for r in chosen:
            if remaining_prefill[r] == 0 and steps[r] == r.decode_steps:
                ends[r] = end
                reserved -= private[r]
                release_cache_user(r)
        active = [r for r in active if r not in ends]
        now = end

    requests = [dict(request_id=r.request_id, arrival_ns=r.arrival_ns, start_ns=starts[r],
                     first_token_ns=first[r], completion_ns=ends[r], cached_tokens=initial_cached[r],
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
                   peak_kv_reserved_bytes=max(event["kv_reserved_bytes"] for event in events),
                   prefix_hit_tokens=prefix_hit_tokens, prefix_evictions=cache_evictions,
                   mean_queue_depth=sum(event["queue_depth"] for event in events) / len(events), **quantiles)
    return dict(level=2, run_mode="scenario", watermark="SCENARIO_ASSUMED", source_id=scenario.source_id,
                policy=scheduler.policy, scenario_hash=sha256_obj(scenario), result_verdict=ResultVerdict.COMPLETE,
                coverage_tag=CoverageTag.EXTRAPOLATED, summary=summary, requests=requests, events=events,
                recommended_profiling_counters=["request_queue_ns", "batch_duration_ns", "prefix_hit_tokens",
                                                 "kv_live_bytes", "kv_reserved_bytes"])
