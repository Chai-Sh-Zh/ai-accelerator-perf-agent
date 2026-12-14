"""Level 1 theoretical routing and causal attention lower-bound accounting."""
from __future__ import annotations

import math

from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology


def routing_summary(tokens: int, alpha: float = 1.0) -> dict[str, object]:
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ValueError("tokens must be a positive integer")
    if not math.isfinite(alpha) or alpha < 1:
        raise ValueError("alpha must be finite and at least one")
    t = load_minicpm5_topology()
    # A capped concentrated support gives a reproducible parametric skew boundary.
    support = max(t.top_k, math.ceil(t.experts / alpha))
    expected_unique = support * -math.expm1(tokens * math.log1p(-t.top_k / support)) if support > t.top_k else float(support)
    routed = t.top_k * tokens
    base, remainder = divmod(routed, support)
    histogram = tuple(base + (index < remainder) for index in range(support)) + (0,) * (t.experts - support)
    padded = tuple(math.ceil(count / 64) * 64 for count in histogram)
    assert sum(histogram) + tokens == 17 * tokens
    return {
        "coverage_tag": "extrapolated", "alpha": alpha,
        "routing_model": "uniform independent top-k within ceil(160/alpha) expert support",
        "expected_unique_experts": expected_unique,
        "full_library_hit_fraction": expected_unique / t.experts,
        "valid_tokens": tokens, "logical_routed_tokens": routed,
        "logical_shared_tokens": tokens, "execution_routed_tokens": routed,
        "dropped_tokens": 0, "rerouted_tokens": 0,
        "representative_execution_histogram": histogram,
        "hardware_padded_tokens": sum(padded),
        "histogram_semantics": "balanced representative packing, separate from coupon-collector expectation",
    }

def decode_step(batch: int, context: int, alpha: float = 1.0) -> dict[str, object]:
    if isinstance(context, bool) or not isinstance(context, int) or not 1 <= context <= 524288:
        raise ValueError("context must be an integer in [1, 524288]")
    t = load_minicpm5_topology()
    route = routing_summary(batch, alpha)
    groups = t.parameter_groups(active=True)
    expert_bytes = 27 * 3 * 2048 * 512 * 0.515625
    weights = t.weight_bytes(active=True) - groups["routed"] * 0.515625 + expert_bytes * float(route["expected_unique_experts"])
    kv_read = 28672 * batch * context
    kv_write = 28672 * batch
    embedding_read = batch * 2048 * 0.515625
    ddr_read = weights + kv_read + embedding_read
    ddr_write = kv_write + batch * 130560 * 2
    linear_cycles = batch * ((2504574976 - 8964096) / 16384 + 8847360 / 4096)
    attention_cycles = batch * 229376 * context / 4096
    # Four sequence partitions per KV head, followed by partial-output/LSE reduction.
    split_lengths = tuple(context // 4 + (i < context % 4) for i in range(4))
    reduction_bytes = batch * 32 * (128 + 2) * 4 * 4
    return {
        "context": context, "batch": batch, "routing": route,
        "active_weight_bytes": weights, "kv_read_bytes": kv_read,
        "kv_write_bytes": kv_write, "ddr_read_bytes": ddr_read,
        "ddr_write_bytes": ddr_write,
        "traffic_ledger": {
            "logical": {"weights": weights, "KV": kv_read + kv_write,
                        "embedding": embedding_read, "logits": batch * 130560 * 2},
            "physical_memory": {"DDR_read": ddr_read, "DDR_write": ddr_write},
            "physical_links": {"DDR": ddr_read + ddr_write},
        },
        "split_kv": {"sequence_partitions": split_lengths, "query_rows_per_kv_head": 16,
                     "partial_output_lse_bytes": reduction_bytes,
                     "reduction_l1_transfer_lb_cycles": reduction_bytes / 1024},
        "compute_lb_cycles": linear_cycles + attention_cycles,
        "ddr_lb_cycles": (ddr_read + ddr_write) / 128,
        "physical_abs_lb_cycles": max(linear_cycles + attention_cycles, (ddr_read + ddr_write) / 128),
        "coverage_tag": "extrapolated",
    }


def decode_sequence(batch: int = 1, initial_context: int = 4096, output_tokens: int = 128,
                    alpha: float = 1.0) -> dict[str, object]:
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or output_tokens < 1:
        raise ValueError("output_tokens must be a positive integer")
    if type(initial_context) is not int or initial_context < 1 or initial_context + output_tokens > 524288:
        raise ValueError("Decode exceeds the supported context window")
    steps = [decode_step(batch, initial_context + step + 1, alpha) for step in range(output_tokens)]
    cycles = math.fsum(float(step["physical_abs_lb_cycles"]) for step in steps)
    return {"steps": steps, "total_physical_abs_lb_cycles": cycles,
            "total_physical_abs_lb_ms": cycles / 1e6,
            "average_tpot_lb_ms": cycles / output_tokens / 1e6}


def prefill_bound(batch: int = 1, sequence: int = 4096) -> dict[str, float]:
    routing_summary(batch)
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 524288:
        raise ValueError("sequence must be an integer in [1, 524288]")
    linear = batch * (138160 * sequence + 267386880 / 16384)
    # Exact causal diagonal included, with QK and AV accumulated separately.
    attention = batch * 28 * sequence * (sequence + 1)
    compute = linear + attention
    return {"linear_lb_cycles": linear, "attention_lb_cycles": attention,
            "compute_lb_cycles": compute, "compute_lb_ms": compute / 1e6}
