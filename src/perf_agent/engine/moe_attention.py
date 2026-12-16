"""Level 1 theoretical routing and causal attention lower-bound accounting."""
from __future__ import annotations

import math

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.ir.base import QuantFormat
from perf_agent.ir.hardware import HardwarePerformanceIR


def routing_summary(tokens: int, alpha: float = 1.0, *,
                    hw: HardwarePerformanceIR | None = None) -> dict[str, object]:
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
        raise ValueError("tokens must be a positive integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 1 <= alpha <= 10:
        raise ValueError("alpha must be finite and within [1, 10]")
    t = load_minicpm5_topology()
    # A capped concentrated support gives a reproducible parametric skew boundary.
    support = max(t.top_k, math.ceil(t.experts / alpha))
    expected_unique = support * -math.expm1(tokens * math.log1p(-t.top_k / support)) if support > t.top_k else float(support)
    routed = t.top_k * tokens
    base, remainder = divmod(routed, support)
    histogram = tuple(base + (index < remainder) for index in range(support)) + (0,) * (t.experts - support)
    hw = hw or load_hardware_performance_ir()
    alignment = hw.theoretical_peak.num_slices * hw.tae_efficiency.m_align_slice
    padded = tuple(math.ceil(count / alignment) * alignment for count in histogram)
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
        "hardware_padded_tokens": sum(padded), "core_row_alignment": alignment,
        "histogram_semantics": "balanced representative packing, separate from coupon-collector expectation",
    }

def decode_step(batch: int, context: int, alpha: float = 1.0, *,
                hw: HardwarePerformanceIR | None = None) -> dict[str, object]:
    if isinstance(context, bool) or not isinstance(context, int) or not 1 <= context <= 524288:
        raise ValueError("context must be an integer in [1, 524288]")
    t = load_minicpm5_topology()
    hw = hw or load_hardware_performance_ir()
    peak = hw.theoretical_peak
    route = routing_summary(batch, alpha, hw=hw)
    groups = t.parameter_groups(active=True)
    expert_bytes = 27 * 3 * 2048 * 512 * 0.515625
    weights = t.weight_bytes(active=True) - groups["routed"] * 0.515625 + expert_bytes * float(route["expected_unique_experts"])
    kv_read = 28672 * batch * (context - 1)
    kv_write = 28672 * batch
    embedding_read = batch * 2048 * 0.515625
    ddr_read = weights + kv_read + embedding_read
    ddr_write = kv_write + batch * 130560 * 2
    linear_cycles = batch * ((2504574976 - 8964096) / peak.core_tae_peak_macs(QuantFormat.W4A16_G128_SCALE)
                            + 8847360 / peak.core_tae_peak_macs(QuantFormat.W16A16))
    attention_cycles = batch * 229376 * context / peak.core_tae_peak_macs(QuantFormat.W16A16)
    # Four sequence partitions per KV head, followed by partial-output/LSE reduction.
    split_lengths = tuple(context // peak.num_slices + (i < context % peak.num_slices)
                          for i in range(peak.num_slices))
    per_layer_reduction_bytes = batch * t.query_heads * (t.head_dim + 2) * 4 * peak.num_slices
    reduction_bytes = per_layer_reduction_bytes * t.layers
    return {
        "context": context, "past_kv_len": context - 1, "batch": batch, "routing": route,
        "active_weight_bytes": weights, "kv_read_bytes": kv_read,
        "kv_write_bytes": kv_write, "ddr_read_bytes": ddr_read,
        "ddr_write_bytes": ddr_write,
        "traffic_ledger": {
            "logical": {"weights": weights, "KV": kv_read + kv_write,
                        "embedding": embedding_read, "logits": batch * 130560 * 2},
            "physical_memory": {"DDR_read": ddr_read, "DDR_write": ddr_write},
            "physical_links": {"DDR": ddr_read + ddr_write},
            "split_kv_l1": {"read": reduction_bytes, "write": reduction_bytes},
        },
        "split_kv": {"sequence_partitions": split_lengths, "query_rows_per_kv_head": 16,
                     "partial_output_lse_bytes": reduction_bytes,
                     "per_layer_partial_output_lse_bytes": per_layer_reduction_bytes,
                     "reduction_l1_transfer_lb_cycles": 2 * reduction_bytes / peak.l1_bw_bytes_per_cycle},
        "spec_core_ddr_lb_cycles": (weights + kv_read) / peak.ddr_bw_bytes_per_cycle,
        "compute_lb_cycles": linear_cycles + attention_cycles,
        "ddr_lb_cycles": (ddr_read + ddr_write) / peak.ddr_bw_bytes_per_cycle,
        "physical_abs_lb_cycles": max(linear_cycles + attention_cycles,
                                      (ddr_read + ddr_write) / peak.ddr_bw_bytes_per_cycle),
        "coverage_tag": "extrapolated",
    }


def decode_sequence(batch: int = 1, initial_context: int = 4096, output_tokens: int = 128,
                    alpha: float = 1.0, *, hw: HardwarePerformanceIR | None = None) -> dict[str, object]:
    hw = hw or load_hardware_performance_ir()
    if isinstance(output_tokens, bool) or not isinstance(output_tokens, int) or output_tokens < 1:
        raise ValueError("output_tokens must be a positive integer")
    if type(initial_context) is not int or initial_context < 1 or initial_context + output_tokens > 524288:
        raise ValueError("Decode exceeds the supported context window")
    steps = [decode_step(batch, initial_context + step + 1, alpha, hw=hw) for step in range(output_tokens)]
    cycles = math.fsum(float(step["physical_abs_lb_cycles"]) for step in steps)
    return {"steps": steps, "total_physical_abs_lb_cycles": cycles,
            "total_physical_abs_lb_ms": cycles / (hw.theoretical_peak.clock_ghz * 1e6),
            "average_tpot_lb_ms": cycles / output_tokens / (hw.theoretical_peak.clock_ghz * 1e6)}


def prefill_bound(batch: int = 1, sequence: int = 4096, *,
                  chunk_size: int | None = None, alpha: float = 1.0,
                  hw: HardwarePerformanceIR | None = None) -> dict[str, object]:
    hw = hw or load_hardware_performance_ir()
    peak = hw.theoretical_peak
    routing_summary(batch, alpha, hw=hw)
    if isinstance(sequence, bool) or not isinstance(sequence, int) or not 1 <= sequence <= 524288:
        raise ValueError("sequence must be an integer in [1, 524288]")
    chunk_size = sequence if chunk_size is None else chunk_size
    if type(chunk_size) is not int or not 1 <= chunk_size <= sequence:
        raise ValueError("chunk_size must be an integer in [1, sequence]")
    t = load_minicpm5_topology()
    groups = t.parameter_groups(active=True)
    weights = 0.0
    kv_read = 0
    for start in range(0, sequence, chunk_size):
        valid = min(chunk_size, sequence - start)
        route = routing_summary(batch * valid, alpha, hw=hw)
        weights += (t.weight_bytes(active=True) - groups["routed"] * 0.515625
                    - groups["lm_head"] * 0.515625
                    + groups["routed"] / t.top_k * 0.515625 * route["expected_unique_experts"])
        kv_read += 28672 * batch * start
    weights += groups["lm_head"] * 0.515625
    logical = {"weights": weights, "KV_read": kv_read, "KV_write": 28672 * batch * sequence,
               "embedding": batch * sequence * t.hidden * 0.515625, "logits": batch * t.vocab * 2}
    read = weights + kv_read + logical["embedding"]
    write = logical["KV_write"] + logical["logits"]
    ddr = (read + write) / peak.ddr_bw_bytes_per_cycle
    linear = batch * (((sum(groups.values()) - groups["lm_head"] - groups["norm"] - groups["router"])
                       * sequence + groups["lm_head"]) / peak.core_tae_peak_macs(QuantFormat.W4A16_G128_SCALE)
                      + groups["router"] * sequence / peak.core_tae_peak_macs(QuantFormat.W16A16))
    # Exact causal diagonal included, with QK and AV accumulated separately.
    attention = (batch * t.layers * t.query_heads * t.head_dim * sequence * (sequence + 1)
                 / peak.core_tae_peak_macs(QuantFormat.W16A16))
    compute = linear + attention
    # Weight reloads and historical KV reads depend on the selected chunk policy.
    full_route = routing_summary(batch * sequence, alpha, hw=hw)
    mandatory_weights = (t.weight_bytes(active=True) - groups["routed"] * 0.515625
                         + groups["routed"] / t.top_k * 0.515625 * full_route["expected_unique_experts"])
    mandatory_ddr = mandatory_weights + logical["KV_write"] + logical["embedding"] + logical["logits"]
    physical = max(compute, mandatory_ddr / peak.ddr_bw_bytes_per_cycle)
    return {"linear_lb_cycles": linear, "attention_lb_cycles": attention,
            "compute_lb_cycles": compute, "compute_lb_ms": compute / (peak.clock_ghz * 1e6),
            "ddr_lb_cycles": ddr, "physical_abs_lb_cycles": physical,
            "physical_abs_lb_ms": physical / (peak.clock_ghz * 1e6),
            "chunk_policy_lb_cycles": max(compute, ddr),
            "mandatory_ddr_lb_cycles": mandatory_ddr / peak.ddr_bw_bytes_per_cycle,
            "chunk_size": chunk_size, "causal_diagonal_included": True,
            "traffic_scope": "external DDR under selected prefill chunk policy",
            "traffic_ledger": {"logical": logical, "physical_memory": {"DDR_read": read, "DDR_write": write},
                               "physical_links": {"DDR": read + write}}}
