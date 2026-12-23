"""Deterministic synthetic MoE routing scenario analysis.

The module reports analytical assumptions and conservation. It never presents
synthetic values as device measurements.
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.conservation import _check_moe_three_stage
from perf_agent.ir.base import CoverageTag, EvidenceType, RunMode, sha256_obj
from perf_agent.ir.workload import MoESpec

ALPHA_SENSITIVITY = (1.0, 2.0, 3.5)


@dataclass(frozen=True)
class RoutingScenario:
    """Inputs for one reproducible synthetic routing experiment."""

    batch_seq_lens: tuple[int, ...] = (128,)
    ragged_batching_mode: str = "packed"
    moe_capacity_factor: float | None = None
    overflow_policy: str = "reroute"
    distribution: str = "balanced"
    seed: int = 0
    alpha: float = 1.0
    zipf_exponent: float = 1.2
    dirichlet_concentration: float = 1.0
    past: int = 0
    num_experts: int = 160
    top_k: int = 16
    layers: int = 27
    m_align_slice: int | None = None

    def __post_init__(self) -> None:
        if not self.batch_seq_lens or any(type(x) is not int or x < 1 for x in self.batch_seq_lens):
            raise ValueError("batch_seq_lens must contain positive integers")
        if self.ragged_batching_mode not in {"packed", "padded"}:
            raise ValueError("ragged_batching_mode must be packed or padded")
        if self.moe_capacity_factor is not None and (
            isinstance(self.moe_capacity_factor, bool)
            or not isinstance(self.moe_capacity_factor, (int, float))
            or not math.isfinite(self.moe_capacity_factor)
            or self.moe_capacity_factor <= 0
        ):
            raise ValueError("moe_capacity_factor must be positive or null")
        if self.overflow_policy not in {"drop", "reroute", "drop_then_reroute", "reroute_then_drop"}:
            raise ValueError("overflow_policy must be drop or reroute")
        if self.distribution not in {"balanced", "zipf", "dirichlet"}:
            raise ValueError("distribution must be balanced, zipf, or dirichlet")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        for name, value in (("alpha", self.alpha), ("zipf_exponent", self.zipf_exponent),
                            ("dirichlet_concentration", self.dirichlet_concentration)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not 1 <= self.alpha <= 10:
            raise ValueError("alpha must be within [1, 10]")
        if type(self.past) is not int or self.past < 0 or self.past + max(self.batch_seq_lens) > 524288:
            raise ValueError("past and sequence exceed the 524288-token context window")
        if self.past > 0 and any(length != 1 for length in self.batch_seq_lens):
            raise ValueError("past > 0 is a decode step and requires sequence length 1 for every row")
        if type(self.num_experts) is not int or self.num_experts < 1:
            raise ValueError("num_experts must be positive")
        if type(self.top_k) is not int or not 1 <= self.top_k <= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("layers must be positive")
        if self.m_align_slice is not None and (type(self.m_align_slice) is not int or self.m_align_slice < 1):
            raise ValueError("m_align_slice must be positive")

    @property
    def valid_tokens(self) -> int:
        return sum(self.batch_seq_lens)

    @property
    def rectangular_tokens(self) -> int:
        return len(self.batch_seq_lens) * max(self.batch_seq_lens)

    @property
    def rectangular_padding(self) -> int:
        return self.rectangular_tokens - self.valid_tokens


def _support(num_experts: int, top_k: int, alpha: float) -> int:
    return min(num_experts, max(top_k, math.ceil(num_experts / alpha)))


def _balanced_assignments(tokens: int, num_experts: int, top_k: int, alpha: float) -> list[tuple[int, ...]]:
    support = _support(num_experts, top_k, alpha)
    return [tuple((token * top_k + offset) % support for offset in range(top_k)) for token in range(tokens)]


def _weighted_assignments(tokens: int, num_experts: int, top_k: int, alpha: float,
                         distribution: str, seed: int, zipf_exponent: float,
                         dirichlet_concentration: float) -> list[tuple[int, ...]]:
    """Seeded Gumbel-top-k weighted sampling without replacement."""
    rng = random.Random(seed)
    support = _support(num_experts, top_k, alpha)
    if distribution == "zipf":
        weights = [1.0 / ((rank + 1) ** zipf_exponent) for rank in range(support)]
    else:
        weights = [rng.gammavariate(dirichlet_concentration, 1.0) for _ in range(support)]
    result: list[tuple[int, ...]] = []
    for _ in range(tokens):
        scored = []
        for expert, weight in enumerate(weights):
            u = min(1.0 - 1e-15, max(1e-15, rng.random()))
            scored.append((math.log(weight) - math.log(-math.log(u)), expert))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        result.append(tuple(expert for _, expert in scored[:top_k]))
    return result


def _logical_assignments(scenario: RoutingScenario, *, alpha: float | None = None, layer: int = 1) -> list[tuple[int, ...]]:
    value = scenario.alpha if alpha is None else alpha
    if scenario.distribution == "balanced":
        return _balanced_assignments(scenario.valid_tokens, scenario.num_experts, scenario.top_k, value)
    return _weighted_assignments(scenario.valid_tokens, scenario.num_experts, scenario.top_k, value,
                                scenario.distribution, scenario.seed + layer * 1_000_003,
                                scenario.zipf_exponent, scenario.dirichlet_concentration)


def _histogram(assignments: Iterable[tuple[int, ...]], num_experts: int) -> tuple[int, ...]:
    counts = [0] * num_experts
    for selected in assignments:
        if len(set(selected)) != len(selected):
            raise ValueError("A token cannot route to one expert twice")
        for expert in selected:
            if not 0 <= expert < num_experts:
                raise ValueError("Expert index out of range")
            counts[expert] += 1
    return tuple(counts)


def _apply_capacity(assignments: list[tuple[int, ...]], num_experts: int, top_k: int,
                    capacity_factor: float | None, overflow_policy: str) -> dict[str, object]:
    tokens = len(assignments)
    logical = _histogram(assignments, num_experts)
    target = top_k * tokens
    capacity = None if capacity_factor is None else math.ceil(capacity_factor * target / num_experts)
    load = [0] * num_experts
    retained = [0] * num_experts
    overflow = [0] * num_experts
    rerouted_in = [0] * num_experts
    dropped_by_expert = [0] * num_experts
    rerouted = dropped = 0
    execution_by_token = []
    do_reroute = overflow_policy in {"reroute", "drop_then_reroute", "reroute_then_drop"}
    for selected in assignments:
        used = set(selected)
        executed = []
        pending = []
        for original in selected:
            if capacity is None or load[original] < capacity:
                load[original] += 1
                retained[original] += 1
                executed.append(original)
            else:
                overflow[original] += 1
                pending.append(original)
        if do_reroute and pending and capacity is not None:
            for original in pending:
                candidates = [expert for expert in range(num_experts)
                              if expert not in used and expert not in executed and load[expert] < capacity]
                if candidates:
                    target_expert = min(candidates, key=lambda expert: (load[expert], expert))
                    load[target_expert] += 1
                    rerouted_in[target_expert] += 1
                    executed.append(target_expert)
                    rerouted += 1
                else:
                    dropped_by_expert[original] += 1
                    dropped += 1
        else:
            for original in pending:
                dropped_by_expert[original] += 1
                dropped += 1
        execution_by_token.append(tuple(executed))
    if sum(load) + dropped != target:
        raise AssertionError("capacity application lost token-expert assignments")
    return {"logical_histogram": logical, "execution_histogram": tuple(load),
            "retained_original": tuple(retained), "overflow_out": tuple(overflow),
            "rerouted_in": tuple(rerouted_in), "dropped_by_expert": tuple(dropped_by_expert),
            "capacity_per_expert": capacity, "overflow_assignments": sum(overflow),
            "rerouted_tokens": rerouted, "dropped_tokens": dropped,
            "execution_by_token": tuple(execution_by_token)}


def _hardware_metrics(execution: tuple[int, ...], num_slices: int, m_align_slice: int) -> dict[str, object]:
    alignment = num_slices * m_align_slice
    padded = tuple(math.ceil(count / alignment) * alignment if count else 0 for count in execution)
    waste = sum(padded) - sum(execution)
    return {"num_slices": num_slices, "m_align_slice": m_align_slice,
            "alignment_tokens": alignment, "per_expert_padded_tokens": padded,
            "hardware_padded_tokens": sum(padded), "padding_waste_tokens": waste,
            "padding_waste_fraction": waste / sum(padded) if padded and sum(padded) else 0.0}


def _active_weight_metrics(layer_executions: tuple[tuple[int, ...], ...]) -> dict[str, object]:
    topology = load_minicpm5_topology()
    groups = topology.parameter_groups(active=True)
    qbytes = 0.515625
    expert_bytes = 3 * topology.hidden * topology.expert_intermediate * qbytes
    base = topology.weight_bytes(active=True) - groups["routed"] * qbytes
    active = tuple(sum(value > 0 for value in histogram) for histogram in layer_executions)
    total = base + math.fsum(count * expert_bytes for count in active)
    moe_layers = len(layer_executions)
    return {"quant_format": "W4A16_G128_SCALE", "expert_weight_bytes": expert_bytes,
            "base_nonrouted_active_weight_bytes": base, "active_experts_per_layer": active,
            "active_experts_min": min(active), "active_experts_max": max(active),
            "active_weight_bytes_total": total, "active_weight_bytes_per_layer_mean": total / moe_layers,
            "active_routed_weight_bytes": total - base,
            "weight_scope": f"{moe_layers} routed layers plus the fixed nonrouted model weights including LM head, excluding embedding"}


def _make_spec(scenario: RoutingScenario, logical: tuple[int, ...], execution: tuple[int, ...],
               dropped: int, rerouted: int, layer_histograms: tuple[tuple[int, ...], ...],
               dataset_hash: str, m_align_slice: int) -> MoESpec:
    captures = layer_histograms if scenario.layers == 27 else ()
    return MoESpec(num_experts=scenario.num_experts, top_k=scenario.top_k, shared_experts=1,
                   batch_seq_lens=scenario.batch_seq_lens, expert_tokens_logical=logical,
                   expert_tokens_exec=execution, dropped_tokens=dropped, rerouted_tokens=rerouted,
                   shared_tokens_logical=scenario.valid_tokens, shared_tokens_exec=scenario.valid_tokens,
                   m_align_slice=m_align_slice,
                   skew_alpha=max(logical) * scenario.num_experts / sum(logical),
                   capacity_factor=scenario.moe_capacity_factor, layer_histograms=captures,
                   routing_dataset_id=f"synthetic-routing-{dataset_hash[:16]}",
                   routing_dataset_sha256=dataset_hash, routing_source="synthetic", routing_split="test")


def _sensitivity(scenario: RoutingScenario, num_slices: int, m_align_slice: int) -> list[dict[str, object]]:
    rows = []
    for alpha in ALPHA_SENSITIVITY:
        logical_assignments = _logical_assignments(scenario, alpha=alpha)
        capacity = _apply_capacity(logical_assignments, scenario.num_experts, scenario.top_k,
                                   scenario.moe_capacity_factor, scenario.overflow_policy)
        logical = capacity["logical_histogram"]
        execution = capacity["execution_histogram"]
        hardware = _hardware_metrics(execution, num_slices, m_align_slice)
        rows.append({"requested_alpha": alpha, "realized_alpha": max(logical) * scenario.num_experts / sum(logical),
                     "active_experts": sum(value > 0 for value in logical),
                     "logical_routed_tokens": sum(logical), "execution_routed_tokens": sum(execution),
                     "dropped_tokens": capacity["dropped_tokens"], "rerouted_tokens": capacity["rerouted_tokens"],
                     "hardware_padded_tokens": hardware["hardware_padded_tokens"],
                     "padding_waste_tokens": hardware["padding_waste_tokens"],
                     "padding_waste_fraction": hardware["padding_waste_fraction"],
                     "evidence_type": EvidenceType.ASSUMED.value})
    return rows


def analyze_routing_scenario(scenario: RoutingScenario, *, include_sensitivity: bool = True) -> dict[str, object]:
    """Analyze one scenario and return JSON-ready analytical evidence."""
    hw = load_hardware_performance_ir()
    num_slices = hw.configured_spec.num_slices
    m_align_slice = scenario.m_align_slice or hw.tae_efficiency.m_align_slice
    if m_align_slice != hw.tae_efficiency.m_align_slice:
        raise ValueError("m_align_slice must match the pinned hardware profile")
    layer_rows = []
    logical_rows = []
    execution_rows = []
    for layer in range(1, scenario.layers + 1):
        assignments = _logical_assignments(scenario, layer=layer)
        capacity = _apply_capacity(assignments, scenario.num_experts, scenario.top_k,
                                   scenario.moe_capacity_factor, scenario.overflow_policy)
        logical_rows.append(capacity["logical_histogram"])
        execution_rows.append(capacity["execution_histogram"])
        layer_rows.append({"layer": layer, **capacity,
                           "hardware": _hardware_metrics(capacity["execution_histogram"], num_slices, m_align_slice)})
    logical = logical_rows[0]
    execution = execution_rows[0]
    dataset_hash = sha256_obj({"scenario": asdict(scenario), "layer_histograms": tuple(logical_rows)})
    spec = _make_spec(scenario, logical, execution, int(layer_rows[0]["dropped_tokens"]),
                      int(layer_rows[0]["rerouted_tokens"]), tuple(logical_rows), dataset_hash, m_align_slice)
    checked, detail = _check_moe_three_stage(spec, num_slices)
    local_ok = all(
        sum(row["execution_histogram"]) + int(row["dropped_tokens"]) == scenario.top_k * scenario.valid_tokens
        and (row["capacity_per_expert"] is None or all(int(value) <= int(row["capacity_per_expert"])
                                                        for value in row["execution_histogram"]))
        and sum(row["overflow_out"]) == int(row["rerouted_tokens"]) + int(row["dropped_tokens"])
        and all(int(a) == int(b) + int(c) for a, b, c in zip(row["logical_histogram"],
                                                              row["retained_original"], row["overflow_out"], strict=True))
        and all(int(a) == int(b) + int(c) for a, b, c in zip(row["execution_histogram"],
                                                              row["retained_original"], row["rerouted_in"], strict=True))
        for row in layer_rows)
    topology = load_minicpm5_topology()
    result = {"scenario": asdict(scenario), "run_mode": RunMode.SCENARIO.value,
              "evidence_type": EvidenceType.ASSUMED.value, "coverage_tag": CoverageTag.EXTRAPOLATED.value,
              "valid_tokens": scenario.valid_tokens, "rectangular_tokens": scenario.rectangular_tokens,
              "rectangular_padding": scenario.rectangular_padding,
              "processed_input_rows": scenario.rectangular_tokens if scenario.ragged_batching_mode == "padded" else scenario.valid_tokens,
              "batch_padding_rows": scenario.rectangular_padding if scenario.ragged_batching_mode == "padded" else 0,
              "batch_padding_waste_rows": scenario.rectangular_padding,
              "activation_bytes_per_elem": 2.0,
              "packed_activation_bytes": scenario.valid_tokens * topology.hidden * 2,
              "padded_activation_bytes": scenario.rectangular_tokens * topology.hidden * 2,
              "capacity_per_expert": layer_rows[0]["capacity_per_expert"],
              "logical_routed_tokens": sum(logical), "execution_routed_tokens": sum(execution),
              "dropped_tokens": sum(int(row["dropped_tokens"]) for row in layer_rows),
              "rerouted_tokens": sum(int(row["rerouted_tokens"]) for row in layer_rows),
              "dropped_tokens_per_layer": tuple(int(row["dropped_tokens"]) for row in layer_rows),
              "rerouted_tokens_per_layer": tuple(int(row["rerouted_tokens"]) for row in layer_rows),
              "logical_routed_tokens_per_layer": tuple(sum(row["logical_histogram"]) for row in layer_rows),
              "execution_routed_tokens_per_layer": tuple(sum(row["execution_histogram"]) for row in layer_rows),
              "layer_summaries": layer_rows,
              "hardware": {"alignment": layer_rows[0]["hardware"]["alignment_tokens"], "num_slices": num_slices,
                           "m_align_slice": m_align_slice,
                           "hardware_padded_tokens_first_layer": layer_rows[0]["hardware"]["hardware_padded_tokens"],
                           "padding_waste_tokens_first_layer": layer_rows[0]["hardware"]["padding_waste_tokens"]},
              "active_weight": _active_weight_metrics(tuple(execution_rows)),
              "conservation": {"passed": bool(checked and local_ok), "validator_detail": detail,
                               "local_flow_conservation": local_ok,
                               "logical_equals_top_k_times_valid": sum(logical) == scenario.top_k * scenario.valid_tokens,
                               "execution_plus_drop_equals_logical": sum(execution) + int(layer_rows[0]["dropped_tokens"]) == sum(logical)},
              "moe_spec": spec, "dataset_sha256": dataset_hash}
    if include_sensitivity:
        result["alpha_sensitivity"] = _sensitivity(scenario, num_slices, m_align_slice)
    return result


def routing_stats_export_eligible(result: dict[str, object]) -> tuple[bool, str]:
    scenario = result["scenario"]
    if scenario["layers"] != 27:
        return False, "routing-stats export requires exactly 27 MoE layers"
    if scenario["num_experts"] != 160 or scenario["top_k"] != 16:
        return False, "routing-stats export targets MiniCPM5 with 160 experts and top_k=16"
    if len(set(scenario["batch_seq_lens"])) != 1:
        return False, "routing-stats export requires equal sequence lengths"
    if int(result["dropped_tokens"]) != 0:
        return False, "routing-stats export rejects any dropped assignment"
    return True, "synthetic 27-layer equal-length capture has no dropped assignments"


def build_routing_stats_rows(result: dict[str, object]):
    """Build validated synthetic routing rows when the export constraints hold."""
    eligible, reason = routing_stats_export_eligible(result)
    if not eligible:
        raise ValueError(reason)
    from perf_agent.adapters.model_topology_adapter import MINICPM5_SOURCE
    from perf_agent.adapters.routing_trace_adapter import LayerRoute, RoutingDataset

    scenario = result["scenario"]
    topology = load_minicpm5_topology()
    dataset_id = f"synthetic-routing-{result['dataset_sha256'][:16]}"
    rows = []
    for layer, summary in enumerate(result["layer_summaries"], 1):
        rows.append(LayerRoute(model_id=MINICPM5_SOURCE.split(":")[0], config_hash=topology.config_hash,
                               dataset_id=dataset_id, sample_id="scenario-0000", source="synthetic", split="test",
                               batch=len(scenario["batch_seq_lens"]), sequence=scenario["batch_seq_lens"][0],
                               past=scenario["past"], layer=layer, layer_type="moe", top_k=topology.top_k,
                               histogram=tuple(summary["execution_histogram"]),
                               token_experts=tuple(tuple(ids) for ids in summary["execution_by_token"]),
                               e_score_correction_bias=(0.0,) * topology.experts))
    return RoutingDataset(tuple(rows))
