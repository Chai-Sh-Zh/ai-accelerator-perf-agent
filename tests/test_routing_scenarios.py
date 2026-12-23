from __future__ import annotations

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.routing_trace_adapter import load_routing_dataset
from perf_agent.engine.routing_scenarios import (
    RoutingScenario,
    analyze_routing_scenario,
    build_routing_stats_rows,
    routing_stats_export_eligible,
)
from perf_agent.ir.base import canonical_json


def test_packed_padding_and_alpha_sensitivity_are_deterministic() -> None:
    scenario = RoutingScenario(batch_seq_lens=(8, 4, 2), distribution="zipf", seed=41)
    first = analyze_routing_scenario(scenario)
    second = analyze_routing_scenario(scenario)
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert first["valid_tokens"] == 14
    assert first["rectangular_tokens"] == 24
    assert first["rectangular_padding"] == 10
    assert [row["requested_alpha"] for row in first["alpha_sensitivity"]] == [1.0, 2.0, 3.5]
    assert first["conservation"]["passed"] is True


def test_capacity_drop_and_reroute_flow_conservation() -> None:
    scenario = RoutingScenario(batch_seq_lens=(32,), moe_capacity_factor=0.2,
                               distribution="balanced", overflow_policy="reroute")
    result = analyze_routing_scenario(scenario, include_sensitivity=False)
    assert result["conservation"]["passed"] is True
    assert result["rerouted_tokens"] > 0 or result["dropped_tokens"] > 0
    row = result["layer_summaries"][0]
    assert sum(row["overflow_out"]) == row["rerouted_tokens"] + row["dropped_tokens"]
    assert sum(row["execution_histogram"]) + row["dropped_tokens"] == 16 * 32


def test_routing_stats_export_requires_equal_length_and_no_drop() -> None:
    good = analyze_routing_scenario(RoutingScenario(batch_seq_lens=(16,)), include_sensitivity=False)
    assert routing_stats_export_eligible(good)[0]
    dataset = build_routing_stats_rows(good)
    assert len(dataset.rows) == 27
    assert dataset.rows[0].source == "synthetic"
    bad = analyze_routing_scenario(RoutingScenario(batch_seq_lens=(16, 8)), include_sensitivity=False)
    assert routing_stats_export_eligible(bad)[0] is False


def test_rerouted_choices_roundtrip_into_capture_shape_metrics(tmp_path) -> None:
    scenario = RoutingScenario(batch_seq_lens=(16,), distribution="zipf", seed=7, moe_capacity_factor=2)
    result = analyze_routing_scenario(scenario, include_sensitivity=False)
    assert result["rerouted_tokens"] > 0 and result["dropped_tokens"] == 0
    exported = build_routing_stats_rows(result)
    path = tmp_path / "routing_dataset.json"
    path.write_text(canonical_json(exported.rows), encoding="utf-8")
    parsed = load_routing_dataset(path)
    assert parsed.rows == exported.rows
    assert parsed.summary()["token_capture_rows"] == 27
    sample = parsed.shape_metrics(load_hardware_performance_ir())["samples"][0]
    assert sample["active_routed_weight_bytes"] == result["active_weight"]["active_routed_weight_bytes"]
    for layer, synthetic, parsed_layer in zip(sample["layers"], result["layer_summaries"], parsed.rows, strict=True):
        assert parsed_layer.token_experts == synthetic["execution_by_token"]
        assert layer["hardware_padded_rows"] == synthetic["hardware"]["hardware_padded_tokens"]
        assert layer["padding_waste_fraction"] == synthetic["hardware"]["padding_waste_fraction"]
