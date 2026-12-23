from __future__ import annotations

from perf_agent.engine.routing_scenarios import (
    RoutingScenario,
    analyze_routing_scenario,
    build_routing_stats_rows,
    routing_stats_export_eligible,
)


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
