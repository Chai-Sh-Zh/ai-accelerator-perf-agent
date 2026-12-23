"""CLI adapter for synthetic MoE routing scenarios."""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

from perf_agent.engine.routing_scenarios import (
    RoutingScenario,
    analyze_routing_scenario,
    build_routing_stats_rows,
)
from perf_agent.ir.base import canonical_json, sha256_bytes


def register_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("routing-scenarios", help="Analyze deterministic synthetic MoE routing scenarios")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-seq-lens", default="128", help="Comma-separated sequence lengths")
    parser.add_argument("--ragged-batching-mode", choices=("packed", "padded"), default="packed")
    parser.add_argument("--moe-capacity-factor", type=float, default=None)
    parser.add_argument("--overflow-policy", choices=("drop", "reroute", "drop_then_reroute", "reroute_then_drop"), default="reroute")
    parser.add_argument("--distribution", choices=("balanced", "zipf", "dirichlet"), default="balanced")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--zipf-exponent", type=float, default=1.2)
    parser.add_argument("--dirichlet-concentration", type=float, default=1.0)
    parser.add_argument("--past", type=int, default=0)
    parser.add_argument("--layers", type=int, default=27)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--export-routing-stats", action="store_true")


def _write_bundle(out_dir: Path, artifacts: dict[str, object]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, payload in sorted(artifacts.items()):
        data = payload if isinstance(payload, bytes) else canonical_json(payload).encode("utf-8")
        (out_dir / name).write_bytes(data)
        hashes[name] = sha256_bytes(data)
    (out_dir / "artifact_manifest.json").write_text(canonical_json(hashes), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    try:
        lengths = tuple(int(value.strip()) for value in args.batch_seq_lens.split(",") if value.strip())
        scenario = RoutingScenario(batch_seq_lens=lengths, ragged_batching_mode=args.ragged_batching_mode,
                                   moe_capacity_factor=args.moe_capacity_factor, overflow_policy=args.overflow_policy,
                                   distribution=args.distribution, seed=args.seed, alpha=args.alpha,
                                   zipf_exponent=args.zipf_exponent,
                                   dirichlet_concentration=args.dirichlet_concentration, past=args.past,
                                   layers=args.layers)
        result = analyze_routing_scenario(scenario, include_sensitivity=not args.no_sensitivity)
        artifacts: dict[str, object] = {"routing_scenario.json": scenario, "routing_scenario_result.json": result}
        if args.export_routing_stats:
            dataset = build_routing_stats_rows(result)
            artifacts["routing_dataset.json"] = [row for row in dataset.rows]
            artifacts["routing_dataset_summary.json"] = dataset.summary()
            result["routing_stats_export"] = "routing_dataset.json"
            artifacts["routing_scenario_result.json"] = result
        _write_bundle(args.out_dir, artifacts)
        print(canonical_json({"result_verdict": "COMPLETE", "out_dir": str(args.out_dir),
                              "dataset_sha256": result["dataset_sha256"],
                              "dropped_tokens": result["dropped_tokens"],
                              "rerouted_tokens": result["rerouted_tokens"]}), end="")
        return 0
    except (OSError, TypeError, ValueError, KeyError) as exc:
        diagnostic = {"result_verdict": "INVALID", "diagnostic": str(exc)}
        with contextlib.suppress(OSError):
            _write_bundle(args.out_dir, {"input_diagnostic.json": diagnostic})
        print(canonical_json(diagnostic), end="")
        return 2
