"""Minimal replay subprocess entry point, isolated from unrelated CLI plugins."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.calibration.cli import add_routing_parser, add_tier1_options, apply_tier1_options
from perf_agent.ir.base import (
    OptimalityLevel,
    QuantFormat,
    ResidencyState,
    RunMode,
    SolverMode,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import make_q_gate_proj_workload, make_two_op_subgraph_workload
from perf_agent.orchestrator.runner import run_perf_analysis


def _parse_overrides(items: list[str]) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}, expected key=value")
        key, value = item.split("=", 1)
        value = value.strip()
        if value.lower() in {"true", "false"}:
            parsed: object = value.lower() == "true"
        else:
            try:
                parsed = float(value) if "." in value else int(value)
            except ValueError:
                parsed = value
        overrides[key.strip()] = parsed
    return overrides


def _run_perf_agent(args: argparse.Namespace) -> int:
    hw = apply_tier1_options(args, load_hardware_performance_ir(profile_id=args.profile))
    quant = QuantFormat(args.quant)
    if args.workload == "q_gate_proj":
        workload = make_q_gate_proj_workload(
            seq_len=args.seq_len, k_dim=args.k_dim, n_dim=args.n_dim, quant_format=quant
        )
    else:
        workload = make_two_op_subgraph_workload(
            seq_len=args.seq_len, quant_format=quant, residency_state=ResidencyState.RESIDENT_L1,
            include_tbd_vae=args.workload == "two_op_tbd_vae",
        )
    explicit_tiling = any(value is not None for value in (args.l1_tile, args.l0_tile, args.s_tile))
    l1_n = args.l1_tile if args.l1_tile is not None else 1024
    l0_n = args.l0_tile if args.l0_tile is not None else 128
    mappings = tuple(OperatorMapping(op_id=op.op_id, l1_tile_n=l1_n, l0_tile_n=l0_n, s_tile=args.s_tile)
                     for op in workload.operators)
    mapping = MappingIR(
        mapping_id=f"cli_{args.workload}_{args.solver}", solver_mode=SolverMode(args.solver),
        optimality_level=OptimalityLevel.SINGLE_POLICY, enable_auto_retile=args.auto_retile,
        ideal_overhead_ref=args.ideal_overhead_ref, operator_mappings=mappings,
    )
    if not explicit_tiling and args.workload in {"two_op", "two_op_tbd_vae"} and mapping.solver_mode == SolverMode.PHYSICS_STRICT:
        from perf_agent.engine.legality import auto_retile_mapping
        mapping, _ = auto_retile_mapping(workload, hw, mapping)
    out = run_perf_analysis(
        workload=workload, hw=hw, mapping=mapping, run_mode=RunMode(args.mode),
        assumption_overrides=_parse_overrides(args.override), store_root=args.store_root,
        output_dir=args.out_dir, replay_command=args.recorded_replay_command,
    )
    print(json.dumps({"run_id": out.result.run_id, "verdict": out.result.result_verdict.value,
                      "deterministic_signature": out.bundle.manifest.deterministic_signature if out.bundle else None},
                     sort_keys=True))
    return 0


def _run_minicpm(args: argparse.Namespace) -> int:
    from perf_agent.orchestrator.minicpm5 import deliver_minicpm5

    overrides = _parse_overrides(args.override)
    result = deliver_minicpm5(
        args.out_dir, run_mode=RunMode(args.mode), alpha=args.alpha, chunk_size=args.chunk_size,
        assumption_overrides=overrides, slice_name=args.slice,
        replay_command_override=args.recorded_replay_command,
    )
    print(json.dumps({"verdict": result["result_verdict"], "out_dir": str(args.out_dir)}))
    return 0 if result["result_verdict"] in {"COMPLETE", "PARTIAL"} else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--workload", choices=("q_gate_proj", "two_op", "two_op_tbd_vae"), default="q_gate_proj")
    run.add_argument("--profile", default="npu_a1_perform_4slice")
    run.add_argument("--mode", choices=("official", "scenario"), default="official")
    run.add_argument("--solver", choices=("physics-strict", "v6-compat"), default="physics-strict")
    run.add_argument("--seq-len", type=int, default=256)
    run.add_argument("--k-dim", type=int, default=2048)
    run.add_argument("--n-dim", type=int, default=8192)
    run.add_argument("--quant", choices=[q.value for q in QuantFormat], default=QuantFormat.W4A16_RAW.value)
    run.add_argument("--l1-tile", type=int, default=None)
    run.add_argument("--l0-tile", type=int, default=None)
    run.add_argument("--s-tile", type=int, default=None)
    run.add_argument("--auto-retile", action="store_true")
    run.add_argument("--ideal-overhead-ref", action="store_true")
    run.add_argument("--override", action="append", default=[])
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--store-root", type=Path, required=True)
    run.add_argument("--recorded-replay-command", required=True)
    add_tier1_options(run)
    # The calibration CLI owns routing argument validation and lowering. The
    # worker only substitutes an isolated output path and the recorded command.
    routing = add_routing_parser(sub)
    routing.add_argument("--recorded-replay-command", required=True)
    from perf_agent.serving_cli import add_ingest_parser

    ingest = add_ingest_parser(sub)
    ingest.add_argument("--recorded-replay-command", required=True)
    minicpm = sub.add_parser("minicpm5")
    minicpm.add_argument("--mode", choices=("official", "scenario"), default="scenario")
    minicpm.add_argument("--alpha", type=float, default=1.0)
    minicpm.add_argument("--chunk-size", type=int, default=None)
    minicpm.add_argument("--override", action="append", default=[])
    minicpm.add_argument("--slice", required=True)
    minicpm.add_argument("--out-dir", type=Path, required=True)
    minicpm.add_argument("--recorded-replay-command", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run_perf_agent(args)
    if args.command == "routing-stats":
        from perf_agent.calibration.cli import run as run_routing
        return run_routing(args, replay_command_override=args.recorded_replay_command)
    if args.command == "ingest-model":
        from perf_agent.serving_cli import run as run_ingest
        return run_ingest(args, replay_command_override=args.recorded_replay_command)
    return _run_minicpm(args)


if __name__ == "__main__":
    raise SystemExit(main())
