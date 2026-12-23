"""Deterministic CLI for accelerator analysis, simulation and calibration."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import (
    load_hardware_performance_ir,
    run_hw_cfg_baseline_check,
    verify_snapshot_matches_live_repo,
)
from perf_agent.calibration.cli import add_calibration_parser, add_tier1_options, apply_tier1_options
from perf_agent.engine.legality import auto_retile_mapping
from perf_agent.ir.base import (
    OptimalityLevel,
    QuantFormat,
    ResidencyState,
    RunMode,
    SolverMode,
)
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import (
    make_q_gate_proj_workload,
    make_two_op_subgraph_workload,
)
from perf_agent.orchestrator.runner import run_perf_analysis


def _parse_overrides(raw_items: list[str]) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid --override {item!r}; expected key=value")
        k, v = item.split("=", 1)
        key = k.strip()
        val_s = v.strip()
        if val_s.lower() in {"true", "false"}:
            overrides[key] = val_s.lower() == "true"
        else:
            try:
                overrides[key] = float(val_s) if "." in val_s else int(val_s)
            except ValueError:
                overrides[key] = val_s
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perf-agent",
        description="Deterministic NPU-A1 performance analysis, simulation and calibration",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    minicpm = sub.add_parser("minicpm5", help="Export the M1b prediction series, evidence and lower bounds")
    minicpm.add_argument("--out-dir", type=Path, required=True)
    minicpm.add_argument("--reference-dir", type=Path, help="Optional pinned arch_model checkout")
    minicpm.add_argument("--linear-diagnostics", action="store_true", help="Run typed linear subset diagnostics")
    minicpm.add_argument("--mode", choices=("official", "scenario"), default="scenario")
    minicpm.add_argument("--alpha", type=float, default=1.0)
    minicpm.add_argument("--chunk-size", type=int, default=None)
    minicpm.add_argument("--override", action="append", default=[])
    minicpm.add_argument("--slice", help="Run one named MiniCPM5 graph prediction case")

    run_p = sub.add_parser("run", help="Run deterministic performance analysis and export IR + reports")
    run_p.add_argument(
        "--workload",
        choices=("q_gate_proj", "two_op", "two_op_tbd_vae"),
        default="q_gate_proj",
        help="Built-in Phase 1A workload preset",
    )
    run_p.add_argument("--profile", default="npu_a1_perform_4slice", help="Hardware profile ID")
    run_p.add_argument("--hw-cfg-dir", type=Path, default=None, help="Optional live hw_cfg repo path")
    run_p.add_argument("--mode", choices=("official", "scenario"), default="official")
    run_p.add_argument("--solver", choices=("physics-strict", "v6-compat"), default="physics-strict")
    run_p.add_argument("--seq-len", type=int, default=256, help="Input token count S")
    run_p.add_argument("--k-dim", type=int, default=2048, help="Input dimension K (for q_gate_proj)")
    run_p.add_argument("--n-dim", type=int, default=8192, help="Output dimension N (for q_gate_proj)")
    run_p.add_argument("--quant", choices=[q.value for q in QuantFormat], default=QuantFormat.W4A16_RAW.value)
    run_p.add_argument("--l1-tile", type=int, default=None, help="L1 output tile N1 (defaults to preset legal tiling)")
    run_p.add_argument("--l0-tile", type=int, default=None, help="L0 output tile N0 (defaults to preset legal tiling)")
    run_p.add_argument("--s-tile", type=int, default=None, help="Optional token S-tile override")
    run_p.add_argument("--auto-retile", action="store_true", help="Enable deterministic auto-retiling on SRAM overflow")
    run_p.add_argument("--ideal-overhead-ref", action="store_true", help="Run ideal-overhead reference mode")
    run_p.add_argument("--override", action="append", default=[], help="Scenario override key=value (repeatable)")
    run_p.add_argument("--store-root", type=Path, default=None, help="SQLite/content store root directory")
    run_p.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory for delivery bundle")
    add_tier1_options(run_p)

    ver_p = sub.add_parser("verify-hw-cfg", help="Verify hw_cfg header parsing, snapshot parity, and 51-test check.sh")
    ver_p.add_argument("--hw-cfg-dir", type=Path, required=True, help="Path to read-only hw_cfg repository")
    ver_p.add_argument("--run-check-sh", action="store_true", help="Execute read-only tools/check.sh (51 tests)")
    from perf_agent.compiler_cli import register_parser as register_compiler_parser
    from perf_agent.routing_scenario_cli import register_parser as register_routing_scenario_parser
    from perf_agent.serving_cli import register_parser as register_serving_parser
    from perf_agent.sweep_cli import register_parser as register_sweep_parser

    register_compiler_parser(sub)
    register_serving_parser(sub)
    register_routing_scenario_parser(sub)
    add_calibration_parser(sub)
    register_sweep_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "import-descriptors":
        from perf_agent.compiler_cli import run

        return run(args)
    if args.command in {"serve", "ingest-model"}:
        from perf_agent.serving_cli import run

        return run(args)
    if args.command == "routing-scenarios":
        from perf_agent.routing_scenario_cli import run

        return run(args)
    if args.command in {"calibrate", "routing-stats"}:
        from perf_agent.calibration.cli import run

        return run(args)
    if args.command == "sweep":
        from perf_agent.sweep_cli import run

        return run(args)
    if args.command == "minicpm5":
        from perf_agent.orchestrator.minicpm5 import deliver_minicpm5

        result = deliver_minicpm5(args.out_dir, reference_dir=args.reference_dir,
                                  include_linear_diagnostics=args.linear_diagnostics,
                                  run_mode=RunMode(args.mode), alpha=args.alpha,
                                  chunk_size=args.chunk_size,
                                  assumption_overrides=_parse_overrides(args.override),
                                  slice_name=args.slice)
        print(json.dumps({"verdict": result["result_verdict"], "out_dir": str(args.out_dir)}))
        return 0 if result["result_verdict"] in {"COMPLETE", "PARTIAL"} else 1

    if args.command == "verify-hw-cfg":
        hw_ir = load_hardware_performance_ir(hw_cfg_dir=args.hw_cfg_dir)
        parity = verify_snapshot_matches_live_repo(args.hw_cfg_dir)
        payload: dict[str, object] = {
            "profile_id": hw_ir.profile_id,
            "display_name": hw_ir.display_name,
            "commit_sha": hw_ir.hw_cfg_commit_sha,
            "snapshot_byte_parity": parity,
            "all_snapshot_files_match": all(parity.values()),
        }
        if args.run_check_sh:
            chk = run_hw_cfg_baseline_check(args.hw_cfg_dir)
            payload["check_sh"] = {
                "passed": chk.passed,
                "tests_run": chk.tests_run,
                "skipped": chk.skipped,
                "commit_sha": chk.commit_sha,
            }
        print(json.dumps(payload, indent=2, sort_keys=True))
        if not payload["all_snapshot_files_match"]:
            return 2
        if args.run_check_sh and not payload["check_sh"]["passed"]:  # type: ignore[index]
            return 3
        return 0

    # args.command == "run"
    quant = QuantFormat(args.quant)
    hw_ir = load_hardware_performance_ir(profile_id=args.profile, hw_cfg_dir=args.hw_cfg_dir)
    hw_ir = apply_tier1_options(args, hw_ir)

    if args.workload == "q_gate_proj":
        wl = make_q_gate_proj_workload(
            seq_len=args.seq_len, k_dim=args.k_dim, n_dim=args.n_dim, quant_format=quant
        )
    elif args.workload == "two_op":
        wl = make_two_op_subgraph_workload(
            seq_len=args.seq_len,
            quant_format=quant,
            residency_state=ResidencyState.RESIDENT_L1,
            include_tbd_vae=False,
        )
    else:
        wl = make_two_op_subgraph_workload(
            seq_len=args.seq_len,
            quant_format=quant,
            residency_state=ResidencyState.RESIDENT_L1,
            include_tbd_vae=True,
        )

    explicit_tiling = (args.l1_tile is not None) or (args.l0_tile is not None) or (args.s_tile is not None)
    l1_n = args.l1_tile if args.l1_tile is not None else 1024
    l0_n = args.l0_tile if args.l0_tile is not None else 128

    op_mappings = tuple(
        OperatorMapping(op_id=op.op_id, l1_tile_n=l1_n, l0_tile_n=l0_n, s_tile=args.s_tile)
        for op in wl.operators
    )
    mapping = MappingIR(
        mapping_id=f"cli_{args.workload}_{args.solver}",
        solver_mode=SolverMode(args.solver),
        optimality_level=OptimalityLevel.SINGLE_POLICY,
        enable_auto_retile=bool(args.auto_retile),
        ideal_overhead_ref=bool(args.ideal_overhead_ref),
        operator_mappings=op_mappings,
    )
    # Built-in multi-op presets default to legal per-op SRAM tiling unless user explicitly overrides tiles
    if not explicit_tiling and args.workload in {"two_op", "two_op_tbd_vae"} and mapping.solver_mode == SolverMode.PHYSICS_STRICT:
        mapping, _ = auto_retile_mapping(wl, hw_ir, mapping)
    overrides = _parse_overrides(args.override)
    # Normalize replay_command by omitting transient output/store paths so RunManifest stays byte-identical across replays
    raw_argv = list(argv if argv is not None else sys.argv[1:])
    norm_tokens: list[str] = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok in {"--out-dir", "--store-root"}:
            skip_next = True
            continue
        if tok.startswith("--out-dir=") or tok.startswith("--store-root="):
            continue
        norm_tokens.append(tok)
    replay_cmd = shlex.join(["perf-agent", *norm_tokens])

    out = run_perf_analysis(
        workload=wl,
        hw=hw_ir,
        mapping=mapping,
        run_mode=RunMode(args.mode),
        assumption_overrides=overrides,
        store_root=args.store_root,
        output_dir=args.out_dir,
        replay_command=replay_cmd,
    )
    summary_obj = {
        "run_id": out.result.run_id,
        "verdict": out.result.result_verdict.value,
        "run_mode": out.result.run_mode.value,
        "solver_mode": out.result.solver_mode.value,
        "scenario_watermark": out.result.scenario_watermark,
        "total_cycles": round(out.result.total_cycles, 4),
        "total_time_ms": round(out.result.total_time_ms, 6),
        "eta_eff_pct": (
            round(out.result.aggregate_mac_util.eta_eff_engine * 100.0, 4)
            if out.result.aggregate_mac_util.eta_eff_engine is not None
            else "N/A"
        ),
        "run_dir": str(out.bundle.run_dir) if out.bundle else None,
        "deterministic_signature": out.bundle.manifest.deterministic_signature if out.bundle else None,
    }
    print(json.dumps(summary_obj, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
