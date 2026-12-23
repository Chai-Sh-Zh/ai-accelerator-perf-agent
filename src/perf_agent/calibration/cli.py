"""Command line adapters for independent trace calibration and routing captures."""

from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import asdict
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.profiler_trace_adapter import load_traces
from perf_agent.adapters.routing_trace_adapter import load_routing_dataset
from perf_agent.calibration.core import (
    CalibrationStore,
    approve,
    correction_summaries,
    diagnose,
    fit_calibration,
    load_tier1,
)
from perf_agent.ir.base import OptimalityLevel, RunMode, SolverMode, canonical_json, sha256_bytes, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OperatorMapping


def add_tier1_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Approved independent Tier 1 parameters (supply all four)")
    group.add_argument("--calibration-store", type=Path, help="Directory containing calibration records")
    group.add_argument("--calibration-version", help="Full SHA-256 version of an approved Tier 1 record")
    group.add_argument("--cache-state", choices=("cold", "hot"), help="Device cache regime of this run")
    group.add_argument("--sw-revision", help="Compiler/runtime revision of this run")


def apply_tier1_options(args: argparse.Namespace, hw_ir: HardwarePerformanceIR) -> HardwarePerformanceIR:
    options = (args.calibration_store, args.calibration_version, args.cache_state, args.sw_revision)
    if all(value is None for value in options):
        return hw_ir
    if not all(options):
        raise ValueError("Supply --calibration-store, --calibration-version, --cache-state and --sw-revision together")
    if getattr(args, 'ideal_overhead_ref', False) or getattr(args, 'solver', None) == 'v6-compat':
        raise ValueError("Tier 1 parameters require physics-strict prediction outside reference mode")
    return load_tier1(hw_ir, store=args.calibration_store, version=args.calibration_version,
                      cache_state=args.cache_state, sw_revision=args.sw_revision)


def add_calibration_parser(sub: argparse._SubParsersAction) -> None:
    calibrate = sub.add_parser("calibrate", help="Fit and persist an independent trace calibration record")
    calibrate.add_argument("--trace", type=Path, required=True)
    calibrate.add_argument("--expected-input-sha256", help="Verify trace file bytes before fitting or publication")
    calibrate.add_argument("--out-store", type=Path, required=True)
    calibrate.add_argument("--hw-cfg-dir", type=Path)
    calibrate.add_argument("--reviewer", help="Publish after explicit Tier 0/1/2 checks are supplied")
    calibrate.add_argument("--checks", type=Path, help="JSON array containing the three zero-regression checks")
    calibrate.add_argument("--base-store", type=Path,
                           help="Calibration store containing approved lower-tier base records")

    add_routing_parser(sub)


def add_routing_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    routing = sub.add_parser("routing-stats", help="Validate per-layer MiniCPM5 routing and emit Workload IR")
    routing.add_argument("--input", type=Path, required=True)
    routing.add_argument("--expected-input-sha256", help="Verify routing file bytes against the recorded digest")
    routing.add_argument("--out-dir", type=Path, required=True)
    routing.add_argument("--sample-id")
    routing.add_argument("--split", choices=("train", "validation", "test"))
    routing.add_argument("--batch", type=int)
    routing.add_argument("--sequence", type=int)
    routing.add_argument("--past", type=int)
    routing.add_argument("--hw-cfg-dir", type=Path)
    routing.add_argument("--predict", action="store_true", help="Run the standard deterministic Gate 1-4 prediction")
    add_tier1_options(routing)
    return routing


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(value), encoding="utf-8")


def run(args: argparse.Namespace, *, replay_command_override: str | None = None) -> int:
    if args.command == "calibrate":
        hw = load_hardware_performance_ir(hw_cfg_dir=args.hw_cfg_dir)
        snapshot = args.trace.read_bytes()
        input_digest = sha256_bytes(snapshot)
        if args.expected_input_sha256 is not None and args.expected_input_sha256 != input_digest:
            raise ValueError("Trace input SHA-256 differs from --expected-input-sha256")
        record = fit_calibration(load_traces(args.trace, snapshot=snapshot), hw)
        base_store = None
        if args.reviewer is not None:
            if args.checks is None:
                raise ValueError("--reviewer requires --checks with Tier 0/1/2 evidence")
            checks = json.loads(args.checks.read_text(encoding="utf-8"))
            if not isinstance(checks, list):
                raise ValueError("--checks must contain a JSON array of Tier 0/1/2 checks")
            if {fit.tier for fit in record.fits} != {1}:
                if args.base_store is None:
                    raise ValueError('Upper-tier publication requires --base-store')
                base_store = CalibrationStore(args.base_store)
            record = approve(record, hw=hw, checks=tuple(checks), reviewer=args.reviewer,
                             store=base_store)
        elif args.checks is not None:
            raise ValueError("--checks requires an explicit --reviewer")
        store = CalibrationStore(args.out_store)
        version = store.save(record)
        payload = dict(version=version, approved=record.approved,
                       input_sha256=input_digest, dataset_sha256=sha256_obj(record.traces),
                       configured_spec_sha256=record.configured_spec_sha256,
                       hw_cfg_commit_sha=record.hw_cfg_commit_sha,
                       groups=[fit.group for fit in record.fits],
                       fits=record.fits,
                       corrections=correction_summaries(record, hw=hw, store=base_store),
                       diagnostics=[dict(trace_id=t.trace_id, evidence_id=t.evidence_id,
                                         measured_device_cycles=t.cycles, steps=diagnose(t))
                                    for t in record.traces],
                       coverage_tag="extrapolated")
        print(canonical_json(payload), end="")
        return 0

    dataset = load_routing_dataset(args.input, expected_input_sha256=args.expected_input_sha256)
    first = dataset.rows[0]
    split = args.split or first.split
    split_first = next((row for row in dataset.rows if row.split == split), None)
    if split_first is None:
        raise ValueError(f"No samples in split {split!r}")
    sample_id = args.sample_id or split_first.sample_id
    sample_first = next((row for row in dataset.rows if row.sample_id == sample_id and row.split == split), None)
    if sample_first is None:
        raise ValueError(f"No sample {sample_id!r} in split {split!r}")
    selected = dataset.sample(sample_id, split=split, batch=sample_first.batch if args.batch is None else args.batch,
                              sequence=sample_first.sequence if args.sequence is None else args.sequence,
                              past=sample_first.past if args.past is None else args.past)
    batch, sequence, past = selected[0].batch, selected[0].sequence, selected[0].past
    hw = apply_tier1_options(args, load_hardware_performance_ir(hw_cfg_dir=args.hw_cfg_dir))
    if not args.predict and hw.measured_effective.calibration_version:
        raise ValueError("Tier 1 calibration requires --predict for routing-stats")
    summary = dataset.summary()
    from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph

    graph = build_minicpm5_graph(
        hw, batch=batch, sequence=sequence, past=past,
        routing_histograms=tuple(row.histogram for row in selected),
        routing_dataset_id=selected[0].dataset_id, routing_dataset_sha256=summary["dataset_sha256"],
        routing_source=selected[0].source, routing_split=selected[0].split,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / "routing_summary.json", summary)
    _write_json(args.out_dir / "routing_shape_comparison.json", dataset.shape_metrics(hw))
    _write_json(args.out_dir / "workload_ir.json", graph)
    result: dict[str, object] = {"routing_summary": summary, "workload_id": graph.workload_id,
                                 "routing_dataset_sha256": summary["dataset_sha256"],
                                 "coverage_tag": "extrapolated"}
    if args.predict:
        from perf_agent.engine.coarse_des import schedule_workload
        from perf_agent.engine.legality import auto_retile_mapping
        from perf_agent.orchestrator.runner import run_perf_analysis

        mapping = MappingIR(mapping_id="routing_capture", solver_mode=SolverMode.PHYSICS_STRICT,
                            optimality_level=OptimalityLevel.SINGLE_POLICY, enable_auto_retile=True,
                            operator_mappings=tuple(OperatorMapping(op_id=op.op_id, assigned_engine=op.engine_hint)
                                                   for op in graph.operators))
        mapping, _ = auto_retile_mapping(graph, hw, mapping)
        overrides = {"w4a16_g128_block_quant_restriction": False, "trans_l1_bw_bytes": 64,
                     "rvv_fallback_cycles": "parametric_excluded"}
        replay = ["perf-agent", "routing-stats", "--predict", "--input", str(args.input.resolve()),
                  "--sample-id", sample_id, "--split", split, "--out-dir", str(args.out_dir),
                  "--batch", str(batch), "--sequence", str(sequence), "--past", str(past),
                  "--expected-input-sha256", dataset.input_sha256]
        for key in ("hw_cfg_dir", "calibration_store", "calibration_version", "cache_state", "sw_revision"):
            if getattr(args, key) is not None:
                replay.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
        replay_command = replay_command_override or shlex.join(replay)
        prediction = run_perf_analysis(workload=graph, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
                                       output_dir=args.out_dir / "prediction", assumption_overrides=overrides,
                                       replay_command=replay_command)
        result["prediction_assumption_overrides"] = overrides
        result["prediction_calibration_version"] = hw.measured_effective.calibration_version
        result["prediction_sample_id"] = sample_id
        result["prediction_split"] = split
        result["prediction_verdict"] = prediction.result.result_verdict.value
        result["prediction_run_dir"] = str(prediction.bundle.run_dir) if prediction.bundle else None

        # Run the same shape with the frozen theoretical routing path. This is
        # a software attribution pair, so the captured route source remains
        # explicit and neither run is presented as a hardware measurement.
        theoretical_graph = build_minicpm5_graph(
            hw, batch=batch, sequence=sequence, past=past,
            routing_histograms=None,
        )
        theoretical_mapping = MappingIR(
            mapping_id="routing_theoretical", solver_mode=SolverMode.PHYSICS_STRICT,
            optimality_level=OptimalityLevel.SINGLE_POLICY, enable_auto_retile=True,
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id, assigned_engine=op.engine_hint)
                                   for op in theoretical_graph.operators),
        )
        theoretical_mapping, _ = auto_retile_mapping(theoretical_graph, hw, theoretical_mapping)
        theoretical = run_perf_analysis(
            workload=theoretical_graph, hw=hw, mapping=theoretical_mapping,
            run_mode=RunMode.SCENARIO, output_dir=args.out_dir / "theoretical_prediction",
            assumption_overrides=overrides,
            replay_command=replay_command,
        )
        captured_cycles = float(prediction.result.total_cycles)
        theoretical_cycles = float(theoretical.result.total_cycles)
        result["routing_source_attribution"] = {
            "captured_source": selected[0].source,
            "captured_dataset_id": selected[0].dataset_id,
            "captured_dataset_sha256": summary["dataset_sha256"],
            "captured_input_sha256": dataset.input_sha256,
            "captured_prediction_cycles": captured_cycles,
            "theoretical_prediction_cycles": theoretical_cycles,
            "captured_minus_theoretical_cycles": captured_cycles - theoretical_cycles,
            "captured_prediction_verdict": prediction.result.result_verdict.value,
            "theoretical_prediction_verdict": theoretical.result.result_verdict.value,
            "evidence_type": "ANALYTICAL_DERIVATION",
            "hardware_measurement": False,
        }
        result["theoretical_prediction_run_dir"] = (
            str(theoretical.bundle.run_dir) if theoretical.bundle else None
        )
        schedules = {}
        for name, workload, run_mapping, run in (
            ("captured", graph, mapping, prediction),
            ("theoretical", theoretical_graph, theoretical_mapping, theoretical),
        ):
            if run.result.result_verdict.value not in {"COMPLETE", "PARTIAL"}:
                schedules[name] = {"status": "unavailable", "prediction_verdict": run.result.result_verdict.value}
                continue
            schedule = schedule_workload(workload, hw, run.result.operator_results, run_mapping)
            schedules[name] = {"status": "completed", **asdict(schedule)}
        des_result = {
            "scope": "full graph in WorkloadIR submission order with analytical operator durations",
            "coverage_tag": "extrapolated", "evidence_type": "ANALYTICAL_DERIVATION",
            "hardware_measurement": False, "input_sha256": dataset.input_sha256,
            "dataset_sha256": summary["dataset_sha256"], "source": selected[0].source,
            "schedules": schedules,
        }
        if all(value["status"] == "completed" for value in schedules.values()):
            des_result["captured_minus_theoretical_cycles"] = (
                schedules["captured"]["makespan"] - schedules["theoretical"]["makespan"]
            )
        _write_json(args.out_dir / "routing_des_comparison.json", des_result)
        result["routing_des_comparison"] = str(args.out_dir / "routing_des_comparison.json")
    _write_json(args.out_dir / "routing_result.json", result)
    print(canonical_json(result), end="")
    return 0
