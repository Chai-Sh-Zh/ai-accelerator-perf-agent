"""CLI registration for explicit serving scenarios and local model ingestion."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

from perf_agent.ir.base import canonical_json, sha256_bytes


def register_parser(sub: argparse._SubParsersAction) -> None:
    serve = sub.add_parser("serve", help="Evaluate an explicit Level 2 arrival, KV and scheduler scenario")
    serve.add_argument("--input", type=Path, required=True)
    serve.add_argument("--out-dir", type=Path, required=True)
    add_ingest_parser(sub)


def add_ingest_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    ingest = sub.add_parser("ingest-model", help="Inspect HF/Safetensors or ONNX with optional safe MatMul lowering")
    ingest.add_argument("--format", choices=("hf", "onnx"), required=True)
    ingest.add_argument("--input", type=Path, required=True)
    ingest.add_argument("--out-dir", type=Path, required=True)
    ingest.add_argument("--hf-inspect", type=Path, help="Trusted hf_inspect.py for offline subprocess cross-check")
    ingest.add_argument("--expected-config-hash")
    ingest.add_argument("--expected-metadata-hash")
    ingest.add_argument("--lower", action="store_true", help="Emit supported Workload IR or fail explicitly")
    ingest.add_argument("--predict", action="store_true", help="Run the standard hardware, mapping and Gate 1–4 pipeline")
    ingest.add_argument("--weight", help="HF [out,in] F16/BF16 linear weight to lower")
    ingest.add_argument("--tokens", type=int, help="Explicit token count for selected HF linear")
    ingest.add_argument("--hf-mlp-prefix", help="Explicit HF SwiGLU MLP module prefix, for example model.layers.0.mlp")
    ingest.add_argument("--dim", action="append", default=[], metavar="NAME=VALUE",
                        help="Bind an ONNX symbolic dimension, repeatable")
    ingest.add_argument("--vae-elem-per-cycle-per-slice", type=int,
                        help="Explicit VAE element-rate assumption in [1, 64]")
    return ingest


def _write_bundle(out: Path, artifacts: dict[str, object]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, payload in sorted(artifacts.items()):
        data = (payload if isinstance(payload, str) else canonical_json(payload)).encode("utf-8")
        (out / name).write_bytes(data)
        hashes[name] = sha256_bytes(data)
    (out / "artifact_manifest.json").write_text(canonical_json(hashes), encoding="utf-8")


def run(args: argparse.Namespace, *, replay_command_override: str | None = None) -> int:
    try:
        if args.command == "serve":
            from perf_agent.engine.serving_level2 import ServingScenario, simulate_serving
            from perf_agent.reporting.serving import serving_reports

            payload = json.loads(args.input.read_text(encoding="utf-8"))
            scenario = ServingScenario.from_dict(payload)
            result = simulate_serving(scenario)
            artifacts = {"serving_result.json": result, "serving_scenario.json": payload,
                         **serving_reports(result)}
            if "arrival_distribution" in payload:
                replay = dict(payload)
                replay.pop("arrival_distribution")
                replay["arrivals"] = [vars(request) for request in scenario.arrivals]
                artifacts["serving_trace.json"] = replay
            _write_bundle(args.out_dir, artifacts)
            print(canonical_json({"verdict": result["result_verdict"], "summary": result["summary"]}), end="")
            return 0
        from perf_agent.adapters.model_ingest import (
            hf_linear_workload,
            hf_mlp_workload,
            inspect_hf_snapshot,
            inspect_onnx,
            onnx_linear_workload,
        )

        if args.predict and not args.lower:
            raise ValueError("--predict requires --lower")
        if args.vae_elem_per_cycle_per_slice is not None and not 1 <= args.vae_elem_per_cycle_per_slice <= 64:
            raise ValueError("--vae-elem-per-cycle-per-slice must be in [1,64]")
        if args.format == "hf":
            if args.hf_mlp_prefix is not None and args.weight is not None:
                raise ValueError("Choose one HF lowering selection")
            if args.dim:
                raise ValueError("--dim is ONNX-specific")
            inventory = inspect_hf_snapshot(args.input, hf_inspect=args.hf_inspect,
                                             expected_config_hash=args.expected_config_hash,
                                             expected_metadata_hash=args.expected_metadata_hash)
        else:
            if any(v is not None for v in (args.hf_inspect, args.expected_metadata_hash, args.weight, args.tokens, args.hf_mlp_prefix)):
                raise ValueError("HF-specific arguments cannot be used with ONNX")
            inventory = inspect_onnx(args.input, expected_config_hash=args.expected_config_hash)
        verdict = None
        artifacts: dict[str, object] = {"model_inventory.json": inventory}
        if args.lower:
            if args.format == "hf":
                if args.hf_mlp_prefix is not None:
                    if args.tokens is None or args.weight is not None:
                        raise ValueError("HF MLP lowering requires --hf-mlp-prefix and --tokens")
                    workload = hf_mlp_workload(inventory, args.hf_mlp_prefix, args.tokens)
                else:
                    if args.weight is None or args.tokens is None:
                        raise ValueError("HF lowering requires --weight and --tokens")
                    workload = hf_linear_workload(inventory, args.weight, args.tokens)
            else:
                bindings = {}
                for binding in args.dim:
                    if "=" not in binding:
                        raise ValueError("--dim expects NAME=VALUE")
                    name, raw_value = binding.split("=", 1)
                    if not name or not raw_value.isdecimal() or name in bindings:
                        raise ValueError("--dim must uniquely bind NAME to a positive integer")
                    bindings[name] = int(raw_value)
                workload = onnx_linear_workload(inventory, bindings)
            from perf_agent.ir.schema_validator import load_ir_schema, validate_against_schema

            if errors := validate_against_schema(json.loads(canonical_json(workload)), load_ir_schema("workload_ir")):
                raise ValueError(f"Lowered Workload IR failed schema validation ({errors[:3]})")
            artifacts["workload_ir.json"] = workload
            if args.predict:
                from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
                from perf_agent.engine.legality import auto_retile_mapping
                from perf_agent.ir.base import OptimalityLevel, RunMode, SolverMode
                from perf_agent.ir.mapping import MappingIR
                from perf_agent.orchestrator.runner import run_perf_analysis

                replay = ["perf-agent", "ingest-model", "--format", args.format, "--input", str(args.input.resolve()),
                          "--out-dir", "model-replay", "--expected-config-hash", inventory["config_hash"],
                          "--lower", "--predict"]
                if args.format == "hf":
                    replay.extend(["--tokens", str(args.tokens), "--expected-metadata-hash", inventory["metadata_hash"]])
                    if args.hf_mlp_prefix is not None:
                        replay.extend(["--hf-mlp-prefix", args.hf_mlp_prefix])
                    else:
                        replay.extend(["--weight", args.weight])
                if args.hf_inspect:
                    replay.extend(["--hf-inspect", str(args.hf_inspect.resolve())])
                for name, value in sorted((bindings if args.format == "onnx" else {}).items()):
                    replay.extend(["--dim", f"{name}={value}"])
                overrides = {}
                if args.vae_elem_per_cycle_per_slice is not None:
                    overrides["vae_elem_per_cycle_per_slice"] = args.vae_elem_per_cycle_per_slice
                    replay.extend(["--vae-elem-per-cycle-per-slice", str(args.vae_elem_per_cycle_per_slice)])
                hw = load_hardware_performance_ir()
                mapping = MappingIR(
                    mapping_id=f"ingest_{inventory['format']}", solver_mode=SolverMode.PHYSICS_STRICT,
                    optimality_level=OptimalityLevel.SINGLE_POLICY,
                    enable_auto_retile=True,
                )
                mapping, _ = auto_retile_mapping(workload, hw, mapping)
                prediction = run_perf_analysis(
                    workload=workload, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
                    assumption_overrides=overrides,
                    output_dir=args.out_dir / "prediction", replay_command=replay_command_override or shlex.join(replay),
                )
                verdict = prediction.result.result_verdict.value
                artifacts["prediction.json"] = prediction.result
                artifacts["prediction_summary.md"] = prediction.summary_md
                artifacts["prediction_analysis.html"] = prediction.analysis_html
        _write_bundle(args.out_dir, artifacts)
        print(canonical_json({"status": "INGESTED", "prediction_verdict": verdict, "format": inventory["format"],
                              "elements": inventory["elements"], "config_hash": inventory["config_hash"],
                              "workload_lowered": bool(args.lower)}), end="")
        return 0 if verdict in {None, "COMPLETE", "PARTIAL"} else 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        error = {"result_verdict": "INVALID", "diagnostic": str(exc)}
        _write_bundle(args.out_dir, {"input_diagnostic.json": error})
        print(canonical_json(error), end="")
        return 2
