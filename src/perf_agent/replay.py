"""Independent-process bit-exact replay and coverage audit for delivery bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from perf_agent.ir.base import canonical_json, mint_evidence_id, sha256_obj

IR_FILES = (
    "workload_ir.json",
    "hardware_performance_ir.json",
    "mapping_ir.json",
    "result_evidence_ir.json",
)
ARTIFACT_FILES = (*IR_FILES, "evidence_manifest.json", "summary.md", "analysis.html")
ACCEPTED_VERDICTS = {"COMPLETE", "PARTIAL"}
VALUE_OPTIONS = {
    "--workload", "--profile", "--mode", "--solver", "--seq-len",
    "--k-dim", "--n-dim", "--quant", "--l1-tile", "--l0-tile",
    "--s-tile", "--override",
}
MINICPM_VALUE_OPTIONS = {"--mode", "--alpha", "--chunk-size", "--override", "--slice"}
ROUTING_VALUE_OPTIONS = {"--input", "--expected-input-sha256", "--sample-id", "--split", "--batch",
                         "--sequence", "--past"}
CALIBRATION_OPTIONS = {"--calibration-store", "--calibration-version", "--cache-state", "--sw-revision"}
INGEST_VALUE_OPTIONS = {"--format", "--input", "--expected-config-hash", "--expected-metadata-hash",
                        "--tokens", "--weight", "--hf-mlp-prefix", "--dim", "--vae-elem-per-cycle-per-slice"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _verify_source_bundle(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, str]:
    declared = manifest.get("artifact_sha256")
    if not isinstance(declared, dict):
        raise ValueError("RunManifest has no artifact_sha256 object")
    bundle_dir = manifest_path.parent
    required = set(ARTIFACT_FILES)
    missing_declarations = required - set(declared)
    if missing_declarations:
        raise ValueError(f"RunManifest is missing artifact hashes: {sorted(missing_declarations)}")
    if set(declared) != required:
        raise ValueError("RunManifest contains unexpected artifacts outside the audited bundle")
    hashes = {}
    for name in sorted(required):
        path = bundle_dir / name
        if not path.is_file():
            raise ValueError(f"Source bundle is missing {name}")
        actual = _sha256(path.read_bytes())
        if actual != declared[name]:
            raise ValueError(f"Source bundle hash mismatch for {name}")
        hashes[name] = actual
    return hashes


def _safe_report_path(report_path: Path, manifest_path: Path, *extra_inputs: Path) -> Path:
    resolved_report = report_path.resolve()
    protected_paths = (manifest_path, *(manifest_path.parent / name for name in ARTIFACT_FILES), *extra_inputs)
    for protected in protected_paths:
        resolved_protected = protected.resolve()
        if resolved_report == resolved_protected:
            raise ValueError("Audit report path would overwrite an input delivery artifact")
        if resolved_report.exists() and resolved_protected.exists() and os.path.samefile(
                resolved_report, resolved_protected):
            raise ValueError("Audit report path aliases an input delivery artifact")
    return resolved_report


def _parse_replay_command(command: str) -> tuple[str, list[str]]:
    if not isinstance(command, str) or not command.strip():
        raise ValueError("RunManifest replay_command must be a non-empty string")
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as exc:
        raise ValueError(f"Invalid replay_command quoting: {exc}") from exc
    if len(tokens) < 2 or tokens[0] != "perf-agent" or tokens[1] not in {"run", "minicpm5", "routing-stats", "ingest-model"}:
        raise ValueError("Only canonical perf-agent run, minicpm5, routing-stats and ingest-model replays are supported")
    subcommand = tokens[1]
    allowed_values = {"run": VALUE_OPTIONS, "minicpm5": MINICPM_VALUE_OPTIONS,
                      "routing-stats": ROUTING_VALUE_OPTIONS, "ingest-model": INGEST_VALUE_OPTIONS}[subcommand]
    if subcommand in {"run", "routing-stats"}:
        allowed_values = allowed_values | CALIBRATION_OPTIONS
    allowed_flags = {"--auto-retile", "--ideal-overhead-ref"} if subcommand == "run" else (
        {"--predict"} if subcommand == "routing-stats" else (
            {"--lower", "--predict"} if subcommand == "ingest-model" else set()))
    clean: list[str] = []
    i = 2
    while i < len(tokens):
        token = tokens[i]
        if token in {"--out-dir", "--store-root"}:
            if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                raise ValueError(f"{token} has no value")
            i += 2
            continue
        if token.startswith(("--out-dir=", "--store-root=")):
            i += 1
            continue
        if token in allowed_flags:
            clean.append(token)
            i += 1
            continue
        option, separator, value = token.partition("=")
        if separator and option in allowed_values and value and not value.startswith("--"):
            clean.extend((option, value))
            i += 1
            continue
        if token in allowed_values:
            if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                raise ValueError(f"{token} requires one value")
            clean.extend((token, tokens[i + 1]))
            i += 2
            continue
        raise ValueError(f"Unsupported token in replay_command: {token!r}")
    names = [token for token in clean if token.startswith("--")]
    if CALIBRATION_OPTIONS.intersection(names):
        if any(names.count(option) != 1 for option in CALIBRATION_OPTIONS):
            raise ValueError("Replay requires exactly one complete set of Tier 1 calibration options")
        version = clean[clean.index("--calibration-version") + 1]
        if len(version) != 64 or any(char not in "0123456789abcdef" for char in version):
            raise ValueError("Expected a full calibration SHA-256 version")
    if subcommand == "minicpm5":
        slice_positions = [i for i, token in enumerate(clean) if token == "--slice"]
        if len(slice_positions) != 1:
            raise ValueError("MiniCPM5 replay must name exactly one --slice for bounded independent replay")
        slice_value = clean[slice_positions[0] + 1]
        if not slice_value or slice_value in {".", ".."} or Path(slice_value).name != slice_value:
            raise ValueError("MiniCPM5 --slice must be a single case name")
    elif subcommand == "routing-stats":
        if set(names) - CALIBRATION_OPTIONS != ROUTING_VALUE_OPTIONS | {"--predict"} or len(names) != len(set(names)):
            raise ValueError("Routing replay requires --predict, one input, its SHA-256, sample, split and shape")
        digest = clean[clean.index("--expected-input-sha256") + 1]
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("Routing replay expected input digest must be a lowercase SHA-256")
    elif subcommand == "ingest-model":
        required = {"--format", "--input", "--expected-config-hash", "--lower", "--predict"}
        if not required.issubset(names) or any(names.count(name) != 1 for name in set(names) - {"--dim"}):
            raise ValueError("Model replay requires one format, input, config hash, --lower and --predict")
        fmt = clean[clean.index("--format") + 1]
        if fmt not in {"hf", "onnx"}:
            raise ValueError("Model replay format must be hf or onnx")
        if fmt == "hf" and (not {"--tokens", "--expected-metadata-hash"}.issubset(names) or "--dim" in names
                            or sum(name in names for name in ("--weight", "--hf-mlp-prefix")) != 1):
            raise ValueError("HF replay requires metadata hash, tokens and one lowering selection")
        if fmt == "onnx" and set(names).intersection({"--tokens", "--expected-metadata-hash", "--weight", "--hf-mlp-prefix"}):
            raise ValueError("ONNX replay contains HF-specific arguments")
        for name in ("--expected-config-hash", "--expected-metadata-hash"):
            if name in names:
                digest = clean[clean.index(name) + 1]
                if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                    raise ValueError("Model replay requires full lowercase SHA-256 input digests")
    return subcommand, clean


def _audit_coverage(bundle_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    workload = _read_json(bundle_dir / "workload_ir.json")
    hardware = _read_json(bundle_dir / "hardware_performance_ir.json")
    mapping = _read_json(bundle_dir / "mapping_ir.json")
    result = _read_json(bundle_dir / "result_evidence_ir.json")
    if result.get("result_verdict") not in ACCEPTED_VERDICTS:
        raise ValueError(f"Prediction verdict is not auditable: {result.get('result_verdict')!r}")
    operators = workload.get("operators")
    results = result.get("operator_results")
    evidence = result.get("evidence_records")
    if not isinstance(operators, list) or not isinstance(results, list) or not isinstance(evidence, list):
        raise ValueError("Workload, operator results, or evidence records are malformed")
    op_ids = [op.get("op_id") for op in operators if isinstance(op, dict)]
    result_by_id = {op.get("op_id"): op for op in results if isinstance(op, dict)}
    if (len(op_ids) != len(operators) or any(not isinstance(op_id, str) or not op_id for op_id in op_ids)
            or len(set(op_ids)) != len(op_ids)):
        raise ValueError("Workload operators have missing or duplicate op_id values")
    if len(result_by_id) != len(results) or set(op_ids) != set(result_by_id):
        raise ValueError("Predicted operators do not correspond one-to-one with the workload graph")
    evidence_by_id = {item.get("evidence_id"): item for item in evidence if isinstance(item, dict)}
    evidence_ids = [item.get("evidence_id") for item in evidence if isinstance(item, dict)]
    if (len(evidence_by_id) != len(evidence)
            or any(not isinstance(evidence_id, str) or not evidence_id for evidence_id in evidence_ids)):
        raise ValueError("Evidence records have missing or duplicate evidence_id values")
    distribution: dict[str, int] = {}
    measured_effective = hardware.get("measured_effective", {})
    if not isinstance(measured_effective, dict):
        raise ValueError("Hardware IR measured_effective must be an object")
    hardware_coverage = measured_effective.get("coverage_tag")
    calibration_version = measured_effective.get("calibration_version")
    if calibration_version != manifest.get("calibration_version"):
        raise ValueError("RunManifest calibration version differs from the Hardware IR")
    mapping_mode = mapping.get("solver_mode")
    ideal_overhead_ref = bool(mapping.get("ideal_overhead_ref", False))
    for op_id in op_ids:
        op_result = result_by_id[op_id]
        tag = op_result.get("coverage_tag")
        if tag not in {"anchored", "interpolated", "ref_aligned_only", "extrapolated"}:
            raise ValueError(f"Invalid coverage_tag for {op_id}: {tag!r}")
        op_solver_mode = op_result.get("solver_mode", mapping_mode)
        if op_solver_mode == "v6-compat" or ideal_overhead_ref:
            expected_tag = "ref_aligned_only"
        elif not bool(op_result.get("is_mac_op", False)) or calibration_version is None:
            expected_tag = "extrapolated"
        elif hardware_coverage in {"anchored", "interpolated", "ref_aligned_only", "extrapolated"}:
            expected_tag = hardware_coverage
        else:
            raise ValueError("Hardware IR has no valid calibrated coverage tag")
        if tag != expected_tag:
            raise ValueError(f"Coverage policy mismatch for {op_id}: expected={expected_tag}, actual={tag}")
        evidence_ids = op_result.get("evidence_ids", {})
        if not isinstance(evidence_ids, dict):
            raise ValueError(f"{op_id} evidence_ids must be an object")
        evidence_id = evidence_ids.get("total_cycles")
        record = evidence_by_id.get(evidence_id)
        if record is None:
            raise ValueError(f"{op_id} has no total_cycles evidence record")
        if record.get("metric_name") != "total_cycles":
            raise ValueError(f"{op_id} total_cycles evidence points to a different metric")
        record_value = record.get("value")
        if record.get("unit") != "cycles" or isinstance(record_value, bool) or not isinstance(
                record_value, (int, float)) or not math.isfinite(record_value) or record_value < 0:
            raise ValueError(f"{op_id} total_cycles evidence has an invalid value or unit")
        total = op_result.get("t_total")
        if isinstance(total, bool) or not isinstance(total, (int, float)) or record_value != total:
            raise ValueError(f"{op_id} total_cycles evidence value does not match its operator result")
        if any(not isinstance(record.get(key), str) for key in ("evidence_type", "source", "formula")):
            raise ValueError(f"{op_id} total_cycles evidence is missing provenance fields")
        expected_evidence_id = mint_evidence_id(op_id, "total_cycles", {
            "value": record_value,
            "unit": record["unit"],
            "type": record["evidence_type"],
            "source": record["source"],
            "formula": record["formula"],
            "interval": record.get("interval"),
        })
        if evidence_id != expected_evidence_id:
            raise ValueError(f"{op_id} total_cycles evidence ID is not bound to this operator")
        if record.get("coverage_tag") != tag:
            raise ValueError(f"Coverage mismatch for {op_id}: result={tag}, evidence={record.get('coverage_tag')}")
        distribution[tag] = distribution.get(tag, 0) + 1
    declared_distribution = manifest.get("coverage_tag_distribution")
    if declared_distribution != distribution:
        raise ValueError(
            f"RunManifest coverage distribution mismatch: declared={declared_distribution}, actual={distribution}"
        )
    return {"operator_count": len(op_ids), "coverage_tag_distribution": distribution,
            "coverage_tag_check": "passed", "coverage_policy": "passed",
            "result_verdict": result["result_verdict"]}


def _calibration_snapshot(record_path: Path | None, version: str | None, args: list[str]) -> bytes | None:
    if "--calibration-version" not in args:
        if version is not None or record_path is not None:
            raise ValueError("Missing Tier 1 calibration options in replay command")
        return None
    if version != args[args.index("--calibration-version") + 1]:
        raise ValueError("Replay calibration version differs from the RunManifest")
    if record_path is None:
        raise ValueError("Specify --calibration-record explicitly for a calibrated replay")
    snapshot = record_path.read_bytes()
    payload = json.loads(snapshot)
    if (not isinstance(payload, dict) or set(payload) != {"version", "record"}
            or payload["version"] != version or not isinstance(payload["record"], dict)
            or sha256_obj(payload["record"]) != version):
        raise ValueError("Calibration record hash mismatch")
    return snapshot


def audit_replays(manifest_path: Path, report_path: Path, *, runs: int = 5, timeout_seconds: int = 900,
                  routing_input: Path | None = None, calibration_record: Path | None = None,
                  model_input: Path | None = None) -> dict[str, Any]:
    if runs < 5:
        raise ValueError("The replay audit requires at least five independent processes")
    manifest_path = manifest_path.resolve(strict=True)
    inputs = [path for path in (routing_input, calibration_record, model_input) if path is not None]
    report_path = _safe_report_path(report_path, manifest_path, *inputs)
    manifest = _read_json(manifest_path)
    source_hashes = _verify_source_bundle(manifest_path, manifest)
    coverage = _audit_coverage(manifest_path.parent, manifest)
    subcommand, replay_args = _parse_replay_command(manifest.get("replay_command", ""))
    version = manifest.get("calibration_version")
    snapshot = _calibration_snapshot(calibration_record, version, replay_args)
    bundle_subdir = ""
    if subcommand == "routing-stats":
        if routing_input is None:
            raise ValueError("Specify --routing-input explicitly for a routing prediction replay")
        # Never open a path named by the recorded command. Each worker also
        # checks its own snapshot before parsing it, even after this preflight.
        routing_input = routing_input.resolve(strict=True)
        if not routing_input.is_file() or _sha256(routing_input.read_bytes()) != replay_args[
                replay_args.index("--expected-input-sha256") + 1]:
            raise ValueError("Routing input SHA-256 differs from the recorded digest")
        replay_args[replay_args.index("--input") + 1] = str(routing_input)
        mapping_id = _read_json(manifest_path.parent / "mapping_ir.json").get("mapping_id")
        subdirs = {"routing_capture": "prediction", "routing_theoretical": "theoretical_prediction"}
        if mapping_id not in subdirs:
            raise ValueError("Unknown routing prediction MappingIR")
        bundle_subdir = subdirs[mapping_id]
    elif routing_input is not None:
        raise ValueError("--routing-input only applies to routing-stats")
    if subcommand == "ingest-model":
        if model_input is None:
            raise ValueError("Specify --model-input explicitly for an ingested-model prediction replay")
        from perf_agent.adapters.model_ingest import inspect_hf_snapshot, inspect_onnx

        model_input = model_input.resolve(strict=True)
        fmt = replay_args[replay_args.index("--format") + 1]
        expected_hash = replay_args[replay_args.index("--expected-config-hash") + 1]
        if fmt == "hf":
            if not model_input.is_dir():
                raise ValueError("HF --model-input must be a local snapshot directory")
            inventory = inspect_hf_snapshot(
                model_input, expected_config_hash=expected_hash,
                expected_metadata_hash=replay_args[replay_args.index("--expected-metadata-hash") + 1],
            )
            # Include the optional index even if absent. Creating it changes HF discovery.
            _safe_report_path(report_path, manifest_path, model_input / "config.json",
                              model_input / "model.safetensors.index.json",
                              *(model_input / name for name in inventory["header_sha256"]))
        else:
            if not model_input.is_file():
                raise ValueError("ONNX --model-input must be a local model file")
            inspect_onnx(model_input, expected_config_hash=expected_hash)
        replay_args[replay_args.index("--input") + 1] = str(model_input)
        mapping_id = _read_json(manifest_path.parent / "mapping_ir.json").get("mapping_id")
        if mapping_id != f"ingest_{fmt}":
            raise ValueError("Model format does not match the source MappingIR")
        bundle_subdir = "prediction"
    elif model_input is not None:
        raise ValueError("--model-input only applies to ingest-model")
    if subcommand == "minicpm5":
        bundle_subdir = replay_args[replay_args.index("--slice") + 1]
        mapping = _read_json(manifest_path.parent / "mapping_ir.json")
        if mapping.get("mapping_id") != f"minicpm5_{bundle_subdir}":
            raise ValueError("MiniCPM5 replay slice does not match the source MappingIR")
    env = os.environ.copy()
    repository_root = Path(__file__).resolve().parents[2]
    source_root = repository_root / "src"
    old_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(source_root) + (os.pathsep + old_pythonpath if old_pythonpath else "")
    env["PYTHONHASHSEED"] = "0"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    attempts: list[dict[str, Any]] = []
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="perf-agent-replay-") as tmp_name:
        root = Path(tmp_name)
        for index in range(runs):
            run_root = root / f"run-{index + 1:02d}"
            out_dir = run_root / "delivery"
            store_root = run_root / "store"
            worker_args = replay_args.copy()
            if snapshot is not None:
                # The loader initializes a SQLite index. Keep that write in the worker's own store.
                local_store = run_root / "tier1"
                local_store.mkdir(parents=True)
                (local_store / f"{version}.json").write_bytes(snapshot)
                worker_args[worker_args.index("--calibration-store") + 1] = str(local_store)
            argv = [sys.executable, "-m", "perf_agent.replay_worker", subcommand, *worker_args,
                    "--out-dir", str(out_dir), "--recorded-replay-command", manifest["replay_command"]]
            if subcommand == "run":
                argv.extend(("--store-root", str(store_root)))
            started = time.monotonic()
            try:
                completed = subprocess.run(argv, cwd=repository_root, env=env,
                                           capture_output=True, text=True, timeout=timeout_seconds, check=False)
                elapsed = round(time.monotonic() - started, 3)
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"process exited {completed.returncode}: {completed.stderr[-3000:]} {completed.stdout[-1000:]}"
                    )
                generated_bundle_dir = out_dir / bundle_subdir
                generated_manifest_path = generated_bundle_dir / "run_manifest.json"
                if not generated_manifest_path.is_file():
                    raise RuntimeError("replay produced no run_manifest.json")
                generated_manifest = _read_json(generated_manifest_path)
                generated_hashes = _verify_source_bundle(generated_manifest_path, generated_manifest)
                generated_manifest_sha = _sha256(generated_manifest_path.read_bytes())
                input_manifest_sha = _sha256(manifest_path.read_bytes())
                if generated_manifest_sha != input_manifest_sha:
                    raise RuntimeError("generated RunManifest SHA-256 differs from the input manifest")
                if generated_hashes != source_hashes:
                    changed = [name for name in source_hashes if generated_hashes.get(name) != source_hashes[name]]
                    raise RuntimeError(f"artifact SHA-256 mismatch for {changed}")
                generated_coverage = _audit_coverage(generated_bundle_dir, generated_manifest)
                attempts.append({
                    "index": index + 1, "status": "passed", "elapsed_seconds": elapsed,
                    "run_manifest_sha256": generated_manifest_sha,
                    "artifact_sha256": generated_hashes, "operator_count": generated_coverage["operator_count"],
                    "coverage_tag_distribution": generated_coverage["coverage_tag_distribution"],
                })
            except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
                detail = f"run {index + 1}: {exc}"
                failures.append(detail)
                attempts.append({"index": index + 1, "status": "failed",
                                 "elapsed_seconds": round(time.monotonic() - started, 3),
                                 "diagnostic": detail})
                break
    passed = not failures and len(attempts) == runs
    report: dict[str, Any] = {
        "audit_version": "1.0", "status": "passed" if passed else "failed",
        "scope": {"source_manifest": str(manifest_path), "replay_command": manifest.get("replay_command"),
                   "subcommand": subcommand, "independent_processes_requested": runs,
                   "calibration_version": version,
                   "minimum_required": 5, "thread_limit": 1, "python_hash_seed": 0},
        "input_run_manifest_sha256": _sha256(manifest_path.read_bytes()),
        "source_artifact_sha256": source_hashes, "coverage_audit": coverage,
        "replays": attempts, "failures": failures,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(canonical_json(report) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Path to a delivery run_manifest.json")
    parser.add_argument("--report", type=Path, required=True, help="Path for the JSON replay audit report")
    parser.add_argument("--routing-input", type=Path, help="Local capture matching the recorded routing SHA-256")
    parser.add_argument("--calibration-record", type=Path, help="Local approved Tier 1 record matching the manifest")
    parser.add_argument("--model-input", type=Path, help="Local HF snapshot or ONNX file matching recorded input hashes")
    parser.add_argument("--runs", type=int, default=5, help="Independent replay process count, minimum 5")
    parser.add_argument("--timeout", type=int, default=900, help="Timeout per independent replay in seconds")
    args = parser.parse_args(argv)
    try:
        report = audit_replays(args.manifest, args.report, runs=args.runs, timeout_seconds=args.timeout,
                               routing_input=args.routing_input, calibration_record=args.calibration_record,
                               model_input=args.model_input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": report["status"], "report": str(args.report),
                      "replays": len(report["replays"])}, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
