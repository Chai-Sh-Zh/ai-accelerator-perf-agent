"""Import an assembler HSU stream as a partial, evidence-backed mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

from perf_agent.ir.base import canonical_json, sha256_bytes


def register_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("import-descriptors", help="Recover supported BF16 GEMM tiles or aggregate a graph manifest")
    parser.add_argument("--input", type=Path, help="Little-endian HSU stream including final Wait")
    parser.add_argument("--manifest", type=Path,
                        help="Graph manifest binding multiple operator streams and optional contexts")
    parser.add_argument("--workload", "--workload-ir", dest="workload", type=Path,
                        help="Optional explicit WorkloadIR JSON used to validate graph shapes/edges and emit MappingIR")
    parser.add_argument("--hw-cfg-dir", type=Path, required=True, help="Pinned hw_cfg Git checkout")
    parser.add_argument("--hw-cfg-commit", required=True, help="Full hardware revision declared for this input")
    parser.add_argument("--compiler-dir", type=Path, help="Optional ai_compiler source checkout to cross-check")
    parser.add_argument("--context", type=Path,
                        help="Optional JSON assertions bound to this command stream SHA-256")
    parser.add_argument("--out-dir", type=Path, required=True)


def run(args: argparse.Namespace) -> int:
    from perf_agent.adapters.compiler_descriptor import import_descriptors, import_graph_descriptors

    try:
        if bool(args.input) == bool(args.manifest):
            raise ValueError("Specify exactly one of --input or --manifest")
        if args.manifest:
            if args.context:
                raise ValueError("Use per-operator context_path entries inside --manifest")
            plan = import_graph_descriptors(args.manifest.read_bytes(), manifest_dir=args.manifest.parent,
                                            hw_cfg_dir=args.hw_cfg_dir, hw_cfg_commit=args.hw_cfg_commit,
                                            compiler_dir=args.compiler_dir,
                                            workload_json=args.workload.read_bytes() if args.workload else None)
            name = "compiler_graph_mapping_plan.json"
        else:
            if args.workload:
                raise ValueError("Use --workload with --manifest to bind graph operators")
            plan = import_descriptors(args.input.read_bytes(), hw_cfg_dir=args.hw_cfg_dir,
                                      hw_cfg_commit=args.hw_cfg_commit, compiler_dir=args.compiler_dir,
                                      context_json=args.context.read_bytes() if args.context else None)
            name = "compiler_mapping_plan.json"
        payload = plan
        status = {"result_verdict": plan["result_verdict"], "artifact": name}
        if "tile" in plan:
            status["tile"] = plan["tile"]
        if "graph" in plan:
            status["graph"] = plan["graph"]
        code = 0
    except (OSError, ValueError) as exc:
        name = "input_diagnostic.json"
        status = payload = {"result_verdict": "INVALID", "diagnostic": str(exc)}
        code = 2
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        data = canonical_json(payload).encode("utf-8")
        (args.out_dir / name).write_bytes(data)
        artifacts = {name: sha256_bytes(data)}
        if payload.get("mapping_ir") is not None:
            mapping_data = canonical_json(payload["mapping_ir"]).encode("utf-8")
            (args.out_dir / "mapping_ir.json").write_bytes(mapping_data)
            artifacts["mapping_ir.json"] = sha256_bytes(mapping_data)
            status["mapping_artifact"] = "mapping_ir.json"
        if payload.get("workload_ir") is not None:
            workload_data = canonical_json(payload["workload_ir"]).encode("utf-8")
            (args.out_dir / "workload_ir.json").write_bytes(workload_data)
            artifacts["workload_ir.json"] = sha256_bytes(workload_data)
            status["workload_artifact"] = "workload_ir.json"
        manifest = {"result_verdict": status["result_verdict"], "artifact_sha256": artifacts}
        (args.out_dir / "artifact_manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    except OSError as exc:
        print(canonical_json({"result_verdict": "FAILED", "diagnostic": str(exc)}), end="")
        return 2
    print(canonical_json(status), end="")
    return code
