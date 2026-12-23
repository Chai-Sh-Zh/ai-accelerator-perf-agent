"""Import an assembler HSU stream as a partial, evidence-backed mapping."""

from __future__ import annotations

import argparse
from pathlib import Path

from perf_agent.ir.base import canonical_json, sha256_bytes


def register_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("import-descriptors", help="Recover the supported L1 BF16 GEMM tile from an HSU stream")
    parser.add_argument("--input", type=Path, required=True, help="Little-endian HSU stream including final Wait")
    parser.add_argument("--hw-cfg-dir", type=Path, required=True, help="Pinned hw_cfg Git checkout")
    parser.add_argument("--hw-cfg-commit", required=True, help="Full hardware revision declared for this input")
    parser.add_argument("--compiler-dir", type=Path, help="Optional ai_compiler source checkout to cross-check")
    parser.add_argument("--out-dir", type=Path, required=True)


def run(args: argparse.Namespace) -> int:
    from perf_agent.adapters.compiler_descriptor import import_descriptors

    try:
        plan = import_descriptors(args.input.read_bytes(), hw_cfg_dir=args.hw_cfg_dir,
                                  hw_cfg_commit=args.hw_cfg_commit, compiler_dir=args.compiler_dir)
        name = "compiler_mapping_plan.json"
        payload = plan
        status = {"result_verdict": plan["result_verdict"], "tile": plan["tile"], "artifact": name}
        code = 0
    except (OSError, ValueError) as exc:
        name = "input_diagnostic.json"
        status = payload = {"result_verdict": "INVALID", "diagnostic": str(exc)}
        code = 2
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        data = canonical_json(payload).encode("utf-8")
        (args.out_dir / name).write_bytes(data)
        manifest = {"result_verdict": status["result_verdict"], "artifact_sha256": {name: sha256_bytes(data)}}
        (args.out_dir / "artifact_manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    except OSError as exc:
        print(canonical_json({"result_verdict": "FAILED", "diagnostic": str(exc)}), end="")
        return 2
    print(canonical_json(status), end="")
    return code
