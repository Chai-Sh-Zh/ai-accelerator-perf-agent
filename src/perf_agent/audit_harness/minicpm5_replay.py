"""Run or verify five-process replay audits of the fixed MiniCPM5 prediction inventory."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from perf_agent.ir.base import canonical_json, sha256_bytes, sha256_obj
from perf_agent.replay import (
    _audit_coverage,
    _parse_replay_command,
    _read_json,
    _verify_source_bundle,
    audit_replays,
)


def expected_slices() -> set[str]:
    """Check the frozen case matrix independently of the producer's enumeration."""
    names = {"prefill_fused", "prefill_unfused"}
    for suffix in ("", "fused_"):
        names.add(f"decode_{suffix}first")
        names.update(f"decode_{suffix}step_{step:03d}" for step in range(2, 129))
        names.update(f"batch16_{suffix}alpha_{alpha}" for alpha in ("1", "2", "3.5"))
    return names


def _slice_command(manifest_path: Path, manifest: dict) -> tuple[str, ...]:
    name = manifest_path.parent.name
    command = manifest.get("replay_command")
    kind, args = _parse_replay_command(command)
    if kind != "minicpm5" or args[args.index("--slice") + 1] != name:
        raise ValueError(f"{name} has the wrong replay command")
    pos = args.index("--slice")
    return tuple(args[:pos] + args[pos + 2:])


def _check_report(manifest_path: Path, report_path: Path, runs: int) -> dict:
    name = manifest_path.parent.name
    manifest = _read_json(manifest_path)
    _slice_command(manifest_path, manifest)
    hashes = _verify_source_bundle(manifest_path, manifest)
    coverage = _audit_coverage(manifest_path.parent, manifest)
    if manifest.get("result_verdict") != coverage["result_verdict"] or coverage["operator_count"] < 1:
        raise ValueError(f"{name} has inconsistent or empty prediction coverage")
    digest = sha256_bytes(manifest_path.read_bytes())
    report = _read_json(report_path)
    scope = report.get("scope")
    attempts = report.get("replays")
    if (report.get("status") != "passed" or report.get("failures") != []
            or report.get("input_run_manifest_sha256") != digest or report.get("source_artifact_sha256") != hashes
            or report.get("coverage_audit") != coverage or not isinstance(scope, dict)
            or scope.get("replay_command") != manifest["replay_command"] or scope.get("subcommand") != "minicpm5"
            or scope.get("independent_processes_requested") != runs
            or scope.get("python_hash_seed") != 0 or scope.get("thread_limit") != 1
            or not isinstance(attempts, list) or len(attempts) != runs):
        raise ValueError(f"{name} audit failed, incomplete or stale")
    for index, attempt in enumerate(attempts, 1):
        if (not isinstance(attempt, dict) or attempt.get("status") != "passed" or attempt.get("index") != index
                or attempt.get("run_manifest_sha256") != digest or attempt.get("artifact_sha256") != hashes
                or attempt.get("operator_count") != coverage["operator_count"]
                or attempt.get("coverage_tag_distribution") != coverage["coverage_tag_distribution"]):
            raise ValueError(f"{name} replay {index} does not match source evidence")
    return {"manifest_sha256": digest, "verdict": coverage["result_verdict"],
            "coverage": coverage["coverage_tag_distribution"]}


def audit_inventory(predictions: Path, reports: Path, *, runs: int = 5, jobs: int = 1,
                    timeout: int = 900, summarize_only: bool = False) -> dict:
    """Write per-slice audits into a new directory or validate existing audit reports."""
    if runs < 5 or jobs < 1 or timeout < 1:
        raise ValueError("At least five replays, one worker and a positive timeout are required")
    names = expected_slices()
    discovered = {p.parent.name for p in predictions.glob("*/run_manifest.json")}
    if discovered != names:
        raise ValueError(f"Unexpected inventory. Missing {sorted(names - discovered)}, extra {sorted(discovered - names)}")
    ordered = sorted(names)
    settings = set()
    for name in ordered:
        path = predictions / name / "run_manifest.json"
        manifest = _read_json(path)
        settings.add((_slice_command(path, manifest), manifest.get("hw_cfg_commit_sha"),
                      manifest.get("hw_profile_id"), manifest.get("run_mode"),
                      sha256_obj(manifest.get("assumption_overrides"))))
    if len(settings) != 1:
        raise ValueError("MiniCPM5 slices must use the same hardware, mode and scenario settings")
    if summarize_only:
        if {p.stem for p in reports.glob("*.json")} != names:
            raise ValueError("Report directory must contain exactly one JSON audit for each inventory slice")
    else:
        if reports.resolve().is_relative_to(predictions.resolve()):
            raise ValueError("Use a new report directory outside the prediction inventory")
        reports.mkdir(parents=True, exist_ok=False)

    def check(name: str) -> dict:
        manifest = predictions / name / "run_manifest.json"
        report = reports / f"{name}.json"
        if not summarize_only:
            audit_replays(manifest, report, runs=runs, timeout_seconds=timeout)
        return _check_report(manifest, report, runs)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = dict(zip(ordered, pool.map(check, ordered), strict=True))
    coverage = Counter()
    for row in rows.values():
        coverage.update(row["coverage"])
    return {"status": "passed", "slices": len(rows), "runs_per_slice": runs,
            "independent_processes": len(rows) * runs, "source_operators": sum(coverage.values()),
            "coverage_tag_distribution": dict(coverage), "source_verdicts": dict(Counter(
                row["verdict"] for row in rows.values())), "inventory_sha256": sha256_obj(rows),
            "hardware_measurement": False, "source_slices": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="MiniCPM5 predictions directory")
    parser.add_argument("--reports", type=Path, required=True, help="Directory for one JSON report per slice")
    parser.add_argument("--summarize-only", action="store_true", help="Recheck saved reports without launching workers")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent slices, each with sequential worker processes")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=900, help="Per-process timeout in seconds")
    args = parser.parse_args(argv)
    try:
        result = audit_inventory(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(canonical_json(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
