"""Verify the pinned reference checkout before optional Tier 0 execution."""
from __future__ import annotations

import subprocess
from pathlib import Path

PINNED_COMMIT = "ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b"


def verify_reference(repository: Path) -> dict[str, object]:
    try:
        return _verify_reference(repository)
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "baseline_passed": False, "alignment_passed": False,
                "error": type(error).__name__}


def _verify_reference(repository: Path) -> dict[str, object]:
    """Fail explicitly on provenance mismatch before executing reference code."""
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=repository,
                          capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    if Path(root).resolve() != repository.resolve() or not (repository / "engine/arch_engine.ts").is_file():
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "baseline_passed": False, "alignment_passed": False,
                "error": "Reference root or engine missing"}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                            capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=repository, capture_output=True, text=True, check=True, timeout=15).stdout
    if commit != PINNED_COMMIT or dirty:
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "actual_commit": commit, "tracked_changes": bool(dirty),
                "baseline_passed": False, "alignment_passed": False}
    baseline = subprocess.run(["bash", "audit/run_checks.sh"], cwd=repository,
                              capture_output=True, text=True, timeout=180)
    passed = baseline.returncode == 0 and "ALL PASS (257/257 checks)" in baseline.stdout
    return {"status": "BASELINE_PASSED" if passed else "BASELINE_FAILED",
            "expected_commit": PINNED_COMMIT, "actual_commit": commit,
            "baseline_passed": passed, "alignment_passed": False,
            "checks_passed": 257 if passed else None, "returncode": baseline.returncode}
