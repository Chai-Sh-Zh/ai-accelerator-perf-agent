from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from perf_agent.ir.base import sha256_bytes
from perf_agent.replay import _audit_coverage, _parse_replay_command, audit_replays


class TestReplayAudit(unittest.TestCase):
    def test_replay_command_is_restricted_and_requires_minicpm_slice(self) -> None:
        command, tokens = _parse_replay_command(
            "perf-agent minicpm5 --out-dir old --mode scenario --alpha 1.0 --slice prefill_fused"
        )
        self.assertEqual(command, "minicpm5")
        self.assertEqual(tokens[-2:], ["--slice", "prefill_fused"])
        with self.assertRaises(ValueError):
            _parse_replay_command("perf-agent minicpm5 --mode scenario")
        with self.assertRaises(ValueError):
            _parse_replay_command("perf-agent minicpm5 --mode scenario --slice one --slice two")
        with self.assertRaises(ValueError):
            _parse_replay_command("perf-agent minicpm5 --out-dir --mode scenario --slice one")
        with self.assertRaises(ValueError):
            _parse_replay_command("perf-agent minicpm5 --mode scenario --slice ''")
        with self.assertRaises(ValueError):
            _parse_replay_command("perf-agent run --hw-cfg-dir /tmp/host-path")
        with self.assertRaises(ValueError):
            _parse_replay_command("")

    def test_coverage_audit_rejects_wrong_operator_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workload = {"operators": [{"op_id": "a"}]}
            hardware = {"measured_effective": {"coverage_tag": "ref_aligned_only",
                                                  "calibration_version": None}}
            mapping = {"solver_mode": "physics-strict", "ideal_overhead_ref": False}
            result = {
                "result_verdict": "COMPLETE",
                "operator_results": [{"op_id": "a", "coverage_tag": "ref_aligned_only",
                                      "solver_mode": "physics-strict",
                                      "evidence_ids": {"total_cycles": "e1"}}],
                "evidence_records": [{"evidence_id": "e1", "metric_name": "total_cycles",
                                         "coverage_tag": "ref_aligned_only"}],
            }
            for name, value in (("workload_ir.json", workload),
                                ("hardware_performance_ir.json", hardware),
                                ("mapping_ir.json", mapping),
                                ("result_evidence_ir.json", result)):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Coverage policy mismatch"):
                _audit_coverage(root, {"coverage_tag_distribution": {"ref_aligned_only": 1}})

    def test_coverage_audit_rejects_missing_ids_and_malformed_hardware(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in (("workload_ir.json", {"operators": [{"op_id": None}]}),
                                ("hardware_performance_ir.json", {"measured_effective": []}),
                                ("mapping_ir.json", {}),
                                ("result_evidence_ir.json", {"result_verdict": "COMPLETE",
                                                                  "operator_results": [],
                                                                  "evidence_records": []})):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "op_id"):
                _audit_coverage(root, {"coverage_tag_distribution": {}})

    def test_audit_rejects_tampered_source_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ("workload_ir.json", "hardware_performance_ir.json", "mapping_ir.json",
                     "result_evidence_ir.json", "evidence_manifest.json", "summary.md", "analysis.html")
            hashes = {}
            for name in names:
                data = b"{}"
                (root / name).write_bytes(data)
                hashes[name] = sha256_bytes(data)
            (root / "summary.md").write_bytes(b"tampered")
            manifest_path = root / "run_manifest.json"
            manifest_path.write_text(json.dumps({"artifact_sha256": hashes}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                audit_replays(manifest_path, root / "audit.json")

    def test_minicpm_slice_cli_writes_one_replayable_package(self) -> None:
        from perf_agent.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rc = main(["minicpm5", "--out-dir", str(root / "delivery"),
                       "--slice", "prefill_fused", "--mode", "scenario"])
            self.assertEqual(rc, 0)
            manifest_path = root / "delivery" / "prefill_fused" / "run_manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertIn("--slice prefill_fused", manifest["replay_command"])
            audit = audit_replays(manifest_path, root / "replay-audit.json", runs=5, timeout_seconds=300)
            self.assertEqual(audit["status"], "passed")
            self.assertEqual(len(audit["replays"]), 5)
            self.assertEqual(audit["coverage_audit"]["coverage_tag_check"], "passed")


if __name__ == "__main__":
    unittest.main()
