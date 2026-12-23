from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from perf_agent.audit_harness.minicpm5_replay import audit_inventory, expected_slices
from perf_agent.ir.base import mint_evidence_id, sha256_bytes
from perf_agent.replay import _audit_coverage, _parse_replay_command, _safe_report_path, audit_replays


class TestReplayAudit(unittest.TestCase):
    def _write_coverage_bundle(self, root: Path, result: dict | None = None) -> dict:
        payload = {"value": 123, "unit": "cycles", "type": "ANALYTICAL_DERIVATION",
                   "source": "analytical-test", "formula": "pipeline", "interval": None}
        evidence_id = mint_evidence_id("a", "total_cycles", payload)
        if result is None:
            result = {
                "result_verdict": "COMPLETE",
                "operator_results": [{"op_id": "a", "is_mac_op": True, "t_total": 123,
                                      "coverage_tag": "extrapolated",
                                      "evidence_ids": {"total_cycles": evidence_id}}],
                "evidence_records": [{"evidence_id": evidence_id, "metric_name": "total_cycles",
                                      "value": payload["value"], "unit": payload["unit"],
                                      "evidence_type": payload["type"], "source": payload["source"],
                                      "formula": payload["formula"], "interval": None,
                                      "coverage_tag": "extrapolated"}],
            }
        for name, value in (
            ("workload_ir.json", {"operators": [{"op_id": "a"}]}),
            ("hardware_performance_ir.json", {"measured_effective": {"calibration_version": None}}),
            ("mapping_ir.json", {"solver_mode": "physics-strict", "ideal_overhead_ref": False}),
            ("result_evidence_ir.json", result),
        ):
            (root / name).write_text(json.dumps(value), encoding="utf-8")
        return result

    def test_coverage_evidence_is_bound_to_operator_value_and_provenance(self) -> None:
        manifest = {"coverage_tag_distribution": {"extrapolated": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_coverage_bundle(root)
            self.assertEqual(_audit_coverage(root, manifest)["operator_count"], 1)
            for field, value, error in (
                ("value", 124, "does not match"),
                ("value", float("inf"), "invalid value or unit"),
                ("value", True, "invalid value or unit"),
                ("value", -1, "invalid value or unit"),
                ("unit", "ms", "invalid value or unit"),
                ("source", None, "missing provenance"),
                ("source", "other-source", "not bound to this operator"),
            ):
                with self.subTest(field=field, value=value):
                    result = self._write_coverage_bundle(root)
                    result["evidence_records"][0][field] = value
                    self._write_coverage_bundle(root, result)
                    with self.assertRaisesRegex(ValueError, error):
                        _audit_coverage(root, manifest)
            result = self._write_coverage_bundle(root)
            record = result["evidence_records"][0]
            record["evidence_id"] = mint_evidence_id("another-op", "total_cycles", {
                "value": record["value"], "unit": record["unit"], "type": record["evidence_type"],
                "source": record["source"], "formula": record["formula"], "interval": None,
            })
            result["operator_results"][0]["evidence_ids"]["total_cycles"] = record["evidence_id"]
            self._write_coverage_bundle(root, result)
            with self.assertRaisesRegex(ValueError, "not bound to this operator"):
                _audit_coverage(root, manifest)

    def test_report_rejects_aliases_of_source_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "run_manifest.json"
            manifest.write_text("{}")
            artifact = root / "summary.md"
            artifact.write_text("source report")
            (root / "linked-report.json").symlink_to(artifact)
            os.link(artifact, root / "hardlinked-report.json")
            for name in ("run_manifest.json", "summary.md", "linked-report.json", "hardlinked-report.json"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "input delivery artifact"):
                    _safe_report_path(root / name, manifest)
            self.assertEqual(_safe_report_path(root / "audit.json", manifest), root / "audit.json")
            self.assertEqual(artifact.read_text(), "source report")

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
        digest = "a" * 64
        route = ("perf-agent routing-stats --predict --input /manifest/path.json "
                 f"--expected-input-sha256 {digest} --sample-id s --split test --batch 1 --sequence 1 --past 0")
        command, args = _parse_replay_command(route)
        self.assertEqual(command, "routing-stats")
        self.assertIn("--input", args)
        model = ("perf-agent ingest-model --format hf --input /untrusted/snapshot --lower --predict "
                 f"--expected-config-hash {digest} --expected-metadata-hash {digest} --weight proj.weight --tokens 16")
        self.assertEqual(_parse_replay_command(model)[0], "ingest-model")
        for unsupported in (model + " --hf-inspect /manifest/script.py", model + " --lower",
                            model.replace("--expected-metadata-hash", "--unknown"),
                            model.replace("--predict", ""), model + " --dim seq=16",
                            model.replace(digest, "../" + digest)):
            with self.subTest(command=unsupported), self.assertRaises(ValueError):
                _parse_replay_command(unsupported)
        for unsafe in (route.replace("--predict", "--predict --predict"),
                       route.replace(digest, "../" + digest), route + " --hw-cfg-dir /tmp/live"):
            with self.subTest(command=unsafe), self.assertRaises(ValueError):
                _parse_replay_command(unsafe)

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

    def test_inventory_requires_all_frozen_cases_and_five_processes(self) -> None:
        names = expected_slices()
        self.assertEqual(len(names), 264)
        self.assertTrue({"decode_first", "decode_fused_step_128", "batch16_fused_alpha_3.5",
                         "decode_step_002", "prefill_fused", "prefill_unfused"}.issubset(names))
        with tempfile.TemporaryDirectory() as tmp:
            predictions = Path(tmp) / "predictions"
            reports = Path(tmp) / "reports"
            with self.assertRaisesRegex(ValueError, "Unexpected inventory"):
                audit_inventory(predictions, reports)
            with self.assertRaisesRegex(ValueError, "five replays"):
                audit_inventory(predictions, reports, runs=4)
            self.assertFalse(reports.exists())

    def test_inventory_rejects_mixed_scenario_settings_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            predictions = Path(tmp) / "predictions"
            reports = Path(tmp) / "reports"
            names = ["decode_first", "decode_step_002"]
            for i, name in enumerate(names, 1):
                case = predictions / name
                case.mkdir(parents=True)
                (case / "run_manifest.json").write_text(json.dumps({
                    "replay_command": f"perf-agent minicpm5 --slice {name} --alpha {i}"}))
            with patch("perf_agent.audit_harness.minicpm5_replay.expected_slices", return_value=set(names)), \
                    self.assertRaisesRegex(ValueError, "same hardware"):
                audit_inventory(predictions, reports)
            self.assertFalse(reports.exists())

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
            reports = root / "reports"
            predictions = root / "delivery"
            with patch("perf_agent.audit_harness.minicpm5_replay.expected_slices", return_value={"prefill_fused"}):
                with self.assertRaisesRegex(ValueError, "outside the prediction"):
                    audit_inventory(predictions, predictions / "reports")
                with self.assertRaisesRegex(ValueError, "one JSON audit"):
                    audit_inventory(predictions, reports, summarize_only=True)
                summary = audit_inventory(predictions, reports, runs=5, timeout=300)
                self.assertEqual(summary["independent_processes"], 5)
                self.assertEqual(summary["source_operators"], 834)
                self.assertEqual(summary["source_verdicts"], {"COMPLETE": 1})
                self.assertEqual(summary, audit_inventory(predictions, reports, summarize_only=True))
                with self.assertRaises(FileExistsError):
                    audit_inventory(predictions, reports)
                path = reports / "prefill_fused.json"
                audit = json.loads(path.read_bytes())
                self.assertEqual(audit["status"], "passed")
                self.assertEqual(len(audit["replays"]), 5)
                self.assertEqual(audit["coverage_audit"]["coverage_tag_check"], "passed")
                audit["replays"][2]["artifact_sha256"]["mapping_ir.json"] = "0" * 64
                path.write_text(json.dumps(audit))
                with self.assertRaisesRegex(ValueError, "replay 3"):
                    audit_inventory(predictions, reports, summarize_only=True)
                audit["input_run_manifest_sha256"] = "0" * 64
                path.write_text(json.dumps(audit))
                with self.assertRaisesRegex(ValueError, "stale"):
                    audit_inventory(predictions, reports, summarize_only=True)


if __name__ == "__main__":
    unittest.main()
