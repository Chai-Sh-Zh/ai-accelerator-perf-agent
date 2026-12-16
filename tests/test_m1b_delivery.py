"""Exercise package contracts cheaply with a real one-node pipeline per step."""
import json
import shlex
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from perf_agent.audit_harness.arch_model_diff_harness import PINNED_COMMIT
from perf_agent.cli import build_parser, main
from perf_agent.ir.base import ResultVerdict
from perf_agent.ir.workload import make_q_gate_proj_workload
from perf_agent.orchestrator import minicpm5 as package


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        one = make_q_gate_proj_workload(seq_len=1, n_dim=256)

        def graph(hw, **kwargs):
            return replace(one, kv_len=kwargs["past"])

        fixture = patch.object(package, "build_minicpm5_graph", graph)
        fixture.start()
        self.addCleanup(fixture.stop)

    def test_both_masks_steps_index_and_audited_identity(self):
        with patch("perf_agent.audit_harness.arch_model_diff_harness.verify_reference",
                   return_value={"expected_commit": PINNED_COMMIT, "alignment_passed": True,
                                 "status": "ALIGNED"}):
            package.deliver_minicpm5(self.root, reference_dir=self.root / "local-pin")
        delivery = json.loads((self.root / "delivery.json").read_text())
        manifest = json.loads((self.root / "inventory_manifest.json").read_text())
        child = json.loads((self.root / "predictions/decode_first/run_manifest.json").read_text())
        with self.subTest("replay"):
            self.assertNotIn(str(self.root), str(manifest))
            self.assertNotIn("--reference-dir", child["replay_command"])
            self.assertIn("M1B_REFERENCE_DIR", manifest["replay_command"])
            self.assertIn(PINNED_COMMIT, str(manifest))
            for record in (manifest, child):
                self.assertIn("parametric_excluded", str(record))
        with self.subTest("package IR"):
            self.assertNotEqual(manifest["run_id"], child["run_id"])
            self.assertEqual(sum(manifest["coverage_tag_distribution"].values()), 264)
            for filename in ("workload_ir.json", "mapping_inventory.json", "analytical_inventory.json"):
                obj = json.loads((self.root / filename).read_text())
                self.assertEqual(len(obj["slices"]), 264)
        with self.subTest("interactive"):
            html = (self.root / "analysis.html").read_text()
            for text in ("<script", "predictions/decode_first/analysis.html", "Tier 0", "coverage"):
                self.assertIn(text, html[:100000])
        with self.subTest("steps"):
            self.assertEqual(len(delivery["prediction_runs"]), 264)
            for key in ("decode_prediction", "decode_prediction_fused"):
                summary = delivery[key]
                self.assertEqual(summary["successful_steps"], 128)
                self.assertEqual(len({r["run_id"] for r in summary["steps"]}), 128)
                for step in summary["steps"]:
                    self.assertEqual(len(step["gate_results"]), 4)
                    self.assertTrue((self.root / step["evidence_path"]).is_file())
            with sqlite3.connect(self.root / "predictions/perf_agent_index.sqlite3") as db:
                self.assertEqual(db.execute("select count(distinct run_id) from runs").fetchone()[0], 264)

    def test_failed_empty_duplicate_or_unknown_gate_fails_closed(self):
        run = package.run_perf_analysis

        def corrupt(**kwargs):
            out = run(**kwargs)
            r = out.result
            gates = r.gate_results
            step = kwargs["workload"].kv_len - 4095
            if step == 2:
                r = replace(r, result_verdict=ResultVerdict.FAILED, gate_results=(),
                            missing_inputs_checklist=("injected failure",))
            elif step == 3:
                r = replace(r, gate_results=())
            elif step == 4:
                r = replace(r, gate_results=gates[:3] + gates[:1])
            elif step == 5:
                r = replace(r, gate_results=gates[:3] + (replace(gates[3], gate_id="unknown"),))
            return replace(out, result=r)

        with patch.object(package, "run_perf_analysis", corrupt):
            rc = main(["minicpm5", "--out-dir", str(self.root)])
        delivery = json.loads((self.root / "delivery.json").read_text())
        self.assertNotEqual(rc, 0)
        for name in ("delivery.json", "inventory_manifest.json", "analytical_inventory.json"):
            self.assertEqual(json.loads((self.root / name).read_text())["result_verdict"], "FAILED")
        seq = delivery["decode_prediction"]
        self.assertIsNone(seq["total_cycles"])
        self.assertIsNone(seq["total_cycles_interval"])
        self.assertEqual(seq["successful_steps"], 124)
        self.assertEqual(seq["successful_prefix_cycles"], seq["steps"][0]["cycles"])
        self.assertIn("injected failure", str(seq["failed_steps"]))
        for step in seq["steps"][1:5]:
            self.assertFalse(step["gates_passed"])
            self.assertIsNone(step["cycles"])

    def test_diagnostics_replay_includes_destination(self):
        with patch.object(package, "build_linear_workload", return_value=make_q_gate_proj_workload()):
            package.deliver_linear_diagnostics(self.root)
        for case in ("qkv_fused", "qkv_unfused"):
            manifest = json.loads((self.root / case / "run_manifest.json").read_text())
            args = shlex.split(manifest["replay_command"])[1:]
            self.assertIn("--out-dir", args)
            self.assertTrue(build_parser().parse_args(args).linear_diagnostics)
