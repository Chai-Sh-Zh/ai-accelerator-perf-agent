"""Regression checks for frozen topology and theoretical Level 1 accounting."""
import math
import tempfile
import unittest
from pathlib import Path

from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.moe_attention import decode_sequence, decode_step, prefill_bound, routing_summary
from perf_agent.orchestrator.minicpm5 import deliver_minicpm5


class MiniCPM5Tests(unittest.TestCase):
    def test_parameter_and_weight_closure(self):
        topology = load_minicpm5_topology()
        self.assertEqual(sum(topology.parameter_groups().values()), 15002552320)
        self.assertEqual(sum(topology.parameter_groups(active=True).values()), 2504574976)
        self.assertEqual(topology.weight_bytes(), 7748997120)
        self.assertEqual(topology.weight_bytes(active=True), 1304727552)

    def test_coupon_collector_and_conservation(self):
        self.assertAlmostEqual(routing_summary(16)["full_library_hit_fraction"], 1 - 0.9 ** 16)
        for alpha in (1, 2, 3.5):
            route = routing_summary(4096, alpha)
            self.assertEqual(sum(route["representative_execution_histogram"]), 16 * 4096)
            self.assertGreaterEqual(route["hardware_padded_tokens"], 16 * 4096)

    def test_decode_traffic_and_steps(self):
        sequence = decode_sequence(output_tokens=3)
        steps = sequence["steps"]
        self.assertEqual([step["context"] for step in steps], [4097, 4098, 4099])
        self.assertEqual(sequence["total_physical_abs_lb_cycles"],
                         sum(step["physical_abs_lb_cycles"] for step in steps))
        for step in steps:
            self.assertEqual(sum(step["split_kv"]["sequence_partitions"]), step["context"])
            ledger = step["traffic_ledger"]
            self.assertAlmostEqual(sum(ledger["logical"].values()), ledger["physical_links"]["DDR"])
            self.assertEqual(sum(ledger["physical_memory"].values()), ledger["physical_links"]["DDR"])

    def test_validation(self):
        for tokens in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                routing_summary(tokens)
        for alpha in (True, False, 0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                routing_summary(1, alpha)
        with self.assertRaises(ValueError):
            decode_sequence(initial_context=524288)
        for context in (True, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                decode_sequence(initial_context=context)
        self.assertGreater(prefill_bound()["compute_lb_ms"], 1035)
        self.assertGreater(decode_step(16, 4097)["ddr_lb_cycles"] / 1e6, 64)
        with self.assertRaises(ValueError):
            routing_summary(16, 10.01)

    def test_delivery_determinism(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            delivery = deliver_minicpm5(Path(first))
            prediction = delivery["decode_prediction"]
            steps = prediction["steps"]
            self.assertEqual([step["context"] for step in steps], list(range(4097, 4225)))
            self.assertTrue(all(step["gates_passed"] for step in steps))
            self.assertEqual(math.fsum(step["cycles"] for step in steps), prediction["total_cycles"])
            deliver_minicpm5(Path(second))
            self.assertTrue((Path(first) / "inventory_manifest.json").exists())
            self.assertTrue((Path(first) / "workload_ir.json").is_file())
            for artifact in Path(first).iterdir():
                if artifact.is_file():
                    self.assertEqual(artifact.read_bytes(), (Path(second) / artifact.name).read_bytes())
            for artifact in (Path(first) / "predictions").rglob("*"):
                if artifact.is_file() and artifact.suffix in {".json", ".html", ".md"}:
                    self.assertEqual(artifact.read_bytes(),
                                     (Path(second) / artifact.relative_to(first)).read_bytes())

    def test_linear_subset_scope(self):
        from perf_agent.adapters.model_topology_adapter import build_linear_workload

        for fused in (False, True):
            workload = build_linear_workload(sequence=1, fusion=fused)
            self.assertEqual(workload.expected_total_params, workload.parsed_total_params())
            self.assertTrue(all(op.param_count == op.k_dim * op.n_dim for op in workload.operators))
            self.assertEqual(workload.edges, ())

    def test_reference_mismatch_blocks_execution(self):
        from subprocess import CompletedProcess
        from unittest.mock import patch

        from perf_agent.audit_harness.arch_model_diff_harness import verify_reference

        with tempfile.TemporaryDirectory() as directory, patch("perf_agent.audit_harness.arch_model_diff_harness.subprocess.run") as run:
            repository = Path(directory)
            (repository / "engine").mkdir()
            (repository / "engine/arch_engine.ts").touch()
            run.side_effect = [CompletedProcess([], 0, str(repository), ""),
                               CompletedProcess([], 0, "wrong-sha\n", ""),
                               CompletedProcess([], 0, "", "")]
            report = verify_reference(repository)
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["alignment_passed"])
            self.assertEqual(run.call_count, 3)

    def test_physical_accounting_regressions(self):
        step = decode_step(1, 4097)
        self.assertEqual(step["kv_read_bytes"], 28672 * 4096)
        self.assertEqual(step["split_kv"]["partial_output_lse_bytes"], 1863680)
        self.assertEqual(step["split_kv"]["reduction_l1_transfer_lb_cycles"], 3640)
        self.assertAlmostEqual(decode_sequence()["total_physical_abs_lb_ms"], 1424.279584)
        short = prefill_bound(sequence=1)
        self.assertGreater(short["ddr_lb_cycles"], short["compute_lb_cycles"])
        full = prefill_bound()
        chunked = prefill_bound(chunk_size=128)
        self.assertGreater(chunked["ddr_lb_cycles"], full["ddr_lb_cycles"])
        self.assertTrue(full["causal_diagonal_included"])
        for result in (short, full, chunked):
            self.assertEqual(result["physical_abs_lb_cycles"],
                             max(result["compute_lb_cycles"], result["mandatory_ddr_lb_cycles"]))
        self.assertEqual(full["physical_abs_lb_cycles"], chunked["physical_abs_lb_cycles"])
        self.assertGreater(chunked["chunk_policy_lb_cycles"], chunked["physical_abs_lb_cycles"])

    def test_hardware_scaling(self):
        from dataclasses import replace

        from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir

        hw = load_hardware_performance_ir()
        slower = replace(hw, theoretical_peak=replace(hw.theoretical_peak, clock_ghz=0.5,
                                                     ddr_bw_bytes_per_cycle=64))
        self.assertAlmostEqual(decode_step(1, 4097, hw=slower)["ddr_lb_cycles"],
                               2 * decode_step(1, 4097, hw=hw)["ddr_lb_cycles"])
        self.assertAlmostEqual(prefill_bound(hw=slower)["compute_lb_ms"],
                               2 * prefill_bound(hw=hw)["compute_lb_ms"])

    def test_inventory_forwards_loaded_hardware(self):
        from unittest.mock import patch

        from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir

        hw = load_hardware_performance_ir()
        with tempfile.TemporaryDirectory() as directory, patch(
            "perf_agent.orchestrator.minicpm5.load_hardware_performance_ir", return_value=hw
        ), patch("perf_agent.orchestrator.minicpm5.prefill_bound", return_value={}) as prefill, patch(
            "perf_agent.orchestrator.minicpm5.decode_sequence", return_value={}
        ) as decode, patch("perf_agent.orchestrator.minicpm5.decode_step", return_value={}) as step:
            deliver_minicpm5(Path(directory))
            prefill.assert_called_once_with(hw=hw, alpha=1.0, chunk_size=None)
            decode.assert_called_once_with(hw=hw, alpha=1.0)
            self.assertEqual(step.call_count, 3)
            self.assertTrue(all(call.kwargs["hw"] is hw for call in step.call_args_list))

    def test_hw_discovery_ignores_unrelated_checkouts(self):
        import runpy
        from unittest.mock import patch

        e2e_discover = runpy.run_path(str(Path(__file__).with_name('test_e2e_cli_and_reproducibility.py')))['_discover_live_hw_cfg']
        hw_discover = runpy.run_path(str(Path(__file__).with_name('test_hw_cfg_adapter.py')))['_discover_live_hw_cfg']

        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True):
            parent = Path(directory)
            old = parent / "hk353-hw-282d"
            (old / "tools").mkdir(parents=True)
            (old / ".git").mkdir()
            (old / "hardware_spec.h").touch()
            (old / "tools/check.sh").touch()
            self.assertIsNone(e2e_discover(parent))
            self.assertIsNone(hw_discover(parent))

    def test_cli_diagnostic_manifest_and_layout(self):
        import json

        from perf_agent.cli import main
        from perf_agent.ir.base import sha256_bytes
        from perf_agent.ir.schema_validator import SCHEMA_FILES, load_ir_schema, validate_against_schema

        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as replay:
            self.assertEqual(main(["minicpm5", "--out-dir", directory, "--linear-diagnostics"]), 0)
            self.assertEqual(main(["minicpm5", "--out-dir", replay, "--linear-diagnostics"]), 0)
            root = Path(directory)
            self.assertEqual((root / "inventory_manifest.json").read_bytes(),
                             (Path(replay) / "inventory_manifest.json").read_bytes())
            manifest = json.loads((root / "inventory_manifest.json").read_text())
            hashes = manifest["artifact_sha256"]
            files = {path.relative_to(root).as_posix() for path in root.rglob("*")
                     if path.is_file() and path.suffix in {".json", ".md", ".html"}
                     and path.name != "inventory_manifest.json"}
            self.assertEqual(set(hashes), files)
            for name, digest in hashes.items():
                self.assertEqual(sha256_bytes((root / name).read_bytes()), digest)
            for variant in ("qkv_fused", "qkv_unfused"):
                bundle = root / "linear_diagnostics" / variant
                for schema_name, schema_file in SCHEMA_FILES.items():
                    artifact = bundle / schema_file.replace(".schema", "")
                    self.assertEqual(validate_against_schema(json.loads(artifact.read_text()),
                                                           load_ir_schema(schema_name)), [])
        values = [decode_step(16, 4097, alpha)["ddr_lb_cycles"] for alpha in (1, 2, 3.5)]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])

    def test_alpha_rejects_boolean(self):
        with self.assertRaises(ValueError):
            routing_summary(1, True)

    def test_reference_missing_checkout_is_reported(self):
        from perf_agent.audit_harness.arch_model_diff_harness import verify_reference

        with tempfile.TemporaryDirectory() as directory:
            report = verify_reference(Path(directory) / "missing")
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["baseline_passed"])
