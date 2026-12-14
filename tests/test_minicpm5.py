"""Regression checks for frozen topology and theoretical Level 1 accounting."""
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
        for alpha in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                routing_summary(1, alpha)
        with self.assertRaises(ValueError):
            decode_sequence(initial_context=524288)
        for context in (True, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                decode_sequence(initial_context=context)
        self.assertGreater(prefill_bound()["compute_lb_ms"], 1035)
        self.assertGreater(decode_step(16, 4097)["ddr_lb_cycles"] / 1e6, 64)

    def test_delivery_determinism(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            deliver_minicpm5(Path(first))
            deliver_minicpm5(Path(second))
            self.assertTrue((Path(first) / "inventory_manifest.json").exists())
            self.assertFalse((Path(first) / "workload_ir.json").exists())
            for artifact in Path(first).iterdir():
                self.assertEqual(artifact.read_bytes(), (Path(second) / artifact.name).read_bytes())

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

        with patch("perf_agent.audit_harness.arch_model_diff_harness.subprocess.run") as run:
            run.side_effect = [CompletedProcess([], 0, "wrong-sha\n", ""),
                               CompletedProcess([], 0, "", "")]
            report = verify_reference(Path("."))
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["alignment_passed"])
            self.assertEqual(run.call_count, 2)

    def test_reference_missing_checkout_is_reported(self):
        from perf_agent.audit_harness.arch_model_diff_harness import verify_reference

        with tempfile.TemporaryDirectory() as directory:
            report = verify_reference(Path(directory) / "missing")
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(report["baseline_passed"])
