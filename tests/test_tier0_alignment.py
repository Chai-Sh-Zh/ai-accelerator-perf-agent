"""Optional Tier 0 integration checks; set ARCH_MODEL_DIR to the pinned checkout."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.audit_harness.arch_model_diff_harness import OVERLAP_CASES, verify_reference
from perf_agent.engine.legality import LegalityChecker
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import make_q_gate_proj_workload


class TaskModelTest(unittest.TestCase):
    """Exercise Python-only behavior without the optional external engine."""

    def setUp(self):
        from perf_agent.engine.everest import TaskConfig, solve_task

        self.solve = solve_task
        self.hw = load_hardware_performance_ir(profile_id="everest_rtl_2slice")
        # Synthetic timing inputs: no reference measurements or golden cycles.
        self.config = TaskConfig(positions=64, l0_passes=8, l1_passes=1, odma_bw=64,
                                 dispatch=7, start=3, mac=4, fetch=1, post=2, response=5)
        self.policy = MappingIR(mapping_id="unit", enable_ddr_latency=False, enable_l1_efficiency=False,
                                enable_descriptor_overhead=False, enable_op_startup_teardown=False)

    def test_task_fills_and_drains_once_even_with_padding(self):
        workload = make_q_gate_proj_workload(seq_len=77, k_dim=1024, n_dim=3072)
        result, _ = self.solve(workload, self.hw, self.policy, self.config)
        self.assertEqual(result["tiles_per_slice"], 2 * 24)
        self.assertEqual(result["issue_cycles"], 128 * 1024 * 3072 / (2 * 4096))
        slower, _ = self.solve(workload, self.hw, self.policy, replace(self.config, response=12, start=6))
        self.assertEqual(slower["tae_cycles"] - result["tae_cycles"], 10)
        self.assertEqual(slower["memory_cycles"] - result["memory_cycles"], 7)

    def test_window_pressure_reloads_weights_without_restarting_task(self):
        workload = make_q_gate_proj_workload(seq_len=1536, k_dim=2048, n_dim=8192)
        result, _ = self.solve(workload, self.hw, self.policy, self.config)
        self.assertEqual(result["weight_reads"], 2)
        self.assertEqual(result["ddr_read_bytes"], 1536 * 2048 * 2 + 2 * 2048 * 8192 // 2)
        self.assertEqual(result["tae_cycles"], self.config.start + result["issue_cycles"] + result["drain_cycles"])

    def test_illegal_ring_and_production_profile_rejected(self):
        workload = make_q_gate_proj_workload()
        with self.assertRaises(ValueError):
            self.solve(workload, self.hw, self.policy, replace(self.config, l0_passes=64))
        with self.assertRaises(ValueError):
            self.solve(workload, load_hardware_performance_ir(), self.policy, self.config)


@unittest.skipUnless(os.environ.get("ARCH_MODEL_DIR"), "optional pinned arch_model checkout")
class Tier0AlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = verify_reference(Path(os.environ["ARCH_MODEL_DIR"]))
        cls.hw = load_hardware_performance_ir(profile_id="everest_rtl_2slice")

    def test_baseline_is_not_alignment(self):
        self.assertEqual(self.report["checks_passed"], 257)
        rows = self.report["oracle_diff_report"]["cases"]
        self.assertEqual(len(rows), 16)
        self.assertEqual(tuple(tuple(row["shape_mkn"]) for row in rows), OVERLAP_CASES)
        errors = []
        for row in rows:
            oracle = row["reference_cycles"]
            error = abs(row["aligned_cycles"] - oracle) / oracle
            self.assertEqual(error, row["unexplained_residual"])
            self.assertEqual(row["passed"], error <= 0.02)
            self.assertEqual(row["input_diff"]["macs_delta"], 0)
            errors.append(error)
        self.assertLessEqual(max(errors), 0.02, [f"{err:.3%}" for err in errors])
        self.assertEqual(self.report["status"], "ALIGNED")

    def test_replay_both_legal_mappings(self):
        rows = self.report["oracle_diff_report"]["cases"]
        for row in rows:
            m, k, n = row["shape_mkn"]
            workload = make_q_gate_proj_workload(seq_len=m, k_dim=k, n_dim=n)
            for arm in ("native", "aligned"):
                evidence = row["mapping_evidence"][arm]
                self.assertTrue(evidence["is_legal"])
                policy = MappingIR(mapping_id=evidence["mapping_id"], **evidence["switches"],
                                   operator_mappings=(OperatorMapping(**evidence["tile"]),))
                self.assertTrue(LegalityChecker().check(workload, self.hw, policy).is_legal)
                self.assertEqual(len(evidence["switches"]), 4)
                self.assertEqual(set(evidence["switches"].values()), {arm == "native"})
            self.assertGreater(row["native_cycles"], row["aligned_cycles"])

    def test_pipeline_stages_match_independently(self):
        for row in self.report["oracle_diff_report"]["cases"]:
            aligned = row["aligned_metrics"]
            self.assertEqual(aligned["total_cycles"], max(aligned["compute_cycles"], aligned["memory_cycles"]))
            for field in ("tiles_per_slice", "strategy", "act_reads", "weight_reads", "ddr_read_bytes",
                          "ddr_write_bytes", "tae_cycles", "mdma_cycles", "ddr_cycles", "startup_cycles",
                          "drain_cycles", "compute_cycles", "memory_cycles"):
                self.assertEqual(aligned[field], row["reference_metrics"][field], (row["shape_mkn"], field))
