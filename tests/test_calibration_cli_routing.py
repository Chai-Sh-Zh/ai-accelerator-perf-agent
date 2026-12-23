"""CLI integration coverage for trace calibration and real MiniCPM5 routing captures."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.calibration.core import CalibrationStore
from perf_agent.cli import main as cli_main
from perf_agent.engine.legality import auto_retile_mapping
from perf_agent.ir.base import OptimalityLevel, RunMode, SolverMode, sha256_bytes
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.orchestrator.runner import run_perf_analysis


def _trace(trace_id: str, split: str) -> dict[str, object]:
    return {
        "trace_id": trace_id,
        "capture_id": "capture-" + trace_id,
        "source": "synthetic",
        "tier": 1,
        "workload_family": "l1_bw",
        "hw_profile": "npu_a1_perform_4slice",
        "sw_revision": "fixture-r1",
        "split": split,
        "cache_state": "cold",
        "clock_ghz": 1.0,
        "clock_domain": "device_cycles",
        "host_launch_us": 0.0,
        "predicted_cycles": 1000.0,
        "size": 4096,
        "device_cycles": 1000.0,
        "transfer_bytes": 102400,
    }


def _route_rows(*, source: str = "synthetic", sample_id: str = "sample-1") -> list[dict[str, object]]:
    hw = load_hardware_performance_ir()
    topology_hash = build_minicpm5_graph(hw, sequence=1).config_hash
    # One token selects 16 distinct experts. This satisfies top-k conservation
    # while keeping the end-to-end prediction fixture small.
    histogram = [1] * 16 + [0] * 144
    return [
        {
            "model_id": "openbmb/MiniCPM5-15B-A2.5B",
            "config_hash": topology_hash,
            "dataset_id": "mini-inference-2026-01",
            "sample_id": sample_id,
            "source": source,
            "split": "test",
            "batch": 1,
            "sequence": 1,
            "past": 0,
            "layer": layer,
            "layer_type": "moe",
            "top_k": 16,
            "histogram": histogram,
            "e_score_correction_bias": [0.0] * 160,
        }
        for layer in range(1, 28)
    ]


class CalibrationCliRoutingTests(unittest.TestCase):
    def test_synthetic_calibrate_persists_unapproved_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_path = root / "traces.json"
            trace_path.write_text(json.dumps([_trace("train-1", "train"),
                                              _trace("validation-1", "validation")]))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = cli_main(["calibrate", "--trace", str(trace_path), "--out-store",
                               str(root / "store")])
            self.assertEqual(rc, 0)
            payload = json.loads(output.getvalue())
            self.assertFalse(payload["approved"])
            record = CalibrationStore(root / "store").load(payload["version"])
            self.assertFalse(record.approved)
            self.assertEqual(record.fits[0].training_trace_ids, ("train-1",))
            self.assertEqual(record.fits[0].validation_trace_ids, ("validation-1",))

    def test_calibrate_reviewer_without_regression_evidence_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_path = root / "traces.json"
            trace_path.write_text(json.dumps([_trace("train-1", "train"),
                                              _trace("validation-1", "validation")]))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "--checks"):
                cli_main(["calibrate", "--trace", str(trace_path), "--out-store",
                          str(root / "store"), "--reviewer", "reviewer-a"])
            self.assertFalse((root / "store").exists())

    def test_synthetic_calibration_cannot_be_published_with_review_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_path = root / "traces.json"
            trace_path.write_text(json.dumps([_trace("train-1", "train"),
                                              _trace("validation-1", "validation")]))
            checks = root / "checks.json"
            checks.write_text(json.dumps([dict(tier=tier, before_passed=1, before_total=1,
                                               after_passed=1, after_total=1, evidence="fixture-check")
                                          for tier in (0, 1, 2)]))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "ineligible"):
                cli_main(["calibrate", "--trace", str(trace_path), "--out-store",
                          str(root / "store"), "--reviewer", "reviewer-a", "--checks", str(checks)])
            self.assertFalse((root / "store").exists())

    def test_routing_stats_exports_27_layer_workload_and_prediction_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "routes.json"
            rows = _route_rows()
            for row in rows:
                row["sequence"] = 2
                row["histogram"] = ([2] * 16 + [0] * 144 if row["layer"] == 1
                                    else [1] * 32 + [0] * 128)
            source.write_text(json.dumps(rows))
            out = root / "out"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = cli_main(["routing-stats", "--input", str(source), "--out-dir", str(out),
                               "--predict"])
            self.assertEqual(rc, 0)
            response = json.loads(output.getvalue())
            summary = json.loads((out / "routing_summary.json").read_text())
            workload = json.loads((out / "workload_ir.json").read_text())
            self.assertEqual(len(summary["groups"]), 27)
            self.assertTrue(all(group["n"] == 1 for group in summary["groups"]))
            self.assertEqual(len(workload["moe_spec"]["layer_histograms"]), 27)
            self.assertEqual(workload["moe_spec"]["routing_split"], "test")
            self.assertEqual(response["prediction_verdict"], "PARTIAL")
            attribution = response["routing_source_attribution"]
            self.assertEqual(attribution["captured_source"], "synthetic")
            self.assertEqual(attribution["captured_dataset_id"], "mini-inference-2026-01")
            self.assertEqual(attribution["captured_dataset_sha256"], response["routing_dataset_sha256"])
            self.assertEqual(attribution["evidence_type"], "ANALYTICAL_DERIVATION")
            self.assertFalse(attribution["hardware_measurement"])
            self.assertEqual(attribution["captured_prediction_verdict"], "PARTIAL")
            self.assertEqual(attribution["theoretical_prediction_verdict"], "PARTIAL")
            self.assertEqual(
                attribution["captured_minus_theoretical_cycles"],
                attribution["captured_prediction_cycles"] - attribution["theoretical_prediction_cycles"],
            )
            self.assertNotEqual(attribution["captured_prediction_cycles"],
                                attribution["theoretical_prediction_cycles"])
            self.assertTrue(Path(response["theoretical_prediction_run_dir"]).is_dir())
            prediction_dir = Path(response["prediction_run_dir"])
            result = json.loads((prediction_dir / "result_evidence_ir.json").read_text())
            self.assertEqual(len(result["gate_results"]), 4)
            self.assertTrue(all(gate["passed"] for gate in result["gate_results"]))
            self.assertTrue(result["unresolved_items"])
            self.assertTrue(result["scenario_watermark"])
            self.assertEqual(len([node for node in result["operator_results"]
                                  if node["op_type"] == "grouped_linear"]), 54)
            grouped = {node["op_id"]: node["dual_mac_util"] for node in result["operator_results"]
                       if node["op_type"] == "grouped_linear"}
            first = grouped["layer_01.experts_gate_up"]
            second = grouped["layer_02.experts_gate_up"]
            self.assertEqual(first["useful_macs"], second["useful_macs"])
            self.assertEqual(second["executed_padded_macs"], 2 * first["executed_padded_macs"])
            manifest = json.loads((prediction_dir / "run_manifest.json").read_text())
            for name, checksum in manifest["artifact_sha256"].items():
                self.assertEqual(sha256_bytes((prediction_dir / name).read_bytes()), checksum)

    def test_partial_routing_capture_is_rejected_without_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = _route_rows()[:-1]
            source = root / "routes.json"
            source.write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "exactly one row"):
                cli_main(["routing-stats", "--input", str(source), "--out-dir", str(root / "out"),
                          "--predict"])
            self.assertFalse((root / "out" / "prediction").exists())

    def test_routing_split_selection_uses_selected_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = _route_rows(sample_id="a-train")
            rows.extend(_route_rows(sample_id="z-test"))
            for row in rows[:27]:
                row["split"] = "train"
            source = root / "routes.json"
            source.write_text(json.dumps(rows))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                rc = cli_main(["routing-stats", "--input", str(source), "--out-dir",
                               str(root / "out"), "--sample-id", "z-test", "--split", "test"])
            self.assertEqual(rc, 0)
            workload = json.loads((root / "out" / "workload_ir.json").read_text())
            self.assertEqual(workload["moe_spec"]["routing_split"], "test")
            self.assertEqual(workload["moe_spec"]["routing_source"], "synthetic")

    def test_missing_requested_split_is_rejected_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "routes.json"
            source.write_text(json.dumps(_route_rows()))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "No samples in split"):
                cli_main(["routing-stats", "--input", str(source), "--out-dir",
                          str(root / "out"), "--split", "validation"])

    def test_mixed_route_provenance_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = _route_rows()
            rows[13]["source"] = "inference"
            source = root / "routes.json"
            source.write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "one provenance"):
                cli_main(["routing-stats", "--input", str(source), "--out-dir", str(root / "out")])

    def test_invalid_graph_contract_is_delivered_by_perf_analysis(self) -> None:
        hw = load_hardware_performance_ir()
        graph = build_minicpm5_graph(hw, sequence=1)
        # Corrupt the per-layer capture contract after construction. The runner
        # should classify this as INVALID and persist the normal delivery bundle.
        graph = replace(graph, moe_spec=replace(graph.moe_spec, layer_histograms=((1,) * 160,) * 26))
        mapping = MappingIR(
            mapping_id="invalid_capture_fixture",
            solver_mode=SolverMode.PHYSICS_STRICT,
            optimality_level=OptimalityLevel.SINGLE_POLICY,
            enable_auto_retile=True,
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id, assigned_engine=op.engine_hint)
                                   for op in graph.operators),
        )
        mapping, _ = auto_retile_mapping(graph, hw, mapping)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "invalid"
            run = run_perf_analysis(workload=graph, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
                                    output_dir=out)
            self.assertEqual(run.result.result_verdict.value, "INVALID")
            self.assertIsNotNone(run.bundle)
            self.assertTrue((out / "result_evidence_ir.json").exists())


if __name__ == "__main__":
    unittest.main()
