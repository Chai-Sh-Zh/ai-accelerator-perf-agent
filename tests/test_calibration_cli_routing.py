"""CLI integration coverage for trace calibration and real MiniCPM5 routing captures."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.adapters.routing_trace_adapter import load_routing_dataset
from perf_agent.calibration.core import CalibrationStore
from perf_agent.cli import main as cli_main
from perf_agent.engine.legality import auto_retile_mapping
from perf_agent.ir.base import OptimalityLevel, RunMode, SolverMode, sha256_bytes, sha256_obj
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
            self.assertEqual(payload["input_sha256"], sha256_bytes(trace_path.read_bytes()))
            self.assertEqual(payload["dataset_sha256"], sha256_obj(record.traces))
            self.assertEqual(record.fits[0].training_trace_ids, ("train-1",))
            self.assertEqual(record.fits[0].validation_trace_ids, ("validation-1",))

    def test_calibration_digest_mismatch_prevents_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace_path = root / "traces.json"
            trace_path.write_text(json.dumps([_trace("t", "train"), _trace("v", "validation")]))
            digest = sha256_bytes(trace_path.read_bytes())
            trace_path.write_bytes(trace_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "Trace input SHA-256"):
                cli_main(["calibrate", "--trace", str(trace_path), "--out-store", str(root / "store"),
                          "--expected-input-sha256", digest])
            self.assertFalse((root / "store").exists())

    def test_trace_digests_distinguish_file_encoding_from_fitted_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [_trace("v", "validation"), _trace("t", "train")]
            (root / "traces.json").write_text(json.dumps(rows))
            with (root / "traces.csv").open("w", newline="", encoding="utf-8-sig") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(reversed(rows))
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError:
                pass
            else:
                pq.write_table(pa.Table.from_pylist(rows), root / "traces.parquet")
            outputs = []
            for path in sorted(root.glob("traces.*")):
                with self.subTest(encoding=path.suffix):
                    digest = sha256_bytes(path.read_bytes())
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(cli_main(["calibrate", "--trace", str(path), "--out-store",
                                                   str(root / "store"), "--expected-input-sha256", digest]), 0)
                    payload = json.loads(output.getvalue())
                    self.assertEqual(payload["input_sha256"], digest)
                    outputs.append(payload)
            self.assertEqual(len({p["input_sha256"] for p in outputs}), len(outputs))
            self.assertEqual(len({p["dataset_sha256"] for p in outputs}), 1)
            self.assertEqual(len({p["version"] for p in outputs}), 1)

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
            shapes = json.loads((out / "routing_shape_comparison.json").read_bytes())
            self.assertFalse(shapes["hardware_measurement"])
            self.assertEqual(shapes["source"], "synthetic")
            self.assertEqual(shapes["input_sha256"], sha256_bytes(source.read_bytes()))
            sample = shapes["samples"][0]
            self.assertEqual(len(sample["layers"]), 27)
            self.assertEqual(sample["active_routed_weight_bytes"], (16 + 26 * 32) * shapes["expert_weight_bytes"])
            first, second = sample["layers"][:2]
            self.assertEqual(first["logical_assignments"], second["logical_assignments"])
            self.assertEqual(first["hardware_padded_rows"] * 2, second["hardware_padded_rows"])
            self.assertEqual(first["active_routed_weight_bytes"] * 2, second["active_routed_weight_bytes"])
            self.assertEqual(first["expected_uniform_active_experts"], second["expected_uniform_active_experts"])
            self.assertEqual(len(workload["moe_spec"]["layer_histograms"]), 27)
            self.assertEqual(workload["moe_spec"]["routing_split"], "test")
            self.assertEqual(response["prediction_verdict"], "PARTIAL")
            comparison = json.loads(Path(response["routing_des_comparison"]).read_text())
            self.assertFalse(comparison["hardware_measurement"])
            self.assertEqual(comparison["source"], "synthetic")
            self.assertEqual(comparison["input_sha256"], sha256_bytes(source.read_bytes()))
            self.assertEqual(comparison["captured_minus_theoretical_cycles"],
                             comparison["schedules"]["captured"]["makespan"]
                             - comparison["schedules"]["theoretical"]["makespan"])
            for schedule in comparison["schedules"].values():
                self.assertEqual(schedule["status"], "completed")
                self.assertGreater(len(schedule["events"]), 800)
                self.assertEqual(len({e["op_id"] for e in schedule["events"]}), len(schedule["events"]))
                self.assertEqual(max(e["end"] for e in schedule["events"]), schedule["makespan"])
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
            theoretical_dir = Path(response["theoretical_prediction_run_dir"])
            theoretical_manifest = json.loads((theoretical_dir / "run_manifest.json").read_text())
            self.assertEqual(manifest["replay_command"], theoretical_manifest["replay_command"])
            command = shlex.split(manifest["replay_command"])
            self.assertEqual(command[command.index("--out-dir") + 1], str(out))
            self.assertEqual(command[command.index("--expected-input-sha256") + 1], sha256_bytes(source.read_bytes()))
            for option, expected in (("--batch", "1"), ("--sequence", "2"), ("--past", "0")):
                self.assertEqual(command[command.index(option) + 1], expected)
            for name, checksum in manifest["artifact_sha256"].items():
                self.assertEqual(sha256_bytes((prediction_dir / name).read_bytes()), checksum)

    def test_routing_replay_requires_explicit_matching_input_and_protects_it(self) -> None:
        from perf_agent.replay import audit_replays

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture.json"
            capture.write_text(json.dumps(_route_rows()), encoding="utf-8")
            data_dir = root / "data"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["routing-stats", "--input", str(capture), "--out-dir",
                                           str(data_dir), "--predict"]), 0)
            source_dir = data_dir / "prediction"
            source_manifest = source_dir / "run_manifest.json"
            self.assertTrue(source_manifest.is_file())
            matching = root / "same-bytes.json"
            capture.rename(matching)
            with self.assertRaisesRegex(ValueError, "explicitly"):
                audit_replays(source_manifest, root / "no-input.json", runs=5)
            with self.assertRaisesRegex(ValueError, "input delivery artifact"):
                audit_replays(source_manifest, matching, runs=5, routing_input=matching)
            changed = root / "changed.json"
            changed.write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit_replays(source_manifest, root / "bad-hash.json", runs=5, routing_input=changed)
            good = audit_replays(source_manifest, root / "audit.json", runs=5, timeout_seconds=180,
                                 routing_input=matching)
            self.assertEqual(good["status"], "passed")
            self.assertEqual(len(good["replays"]), 5)

    def test_token_routes_derive_histograms_with_source_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tokens.json"
            rows = _route_rows()
            for row in rows:
                row.pop("histogram")
                row["sequence"] = 2
                row["token_experts"] = [list(range(16)), list(range(8, 24))]
            source.write_text(json.dumps(rows))
            dataset = load_routing_dataset(source)
            self.assertEqual(dataset.rows[0].histogram, (1,) * 8 + (2,) * 8 + (1,) * 8 + (0,) * 136)
            summary = dataset.summary()
            self.assertEqual(summary["input_sha256"], sha256_bytes(source.read_bytes()))
            self.assertEqual(summary["token_capture_rows"], 27)
            source.write_text(json.dumps(rows, indent=2))
            formatted = load_routing_dataset(source)
            self.assertEqual(formatted.summary()["dataset_sha256"], summary["dataset_sha256"])
            self.assertNotEqual(formatted.input_sha256, dataset.input_sha256)

    def test_token_routes_reject_invalid_topk_and_histogram_mismatch(self) -> None:
        for choices in ([list(range(15))], [[0] * 16], [list(range(15)) + [160]],
                        [list(range(15)) + [True]], [], [list(range(16)), list(range(16))]):
            with self.subTest(choices=choices), tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "tokens.json"
                rows = _route_rows()
                rows[0]["token_experts"] = choices
                source.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError, "token_experts"):
                    load_routing_dataset(source)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tokens.json"
            rows = _route_rows()
            rows[0]["token_experts"] = [list(range(1, 17))]
            source.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "match the declared"):
                load_routing_dataset(source)

    def test_expected_routing_input_digest_rejects_changed_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "routes.json"
            source.write_text(json.dumps(_route_rows()))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "SHA-256"):
                cli_main(["routing-stats", "--input", str(source), "--out-dir", str(root / "out"),
                          "--expected-input-sha256", "0" * 64])
            self.assertFalse((root / "out").exists())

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
