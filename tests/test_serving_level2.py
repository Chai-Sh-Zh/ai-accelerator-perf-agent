"""Level 2 scheduling, queue order, cache residency, tail latency and CLI tests."""

import argparse
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from perf_agent import serving_cli
from perf_agent.engine.serving_level2 import Request, Scheduler, ServingScenario, StepTiming, simulate_serving
from perf_agent.ir.base import canonical_json, sha256_bytes
from perf_agent.reporting.serving import serving_reports

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/serving_scenario.json"
SAMPLED_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/serving_distribution.json"


class TestServingLevel2(unittest.TestCase):
    def setUp(self):
        self.scenario = ServingScenario.from_dict(json.loads(EXAMPLE.read_text()))

    def test_continuous_admission_and_prefix_reuse(self):
        result = simulate_serving(self.scenario)
        self.assertEqual(result["watermark"], "SCENARIO_ASSUMED")
        events = result["events"]
        self.assertEqual([e["request_ids"] for e in events], [["A"], ["B"], ["A", "B"], ["C"], ["A"]])
        self.assertEqual([e["kv_reserved_bytes"] for e in events], [48, 64, 64, 56, 48])
        self.assertEqual([e["kv_live_bytes"] for e in events], [32, 40, 56, 48, 48])
        self.assertEqual([e["end_ns"] for e in events], [10, 15, 19, 26, 29])
        rows = result["requests"]
        self.assertEqual([r["queue_ns"] for r in rows], [0, 7, 15])
        self.assertEqual([r["ttft_ns"] for r in rows], [10, 12, 22])
        self.assertEqual([r["latency_ns"] for r in rows], [29, 16, 22])
        self.assertEqual([r["avg_tpot_ns"] for r in rows], [9.5, 4, None])
        self.assertAlmostEqual(result["summary"]["output_tokens_per_s"], 6e9 / 29)
        self.assertEqual(result["summary"]["latency_ns"], {"p50": 22, "p95": 29, "p99": 29})
        self.assertEqual(result["summary"]["peak_kv_reserved_bytes"], 64)
        reports = serving_reports(result)
        self.assertIn("Batch timeline", reports["analysis.html"])
        self.assertIn("Queue", reports["summary.md"])
        self.assertIn("request_queue_ns", reports["summary.md"])
        self.assertEqual(reports["evidence_manifest.json"]["scenario_hash"], result["scenario_hash"])
        self.assertEqual(canonical_json(result), canonical_json(simulate_serving(self.scenario)))

    def test_kv_blocked_head_delays_next_request(self):
        s = ServingScenario("s", Scheduler("fifo_prefill_first", 3, 32, 8, ()),
                            (Request("first", 10, 2, 1), Request("blocked", 10, 2, 0), Request("small", 10, 1, 0)),
                            (StepTiming("prefill", (2,), (0,), 10), StepTiming("decode", (1,), (2,), 5),
                             StepTiming("prefill", (2, 1), (0, 0), 10)))
        result = simulate_serving(s)
        self.assertEqual([e["request_ids"] for e in result["events"]], [["first"], ["first"], ["blocked", "small"]])
        self.assertEqual(result["summary"]["makespan_ns"], 25)
        self.assertEqual(result["summary"]["queue_ns"]["p95"], 15)

    def test_distinct_p95_and_p99(self):
        s = ServingScenario("s", Scheduler("fifo_prefill_first", 1, 8, 8, ()),
                            tuple(Request(str(i), 0, 1, 0) for i in range(100)),
                            (StepTiming("prefill", (1,), (0,), 1),))
        result = simulate_serving(s)
        self.assertEqual(result["summary"]["latency_ns"], {"p50": 50, "p95": 95, "p99": 99})
        self.assertIsNone(result["summary"]["avg_tpot_ns"]["p95"])

    def test_missing_policy_timing_capacity_or_prefix_are_rejected(self):
        s = self.scenario
        with self.assertRaises(ValueError):
            replace(s.scheduler, policy="unspecified")
        with self.assertRaises(ValueError):
            ServingScenario.from_dict({})
        with self.assertRaises(ValueError):
            StepTiming("decode", (1,), (1,), True)
        for invalid in (replace(s, timings=s.timings[:-1]), replace(s, timings=s.timings * 2),
                        replace(s, arrivals=s.arrivals[::-1]), replace(s, arrivals=s.arrivals * 2),
                        replace(s, scheduler=replace(s.scheduler, kv_capacity_bytes=32)),
                        replace(s, scheduler=replace(s.scheduler, pinned_prefixes=()))):
            with self.assertRaises(ValueError):
                simulate_serving(invalid)

    def test_cli_replay_and_invalid_input(self):
        parser = argparse.ArgumentParser()
        serving_cli.register_parser(parser.add_subparsers(dest="command"))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = parser.parse_args(["serve", "--input", str(EXAMPLE), "--out-dir", tmp])
            manifests = []
            for _ in range(5):
                self.assertEqual(serving_cli.run(args), 0)
                manifest = json.loads((root / "artifact_manifest.json").read_text())
                manifests.append(manifest)
                self.assertEqual(set(manifest), {"serving_result.json", "serving_scenario.json", "analysis.html", "summary.md", "evidence_manifest.json"})
                for path, digest in manifest.items():
                    self.assertEqual(sha256_bytes((root / path).read_bytes()), digest)
            self.assertTrue(all(m == manifests[0] for m in manifests))
            args.input = root / "empty.json"
            args.input.write_text("{}")
            self.assertEqual(serving_cli.run(args), 2)
            self.assertIn("INVALID", (root / "input_diagnostic.json").read_text())

    def test_main_cli_command_and_html_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = json.loads(EXAMPLE.read_text())
            payload["source_id"] = '</script><img src=x onerror="alert(1)">'
            payload["arrivals"][0]["request_id"] = '<script>alert("request")</script>'
            source = root / "scenario.json"
            source.write_text(json.dumps(payload))
            completed = subprocess.run(
                [sys.executable, "-m", "perf_agent", "serve", "--input", str(source), "--out-dir", str(root / "out")],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(completed.stdout)["verdict"], "COMPLETE")
            page = (root / "out" / "analysis.html").read_text()
            self.assertNotIn(payload["source_id"], page)
            self.assertNotIn(payload["arrivals"][0]["request_id"], page)
            self.assertIn("SCENARIO_ASSUMED", page)
            self.assertIn("&lt;img", page)
            manifest = json.loads((root / "out" / "evidence_manifest.json").read_text())
            self.assertGreater(len(manifest["records"]), 12)
            self.assertTrue(all(record["coverage_tag"] == "extrapolated" for record in manifest["records"]))

    def test_distribution_example_runs_through_main_cli_and_exports_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            completed = subprocess.run(
                [sys.executable, "-m", "perf_agent", "serve",
                 "--input", str(SAMPLED_EXAMPLE), "--out-dir", str(root / "out")],
                capture_output=True, text=True, check=True,
            )
            response = json.loads(completed.stdout)
            self.assertEqual(response["verdict"], "COMPLETE")
            result = json.loads((root / "out" / "serving_result.json").read_text())
            trace = json.loads((root / "out" / "serving_trace.json").read_text())
            self.assertEqual(result["summary"]["request_count"], 4)
            self.assertEqual(result["summary"]["prefix_hit_tokens"], 8)
            self.assertEqual(len(trace["arrivals"]), 4)
            self.assertNotIn("arrival_distribution", trace)
            manifest = json.loads((root / "out" / "artifact_manifest.json").read_text())
            for name, checksum in manifest.items():
                self.assertEqual(sha256_bytes((root / "out" / name).read_bytes()), checksum)

    def test_sampled_trace_and_replay_artifact(self):
        payload = json.loads(EXAMPLE.read_text())
        payload.pop("arrivals")
        payload["arrival_distribution"] = {
            "seed": 47, "count": 3, "start_ns": 0, "interarrival_ns": [1, 2],
            "templates": [{"prompt_tokens": 2, "decode_steps": 1, "prefix_id": "shared"}],
        }
        payload["scheduler"]["reusable_prefixes"] = {"shared": 1}
        trace = ServingScenario.from_dict(payload)
        repeated = ServingScenario.from_dict(payload)
        self.assertEqual(trace.arrivals, repeated.arrivals)
        payload.pop("timings", None)
        payload["service_costs"] = {
            "batch_ns": 1, "prefill_token_ns": 1, "decode_token_ns": 1, "attention_pair_ns": 0,
        }
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / "scenario.json"
            source.write_text(json.dumps(payload))
            args = argparse.Namespace(command="serve", input=source, out_dir=Path(tmp) / "out")
            self.assertEqual(serving_cli.run(args), 0)
            replay = json.loads((args.out_dir / "serving_trace.json").read_text())
            replayed = simulate_serving(ServingScenario.from_dict(replay))
            original = json.loads((args.out_dir / "serving_result.json").read_text())
            self.assertEqual(replayed["scenario_hash"], original["scenario_hash"])
            self.assertEqual(original["summary"]["prefix_hit_tokens"], 2)

    def test_decode_first_chunked_mixed_shape_and_token_budget(self):
        s = ServingScenario(
            "mixed", Scheduler("decode_first_chunked", 2, 128, 8, (), max_batch_tokens=4),
            (Request("a", 0, 3, 2), Request("b", 2, 2, 1)),
            (StepTiming("prefill", (3,), (0,), 4),
             StepTiming("mixed", (1, 2), (3, 0), 5, ("decode", "prefill")),
             StepTiming("decode", (1, 1), (4, 2), 2)),
        )
        # Mixed row shapes are accepted explicitly, and token budget never exceeds four.
        result = simulate_serving(s)
        self.assertTrue(any(event["phase"] == "mixed" for event in result["events"]))
        self.assertTrue(all(sum(event["query_tokens"]) <= 4 for event in result["events"]))
