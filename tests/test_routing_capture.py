from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from perf_agent.adapters.routing_capture import RoutingCapture
from perf_agent.adapters.routing_trace_adapter import load_routing_dataset
from perf_agent.cli import main


class TensorStub:
    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return copy.deepcopy(self.value)


class GateStub:
    def __init__(self):
        self.callbacks = []
        self.bias = TensorStub([0.0] * 160)

    def register_forward_hook(self, callback):
        self.callbacks.append(callback)

        class Handle:
            def remove(handle):
                self.callbacks.remove(callback)

        return Handle()

    def forward(self, choices):
        output = ("unrelated value", TensorStub(choices))
        for callback in self.callbacks:
            callback(self, (), output)
        return output


def record_all(capture, *, bias=None):
    for layer in range(1, 28):
        capture.record_layer(layer, [list(range(16))], [0.0] * 160 if bias is None else bias)


class RoutingCaptureTests(unittest.TestCase):
    def test_explicit_hooks_round_trip_and_cleanup(self):
        capture = RoutingCapture(dataset_id="fixture", source="synthetic")
        gates = {layer: GateStub() for layer in range(1, 28)}
        gates[1].bias = TensorStub([0.12345679104328156, 1.0e-14] + [0.0] * 158)
        with capture.hooks(gates, selected_experts=lambda output: output[1],
                           correction_bias=lambda gate: gate.bias):
            with capture.sample(sample_id="prefill", split="test", batch=2, sequence=2):
                for layer, gate in gates.items():
                    gate.forward([[list(range(layer, layer + 16)) for _ in range(2)] for _ in range(2)])
            self.assertTrue(all(len(gate.callbacks) == 1 for gate in gates.values()))
            with capture.sample(sample_id="decode", split="test", batch=2, sequence=1, past=2):
                for gate in gates.values():
                    gate.forward([list(range(16))] * 2)
        self.assertTrue(all(not gate.callbacks for gate in gates.values()))
        self.assertEqual(len(capture.dataset().rows), 54)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = capture.export(root / "routes.json")
            loaded = load_routing_dataset(root / "routes.json", expected_input_sha256=summary["input_sha256"])
            self.assertEqual(loaded.summary()["dataset_sha256"], summary["dataset_sha256"])
            prefill = loaded.sample("prefill", split="test", batch=2, sequence=2, past=0)
            self.assertEqual(prefill[0].histogram[1], 4)
            self.assertEqual(prefill[0].token_experts[0], tuple(range(1, 17)))
            self.assertEqual(prefill[0].e_score_correction_bias[:2], (0.12345679104328156, 1.0e-14))
            self.assertEqual(summary["token_capture_rows"], 54)
            self.assertEqual(summary["source"], "synthetic")
            self.assertEqual(main(["routing-stats", "--input", str(root / "routes.json"),
                                   "--sample-id", "decode", "--out-dir", str(root / "out")]), 0)
            with self.assertRaises(FileExistsError):
                capture.export(root / "routes.json")

    def test_failed_partial_and_duplicate_samples_are_discarded(self):
        capture = RoutingCapture(dataset_id="fixture", source="synthetic")
        with (self.assertRaisesRegex(ValueError, "all 27"),
              capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
            capture.record_layer(1, [list(range(16))], [0.0] * 160)
        with (self.assertRaisesRegex(RuntimeError, "inference failure"),
              capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
            record_all(capture)
            raise RuntimeError("inference failure")
        with (self.assertRaisesRegex(ValueError, "exactly once"),
              capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
            record_all(capture)
            capture.record_layer(1, [list(range(16))], [0.0] * 160)
        with capture.sample(sample_id="sample", split="test", batch=1, sequence=1):
            record_all(capture)
        with (self.assertRaisesRegex(ValueError, "already exists"),
              capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
            self.fail("Duplicate sample must fail before inference")
        with (self.assertRaisesRegex(ValueError, "bias changed"),
              capture.sample(sample_id="other", split="test", batch=1, sequence=1)):
            record_all(capture, bias=[1.0] * 160)
        self.assertEqual(len(capture.dataset().rows), 27)

    def test_invalid_metadata_and_selected_experts_are_rejected(self):
        for source in ("unknown", "rtl", ""):
            with self.subTest(source=source), self.assertRaises(ValueError):
                RoutingCapture(dataset_id="fixture", source=source)
        capture = RoutingCapture(dataset_id="fixture", source="synthetic")
        for metadata in ({"batch": True}, {"sequence": 0}, {"split": "unknown"},
                         {"past": 1, "sequence": 2}, {"sample_id": ""}):
            values = dict(sample_id="sample", split="test", batch=1, sequence=1)
            values.update(metadata)
            with self.subTest(metadata=metadata), self.assertRaises(ValueError), capture.sample(**values):
                self.fail("Invalid metadata must fail before inference")
        invalid = ([], [[0] * 16], [[160] + list(range(15))], [[0.0] + list(range(1, 16))],
                   [list(range(16))] * 2, [list(range(16))[:15]], "scores")
        for index, experts in enumerate(invalid):
            with (self.subTest(index=index), self.assertRaises(ValueError),
                  capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
                capture.record_layer(1, experts, [0.0] * 160)
        for bias in ([0.0] * 159, [float("nan")] * 160, [float("inf")] * 160, [True] * 160):
            with (self.subTest(bias=bias[0]), self.assertRaises(ValueError),
                  capture.sample(sample_id="sample", split="test", batch=1, sequence=1)):
                capture.record_layer(1, [list(range(16))], bias)
        with self.assertRaisesRegex(ValueError, "Open a sample"):
            capture.record_layer(1, [list(range(16))], [0.0] * 160)

    def test_hook_removal_after_failure_and_registration_error(self):
        capture = RoutingCapture(dataset_id="fixture", source="synthetic")
        gates = {layer: GateStub() for layer in range(1, 28)}
        selectors = dict(selected_experts=lambda output: output[1], correction_bias=lambda gate: gate.bias)
        with self.assertRaisesRegex(RuntimeError, "failed"), capture.hooks(gates, **selectors):
            raise RuntimeError("failed")
        self.assertTrue(all(not gate.callbacks for gate in gates.values()))
        for invalid in ({1: GateStub()}, dict.fromkeys(range(1, 28), GateStub())):
            with self.subTest(keys=list(invalid)), self.assertRaises(ValueError), capture.hooks(invalid, **selectors):
                self.fail("Invalid gate mapping must fail before attachment")

        def failed_registration(callback):
            raise RuntimeError("registration failed")

        gates[10].register_forward_hook = failed_registration
        with self.assertRaisesRegex(RuntimeError, "registration failed"), capture.hooks(gates, **selectors):
            self.fail("Registration failure must prevent inference")
        self.assertTrue(all(not gate.callbacks for gate in gates.values()))

    def test_nested_capture_and_premature_export_are_rejected(self):
        capture = RoutingCapture(dataset_id="fixture", source="synthetic")
        with capture.sample(sample_id="sample", split="test", batch=1, sequence=1):
            with (self.assertRaisesRegex(ValueError, "Nested"),
                  capture.sample(sample_id="nested", split="test", batch=1, sequence=1)):
                self.fail("Nested capture must fail")
            with self.assertRaisesRegex(ValueError, "Finish"):
                capture.dataset()
            record_all(capture)
        with (self.assertRaisesRegex(ValueError, "Rank-3"),
              capture.sample(sample_id="bad", split="test", batch=2, sequence=1)):
            capture.record_layer(1, [[list(range(16))] * 2], [0.0] * 160)
