"""Offline fixture with lexically ordered tensor names and distinct values per layer."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from perf_agent.adapters.routing_capture import RoutingCapture
from perf_agent.audit_harness import minicpm5_bias as bias
from perf_agent.ir.base import sha256_bytes


def _prefix(header, payload):
    data = json.dumps(header).encode()
    return len(data).to_bytes(8, "little") + data + payload


class BiasAuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = dict(model_type="minicpm5_moe", num_hidden_layers=28, n_routed_experts=160,
                      num_experts_per_tok=16, first_k_dense_replace=1, hidden_size=2048)
        self.header = {}
        self.payload = b""
        self.vectors = {}
        for layer in sorted(range(1, 28), key=str):
            name = f"model.layers.{layer}.mlp.gate.e_score_correction_bias"
            start = len(self.payload)
            self.vectors[layer] = [layer + i / 256 for i in range(160)]
            self.payload += bias.VECTOR.pack(*self.vectors[layer])
            self.header[name] = dict(dtype="F32", shape=[160], data_offsets=[start, len(self.payload)])
        self.weights = dict.fromkeys(self.header, bias.SHARD)
        self.prefix = _prefix(self.header, self.payload)
        config_data = json.dumps(config).encode()
        index_data = json.dumps({"weight_map": self.weights}).encode()
        self.config = self.root / "config.json"
        self.index = self.root / "model.safetensors.index.json"
        self.shard = self.root / bias.SHARD
        self.config.write_bytes(config_data)
        self.index.write_bytes(index_data)
        self.shard.write_bytes(self.prefix + b"remaining model weights")
        pins = patch.multiple(bias, CONFIG_SHA256=sha256_bytes(config_data), INDEX_SHA256=sha256_bytes(index_data),
                              PREFIX_SIZE=len(self.prefix), PREFIX_SHA256=sha256_bytes(self.prefix))
        pins.start()
        self.addCleanup(pins.stop)

    def test_numeric_layer_order_and_prefix_scope(self):
        report = bias.audit_bias(self.root)
        self.assertFalse(report["hardware_measurement"])
        self.assertIsNone(report["routing_comparison"])
        self.assertEqual(report["distribution"]["count"], 4320)
        self.assertEqual([row["min"] for row in report["layers"]], list(range(1, 28)))
        prefix_path = self.root / "prefix.bin"
        prefix_path.write_bytes(self.prefix)
        self.assertEqual(report, bias.audit_bias(self.root, shard=prefix_path))

    def test_raw_inputs_are_pinned(self):
        for path in (self.config, self.index, self.shard):
            original = path.read_bytes()
            path.write_bytes(b"!" + original[1:])
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                bias.audit_bias(self.root)
            path.write_bytes(original)
        self.shard.write_bytes(self.prefix[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated shard"):
            bias.audit_bias(self.root)

    def test_invalid_metadata_and_nonfinite_payload(self):
        first = next(iter(self.header))
        for change in (dict(dtype="BF16"), dict(shape=[80, 2]), dict(data_offsets=[640, 1280]),
                       dict(data_offsets=[0, 636]), dict(data_offsets=[-640, 0])):
            header = {**self.header, first: {**self.header[first], **change}}
            with self.subTest(change=change), self.assertRaises(ValueError):
                bias._decode(_prefix(header, self.payload), self.weights)
        with self.assertRaisesRegex(ValueError, "Invalid shard"):
            bias._decode(self.prefix, {**self.weights, first: "other"})
        with self.assertRaisesRegex(ValueError, "exactly one"):
            bias._decode(self.prefix, {})
        invalid = bias.VECTOR.pack(*([float("nan")] * 160)) + self.payload[bias.VECTOR.size:]
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            bias._decode(_prefix(self.header, invalid), self.weights)

    def test_capture_comparison_reports_mismatched_layer(self):
        collector = RoutingCapture(dataset_id="fixture", source="synthetic")
        for sample in ("first", "second"):
            with collector.sample(sample_id=sample, split="test", batch=1, sequence=1):
                for layer, vector in self.vectors.items():
                    collector.record_layer(layer, [list(range(16))], vector)
        path = self.root / "capture.json"
        summary = collector.export(path)
        compared = bias.audit_bias(self.root, routing_input=path)["routing_comparison"]
        self.assertEqual(compared["input_sha256"], summary["input_sha256"])
        self.assertEqual(compared["source"], "synthetic")
        self.assertEqual(compared["matched_rows"], 54)
        rows = json.loads(path.read_bytes())
        for row in rows:
            if row["layer"] == 2:
                row["e_score_correction_bias"] = self.vectors[19]
        path.write_text(json.dumps(rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sample first, layer 2"):
            bias.audit_bias(self.root, routing_input=path)
