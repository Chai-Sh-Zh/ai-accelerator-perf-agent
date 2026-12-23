"""Offline inventory extraction, unsupported model handling and formal prediction tests."""

import argparse
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from perf_agent import serving_cli
from perf_agent.adapters.model_ingest import (
    hf_linear_workload,
    hf_mlp_workload,
    inspect_hf_snapshot,
    inspect_onnx,
    onnx_linear_workload,
)
from perf_agent.ir.base import canonical_json, sha256_bytes

try:
    import onnx
except ImportError:
    onnx = None


def _write_shard(path, key, n=64, k=32):
    size = n * k * 2
    header = {key: {"dtype": "BF16", "shape": [n, k], "data_offsets": [0, size]}}
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(size))


class TestModelIngest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        (self.root / "config.json").write_text('{"model_type": "test"}')
        _write_shard(self.root / "model.safetensors", "proj.weight")

    def _cli(self, fmt, src, *flags):
        parser = argparse.ArgumentParser()
        serving_cli.register_parser(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["ingest-model", "--input", str(src), "--format", fmt,
                                  "--out-dir", str(self.out), *flags])
        with redirect_stdout(io.StringIO()):
            return serving_cli.run(args)

    def test_hf_config_and_tensor_contracts(self):
        inv = inspect_hf_snapshot(self.root)
        self.assertEqual(inv["elements"], 2048)
        self.assertEqual(inv["config_hash"], sha256_bytes((self.root / "config.json").read_bytes()))
        self.assertEqual(inv, inspect_hf_snapshot(self.root, expected_config_hash=inv["config_hash"],
                                                 expected_metadata_hash=inv["metadata_hash"]))
        workload = hf_linear_workload(inv, "proj.weight", 16)
        self.assertEqual(workload.parsed_total_params(), 2048)
        self.assertEqual(workload.operators[0].useful_macs, 2048 * 16)
        with self.assertRaisesRegex(ValueError, "config_hash"):
            inspect_hf_snapshot(self.root, expected_config_hash="wrong")
        with self.assertRaisesRegex(ValueError, "metadata_hash"):
            inspect_hf_snapshot(self.root, expected_metadata_hash="wrong")
        with self.assertRaises(ValueError):
            hf_linear_workload(inv, "absent", 16)

    def test_sharded_and_truncated(self):
        _write_shard(self.root / "second.safetensors", "out.weight")
        index = self.root / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"proj.weight": "model.safetensors",
                                                     "out.weight": "second.safetensors"}}))
        self.assertEqual(inspect_hf_snapshot(self.root)["elements"], 4096)
        index.write_text(json.dumps({"weight_map": {"wrong": "second.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "weight_map"):
            inspect_hf_snapshot(self.root)
        (self.root / "second.safetensors").write_bytes(bytes(3))
        with self.assertRaisesRegex(ValueError, "header length"):
            inspect_hf_snapshot(self.root)

    def test_offline_inspector_cross_check(self):
        inspector = self.root / "inspector.py"
        inspector.write_text('import sys, json, pathlib\n'
                             'pathlib.Path(sys.argv[4]).write_text(json.dumps(dict(total_params=2048, '
                             'dtype_params={"BF16":2048}, config={"model_type":"test"})))')
        result = inspect_hf_snapshot(self.root, hf_inspect=inspector)
        self.assertEqual(result["hf_inspect"]["script_sha256"], sha256_bytes(inspector.read_bytes()))
        inspector.write_text(inspector.read_text().replace("total_params=2048", "total_params=1"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            inspect_hf_snapshot(self.root, hf_inspect=inspector)

    def _verify_prediction(self):
        result = json.loads((self.out / "prediction.json").read_text())
        self.assertEqual(result["result_verdict"], "COMPLETE")
        self.assertEqual(len(result["gate_results"]), 4)
        self.assertTrue(all(g["passed"] for g in result["gate_results"]))
        prediction = self.out / "prediction"
        manifest = json.loads((prediction / "run_manifest.json").read_text())
        for name, checksum in manifest["artifact_sha256"].items():
            self.assertEqual(sha256_bytes((prediction / name).read_bytes()), checksum)
        self.assertEqual((prediction / "analysis.html").read_bytes(), (self.out / "prediction_analysis.html").read_bytes())

    def test_hf_prediction_gates(self):
        flags = ("--lower", "--predict", "--weight", "proj.weight", "--tokens", "16")
        self.assertEqual(self._cli("hf", self.root, *flags), 0)
        self._verify_prediction()
        _write_shard(self.root / "model.safetensors", "proj.weight", k=3)
        self.assertEqual(self._cli("hf", self.root, *flags), 1)
        self.assertIn("INVALID", (self.out / "prediction.json").read_text())
        self.assertEqual(self._cli("hf", self.root, "--predict"), 2)

    def test_main_cli_hf_five_replays(self):
        hashes = []
        for iteration in range(5):
            out = self.root / f"replay_{iteration}"
            completed = subprocess.run(
                [sys.executable, "-m", "perf_agent", "ingest-model", "--format", "hf", "--input", str(self.root),
                 "--out-dir", str(out), "--lower", "--predict", "--weight", "proj.weight", "--tokens", "16"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(completed.stdout)["prediction_verdict"], "COMPLETE")
            manifest = json.loads((out / "prediction" / "run_manifest.json").read_text())
            hashes.append(manifest["artifact_sha256"])
        self.assertTrue(all(digest == hashes[0] for digest in hashes))

    def _onnx(self, rows):
        helper = onnx.helper
        shape = [rows, 32]
        x, y = [helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT16, shape) for n in ("x", "y")]
        weights = [helper.make_tensor(n, onnx.TensorProto.FLOAT16, [32, 32], [0] * 1024) for n in ("u", "v")]
        nodes = [helper.make_node("MatMul", ["x", "u"], ["z"]), helper.make_node("MatMul", ["z", "v"], ["y"])]
        graph = helper.make_graph(nodes, "pair", [x], [y], weights)
        path = self.root / "model.onnx"
        onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
        return path

    @unittest.skipUnless(onnx, "Optional onnx dependency")
    def test_onnx_graph_lowering_and_prediction(self):
        path = self._onnx(16)
        inv = inspect_onnx(path)
        self.assertEqual(inv["tensors"]["z"]["shape"], [16, 32])
        self.assertEqual(inv["config_hash"], sha256_bytes(path.read_bytes()))
        self.assertEqual(inv["elements"], 2048)
        workload = onnx_linear_workload(inv)
        self.assertEqual(workload.edges[0].logical_bytes, 1024)
        self.assertEqual(self._cli("onnx", path, "--lower", "--predict"), 0)
        self.assertEqual((self.out / "workload_ir.json").read_text(), canonical_json(workload))
        self._verify_prediction()

    @unittest.skipUnless(onnx, "Optional onnx dependency")
    def test_symbolic_metadata_does_not_produce_false_predictions(self):
        path = self._onnx("S")
        inv = inspect_onnx(path)
        self.assertEqual(inv["tensors"]["x"]["shape"], ["S", 32])
        with self.assertRaisesRegex(ValueError, "static"):
            onnx_linear_workload(inv)
        self.assertEqual(self._cli("onnx", path, "--lower"), 2)
        self.assertFalse((self.out / "prediction").exists())

    @unittest.skipUnless(onnx, "Optional onnx dependency")
    def test_symbolic_dim_binding_and_pointwise_nodes(self):
        helper = onnx.helper
        x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, ["S", 32])
        y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT16, ["S", 32])
        weight = helper.make_tensor("w", onnx.TensorProto.FLOAT16, [32, 32], [0] * 1024)
        nodes = [helper.make_node("MatMul", ["x", "w"], ["z"]),
                 helper.make_node("Sigmoid", ["z"], ["g"]),
                 helper.make_node("Mul", ["g", "z"], ["y"])]
        path = self.root / "symbolic.onnx"
        graph = helper.make_graph(nodes, "swiglu_part", [x], [y], [weight])
        onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
        inventory = inspect_onnx(path)
        with self.assertRaisesRegex(ValueError, "bound"):
            onnx_linear_workload(inventory)
        workload = onnx_linear_workload(inventory, {"S": 8})
        self.assertEqual([op.op_type for op in workload.operators], ["linear", "sigmoid", "mul"])
        self.assertEqual(workload.seq_len, 8)
        self.assertEqual(len(workload.edges), 3)
        self.assertEqual(self._cli("onnx", path, "--lower", "--dim", "S=8"), 0)

    def test_hf_swiglu_mlp_lowering(self):
        prefix = "model.layers.0.mlp"
        metadata = {
            f"{prefix}.gate_proj.weight": {"dtype": "BF16", "shape": [4, 8], "elements": 32},
            f"{prefix}.up_proj.weight": {"dtype": "BF16", "shape": [4, 8], "elements": 32},
            f"{prefix}.down_proj.weight": {"dtype": "BF16", "shape": [8, 4], "elements": 32},
        }
        inventory = {"format": "hf", "weights": metadata, "config": {"hidden_size": 8, "intermediate_size": 4},
                     "metadata_hash": "abc", "config_hash": "def"}
        workload = hf_mlp_workload(inventory, prefix, 2)
        self.assertEqual([op.op_type for op in workload.operators], ["linear", "linear", "swiglu", "linear"])
        self.assertEqual(workload.parsed_total_params(), 96)
        self.assertEqual(len(workload.edges), 3)
