"""Pinned HSU binary regression. Integration cases use a read-only hardware checkout."""

import argparse
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from perf_agent import compiler_cli
from perf_agent.adapters.compiler_descriptor import (
    _layout,
    _writes,
    import_descriptors,
    import_graph_descriptors,
)
from perf_agent.ir.base import HW_CFG_PINNED_COMMIT_SHA, canonical_json, sha256_bytes
from perf_agent.ir.schema_validator import load_ir_schema, validate_against_schema

# Verbatim host-generated gemm_l1_encode_example output, not an NPU observation.
# Source revisions, build steps and expected register semantics are in docs/compiler_descriptor.md.
GEMM_L1 = bytes.fromhex(
    "03800700000804000a000000000000000380050000080400000000000000000003c00700004804000120000000000000"
    "7b000800004c0400a1000000000080000040000000000000800040000100010002000000000100000040000000400000"
    "000010000000010000000000800040000100010002000000000100000040000000400000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000000000000000000023001000005c0400"
    "000000000000000000000000000000000000000000000000000000000000000040000000000000000380070000080400"
    "0a000000000000000380050000080400000000000000000003c007000048040002200000000000007b000800004c0400"
    "a10000000000810000400000000000008000400001000100020000000001000000400000004000000000110000000100"
    "000000008000400001000100020000000001000000400000004000000000000000000000000000000000000000000000"
    "000000000000000000000000000000000000000000000000000000000000000023001000005c04000000000000000000"
    "000000000000000000000000000000000000000000000000400000000000000003800700000840000a00000000000000"
    "03c007000048400003200000000000007b000800004c400080a2c03f4000000000008000010040000000000000000100"
    "800040000000000000000000000000000000000000000000000000000000000000000000010800000000000000000000"
    "000010000000010000010000000000000000000000400000000000000000000000001100000001000000000000000000"
    "00000000000100006b001000005c400000000000000000000000000a0000000000000000000000000000000000000000"
    "0000803f0000820000000000002000004000400001000100020000008000000000200000002000000020000000000000"
    "00000000020006800000803f00000000000000000000000000000000000000000e00000000000000"
)
GEMM_SHA = "3a30712d04d7eff2afd22f0533e7f5e2407a6823e7af23dd6f7aa35bd77bf631"
# Verbatim gemm_ddr_encode_example output, checked against the pinned compiler source.
GEMM_DDR = (Path(__file__).parent / "fixtures/gemm_ddr_command.bin").read_bytes()
GEMM_DDR_SHA = "2edf1b768be75b1c13feaacccae68a3f1cb91407b9f7a710b8728275160c2f6f"
HW_CFG = Path(os.environ.get("PERF_AGENT_HW_CFG_DIR", Path(__file__).resolve().parents[2] / "hw_cfg_gerrit_work"))


def _xor(payload, index, mask):
    result = bytearray(payload)
    result[index] ^= mask
    return bytes(result)


def _import(payload, **options):
    return import_descriptors(payload, hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA, **options)


def _workload(op_id="op0", m=64, n=64, k=128, *, quant="W16A16", edges=None):
    return {
        "workload_id": "compiler_fixture", "source_id": "test", "config_hash": "fixture",
        "execution_phase": "prefill", "batch_size": 1, "seq_len": m, "kv_len": 0, "chunk_size": m,
        "expected_total_params": k * n,
        "operators": [{"op_id": op_id, "op_type": "linear", "engine_hint": "TAE", "quant_format": quant,
                       "is_mac_op": True, "m_tokens": m, "k_dim": k, "n_dim": n, "vector_elements": 0,
                       "act_bytes_per_elem": 2, "out_bytes_per_elem": 2, "param_count": k * n,
                       "cold_fetch_reason": "none", "vae_operator_mode": 0,
                       "base_addr_act": 0x800000, "base_addr_wgt": 0x810000, "base_addr_out": 0x820000,
                       "inner_dim_bytes_override": None, "uses_tbd_engine": False, "tbd_item_ids": []}],
        "edges": list(edges or []), "moe_spec": None, "ragged_batching_mode": "packed",
        "t_out_tokens": None, "extra_ddr_footprint_bytes": 0, "notes": "compiler descriptor fixture",
    }


class TestCommandStream(unittest.TestCase):
    def test_real_ddr_hsu_writes(self):
        self.assertEqual(len(GEMM_DDR), 1216)
        self.assertEqual(sha256_bytes(GEMM_DDR), GEMM_DDR_SHA)
        writes = _writes(GEMM_DDR)
        self.assertEqual(len(writes), 23)
        self.assertEqual([w["engine_id"] for w in writes if w["start"]], [1, 1, 8, 8, 128, 1])
        self.assertEqual([w["offset"] for w in writes if w["start"]], [32, 184, 488, 720, 936, 1088])

    def test_real_hsu_writes(self):
        self.assertEqual(len(GEMM_L1), 760)
        self.assertEqual(sha256_bytes(GEMM_L1), GEMM_SHA)
        writes = _writes(GEMM_L1)
        self.assertEqual(len(writes), 14)
        self.assertEqual([w["offset"] for w in writes if w["start"]], [184, 416, 632])
        self.assertEqual([w["engine_id"] for w in writes if w["start"]], [8, 8, 128])
        self.assertEqual(sum(8 + w["beats"] * 8 for w in writes), 752)
        self.assertEqual([w["address"] for w in writes[:5]], [0x78, 0x58, 0x7C, 0x80, 0x100])

    def test_malformed_hsu_envelope(self):
        for data, error in (
            (GEMM_L1[:-1], "Truncated command"), (GEMM_L1[:89], "Truncated payload"),
            (GEMM_L1[:-8], "Missing final"), (GEMM_L1 + bytes(8), "Unexpected HSU Wait"),
            (_xor(GEMM_L1, 0, 1), "Unsupported HSU instruction"),
            (_xor(GEMM_L1, 5, 1), "Reserved HSU bits"), (_xor(GEMM_L1, 12, 1), "padding"),
            (_xor(GEMM_L1, 5, 0x10), "pure enable"), (_xor(GEMM_L1, 1, 0x10), "width/alignment"),
            (_xor(GEMM_L1, 752, 0x18), "Unsupported HSU instruction"),
        ):
            with self.subTest(reason=error), self.assertRaisesRegex(ValueError, error):
                _writes(data)

    def test_declared_revision_is_mandatory_and_exact(self):
        with self.assertRaisesRegex(ValueError, "Unsupported hw_cfg revision"):
            import_descriptors(GEMM_L1, hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA[:8])

    def test_cli_failed_input_has_no_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "input.bin"
            path.write_bytes(GEMM_L1)
            parser = argparse.ArgumentParser()
            compiler_cli.register_parser(parser.add_subparsers(dest="command"))
            args = parser.parse_args(["import-descriptors", "--input", str(path), "--out-dir", str(root),
                                      "--hw-cfg-dir", str(HW_CFG), "--hw-cfg-commit", "wrong"])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compiler_cli.run(args), 2)
            self.assertFalse((root / "compiler_mapping_plan.json").exists())
            manifest = json.loads((root / "artifact_manifest.json").read_text())
            self.assertEqual(manifest["result_verdict"], "INVALID")
            self.assertEqual(list(manifest["artifact_sha256"]), ["input_diagnostic.json"])

    @unittest.skipUnless((HW_CFG / ".git").exists(), "Set PERF_AGENT_HW_CFG_DIR to the pinned hw_cfg checkout")
    def test_cli_graph_manifest_writes_aggregate_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stream = root / "stream.bin"
            stream.write_bytes(GEMM_L1)
            graph = root / "graph.json"
            graph.write_text(json.dumps({
                "schema_version": "compiler_graph_manifest.v1", "graph_id": "g0",
                "operators": [{"op_id": "op0", "stream_path": "stream.bin", "stream_sha256": GEMM_SHA}],
                "edges": [],
            }))
            parser = argparse.ArgumentParser()
            compiler_cli.register_parser(parser.add_subparsers(dest="command"))
            args = parser.parse_args(["import-descriptors", "--manifest", str(graph), "--out-dir", str(root),
                                      "--hw-cfg-dir", str(HW_CFG), "--hw-cfg-commit", HW_CFG_PINNED_COMMIT_SHA])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compiler_cli.run(args), 0)
            result = json.loads((root / "compiler_graph_mapping_plan.json").read_text())
            self.assertEqual(result["result_verdict"], "PARTIAL")
            self.assertEqual(result["graph"]["graph_id"], "g0")
            self.assertIsNone(result["graph"]["expected_active_slices"])
            self.assertEqual(result["graph"]["observed_stream_slices"], [0])
            self.assertTrue((root / "artifact_manifest.json").exists())


@unittest.skipUnless((HW_CFG / ".git").exists(), "Set PERF_AGENT_HW_CFG_DIR to the pinned hw_cfg checkout")
class TestCompilerDescriptorIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = _import(GEMM_L1)

    def _rewrite(self, updates):
        return self._rewrite_stream(GEMM_L1, self.plan, updates)

    def _rewrite_stream(self, stream, plan, updates):
        data = bytearray(stream)
        for descriptor, name, value in updates:
            spec = plan["pipeline"]["descriptors"][descriptor]["fields"][name]
            pos = spec["stream_word_offset"]
            mask = ((1 << spec["width"]) - 1) << spec["lsb"]
            word = int.from_bytes(data[pos:pos+4], "little")
            data[pos:pos+4] = ((word & ~mask) | (value << spec["lsb"])).to_bytes(4, "little")
        return bytes(data)

    def _second_l1_stream(self, *, act_base=0x820000, weight_base=0x830000, out_base=0x840000):
        updates = [
            (0, "sc0_src_base", act_base), (1, "sc0_src_base", weight_base),
            (0, "sc0_src_len", 16384), (1, "sc0_src_len", 16384),
            (2, "C", 64), (2, "group_c", 64), (2, "out_src_base", out_base),
            (2, "act_stride_W", 128), (2, "act_stride_N", 8192),
            (2, "wgt_stride_K", 128),
        ]
        for descriptor in (0, 1):
            for side in ("src", "dst"):
                updates.extend([
                    (descriptor, f"sc0_{side}_dimsize0", 64),
                    (descriptor, f"sc0_{side}_stride1", 128),
                    (descriptor, f"sc0_{side}_stride2", 8192),
                    (descriptor, f"sc0_{side}_stride3", 8192),
                ])
        return self._rewrite(updates)

    def _second_ddr_stream(self):
        plan = _import(GEMM_DDR)
        updates = [
            (0, "src_base_addr_l", 0x80020000), (0, "dst_base_addr_l", 0x90820000), (0, "src_length_l", 8192),
            (1, "src_base_addr_l", 0x80030000), (1, "dst_base_addr_l", 0x90830000), (1, "src_length_l", 8192),
            (2, "sc0_src_base", 0x820000), (2, "sc0_src_len", 8192),
            (3, "sc0_src_base", 0x830000), (3, "sc0_src_len", 8192),
            (4, "C", 64), (4, "group_c", 64), (4, "out_src_base", 0x840000),
            (4, "act_stride_W", 128), (4, "act_stride_N", 8192),
            (4, "wgt_stride_K", 128),
            (5, "src_base_addr_l", 0x90840000), (5, "dst_base_addr_l", 0x80040000),
            (5, "src_length_l", 8192), (5, "dst_length_l", 8192),
        ]
        for descriptor in (0, 1):
            for side in ("src", "dst"):
                updates.extend([(descriptor, f"{side}_dimsize_0", 64),
                                (descriptor, f"{side}_stride_1", 128),
                                (descriptor, f"{side}_stride_2", 8192),
                                (descriptor, f"{side}_stride_3", 8192)])
        for descriptor in (2, 3):
            for side in ("src", "dst"):
                updates.append((descriptor, f"sc0_{side}_dimsize0", 64))
                updates.append((descriptor, f"sc0_{side}_stride1", 128))
                updates.append((descriptor, f"sc0_{side}_stride2", 8192))
                updates.append((descriptor, f"sc0_{side}_stride3", 8192))
        return self._rewrite_stream(GEMM_DDR, plan, updates)

    @staticmethod
    def _two_l1_workload():
        workload = _workload()
        second = dict(workload["operators"][0])
        second.update(op_id="op1", k_dim=64, param_count=4096, base_addr_act=0x820000,
                      base_addr_wgt=0x830000, base_addr_out=0x840000)
        workload["operators"] = [workload["operators"][0], second]
        workload["expected_total_params"] = 12288
        workload["edges"] = [{"edge_id": "e0", "src_op": "op0", "dst_op": "op1",
                                 "tensor_id": "hidden", "logical_bytes": 8192,
                                 "residency_state": "resident_l1",
                                 "requires_multi_pass_reduction": False, "reduction_row_bytes": 0}]
        return workload

    def test_real_ddr_pipeline_recovers_ldma_schedule_and_paths(self):
        plan = _import(GEMM_DDR)
        self.assertEqual(plan["result_verdict"], "PARTIAL")
        self.assertEqual(plan["input"]["sha256"], GEMM_DDR_SHA)
        self.assertEqual([d["engine"] for d in plan["pipeline"]["descriptors"]],
                         ["LDMA0", "LDMA0", "MDMA0", "MDMA0", "TAE0", "LDMA0"])
        self.assertEqual([d["fields"]["desc_id"]["value"] for d in plan["pipeline"]["descriptors"]],
                         [0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006])
        self.assertEqual(plan["tile"]["geometry"], {"M": 64, "N": 64, "K": 128, "batch": 1})
        schedule = plan["ddr_schedule"]
        self.assertEqual([t["role"] for t in schedule["transfers"]], ["lhs", "rhs", "out"])
        self.assertEqual([t["direction"] for t in schedule["transfers"]], ["load", "load", "store"])
        self.assertEqual([t["src" if t["direction"] == "load" else "dst"]["encoded_base"]
                          for t in schedule["transfers"]], [0x80000000, 0x80010000, 0x80020000])
        self.assertEqual([e["threshold"] for e in schedule["event_dependencies"]], [1, 2, 2, 1])
        self.assertEqual(schedule["required_zero_counters"], [0, 2, 6])
        self.assertIsNone(schedule["ddr_region_register"]["value"])
        self.assertFalse(schedule["runtime_preconditions_verified"])
        self.assertFalse(schedule["whole_graph_binding_verified"])

    def test_stream_bound_runtime_context_is_validated_and_kept_as_assertion(self):
        context = {"schema_version": "compiler_context.v1", "stream_sha256": GEMM_DDR_SHA,
                   "desc_ids": [0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006], "op_id": "gemm_0",
                   "slice_id": 0, "core_id": 0, "active_slices": [0],
                   "tile_geometry": {"M": 64, "N": 64, "K": 128, "batch": 1},
                   "ldma_ddr_region_addr": 0, "initial_esu_counters": {"0": 0, "2": 0, "6": 0},
                   "exclusive_esu_counters": [0, 2, 6], "runtime_trace_sha256": "a" * 64,
                   "whole_graph": False}
        plan = _import(GEMM_DDR, context_json=json.dumps(context).encode())
        self.assertEqual(plan["ddr_schedule"]["transfers"][0]["src"]["physical_base"], 0x80000000)
        self.assertEqual(plan["ddr_schedule"]["runtime_trace_sha256"], "a" * 64)
        self.assertFalse(plan["ddr_schedule"]["runtime_preconditions_verified"])
        self.assertTrue(plan["ddr_schedule"]["runtime_preconditions_declared"])
        self.assertFalse(plan["ddr_schedule"]["whole_graph_binding_verified"])
        self.assertFalse(plan["ddr_schedule"]["whole_graph_binding_declared"])
        context["stream_sha256"] = GEMM_SHA
        with self.assertRaisesRegex(ValueError, "another stream"):
            _import(GEMM_DDR, context_json=json.dumps(context).encode())
        context["stream_sha256"] = GEMM_DDR_SHA
        context["active_slices"] = [0, 1, 2, 3]
        with self.assertRaisesRegex(ValueError, "active-slice"):
            _import(GEMM_DDR, context_json=json.dumps(context).encode())

    def test_l1_context_is_checked_against_descriptors(self):
        context = {"schema_version": "compiler_context.v1", "stream_sha256": GEMM_SHA,
                   "desc_ids": [0x2001, 0x2002, 0x2003], "op_id": "gemm_0",
                   "slice_id": 0, "core_id": 0, "active_slices": [0],
                   "tile_geometry": {"M": 64, "N": 64, "K": 128, "batch": 1},
                   "ldma_ddr_region_addr": 0, "initial_esu_counters": {"6": 0},
                   "exclusive_esu_counters": [6], "runtime_trace_sha256": "b" * 64,
                   "whole_graph": True}
        raw = json.dumps(context).encode()
        plan = _import(GEMM_L1, context_json=raw)
        self.assertEqual(plan["context_sha256"], sha256_bytes(raw))
        self.assertFalse(plan["context_binding_verified"])
        for key, value, error in (("desc_ids", [1, 2, 3], "descriptor IDs"), ("core_id", 3, "locality"),
                                  ("initial_esu_counters", {"6": 1}, "declare zero"),
                                  ("exclusive_esu_counters", [2], "exclusive use"),
                                  ("tile_geometry", dict(context["tile_geometry"], M=32), "geometry")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                _import(GEMM_L1, context_json=json.dumps({**context, key: value}).encode())

    def test_whole_graph_context_flag_remains_unverified(self):
        context = {"schema_version": "compiler_context.v1", "stream_sha256": GEMM_DDR_SHA,
                   "desc_ids": [0x1001, 0x1002, 0x1003, 0x1004, 0x1005, 0x1006], "op_id": "gemm_0",
                   "slice_id": 0, "core_id": 0, "active_slices": [0],
                   "tile_geometry": {"M": 64, "N": 64, "K": 128, "batch": 1},
                   "ldma_ddr_region_addr": 0, "initial_esu_counters": {"0": 0, "2": 0, "6": 0},
                   "exclusive_esu_counters": [0, 2, 6], "runtime_trace_sha256": "b" * 64,
                   "whole_graph": True}
        plan = _import(GEMM_DDR, context_json=json.dumps(context).encode())
        schedule = plan["ddr_schedule"]
        self.assertTrue(schedule["whole_graph_binding_declared"])
        self.assertFalse(schedule["whole_graph_binding_verified"])
        self.assertFalse(schedule["runtime_preconditions_verified"])
        self.assertEqual(plan["result_verdict"], "PARTIAL")

    def test_graph_manifest_aggregates_multiple_streams_but_stays_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "first.bin").write_bytes(GEMM_L1)
            (root / "second.bin").write_bytes(GEMM_DDR)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "block_0",
                        "expected_active_slices": [0, 1, 2, 3], "graph_complete": True,
                        "operators": [
                            {"op_id": "linear_a", "stream_path": "first.bin", "stream_sha256": GEMM_SHA},
                            {"op_id": "linear_b", "stream_path": "second.bin", "stream_sha256": GEMM_DDR_SHA}],
                        "edges": [{"producer": "linear_a", "consumer": "linear_b", "tensor_id": "hidden"}]}
            plan = import_graph_descriptors(json.dumps(manifest).encode(), manifest_dir=root,
                                            hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA)
            self.assertEqual(plan["result_verdict"], "PARTIAL")
            self.assertEqual(plan["graph"]["operator_ids"], ["linear_a", "linear_b"])
            self.assertEqual(plan["graph"]["expected_active_slices"], [0, 1, 2, 3])
            self.assertTrue(plan["graph"]["graph_complete_declared"])
            self.assertFalse(plan["graph"]["graph_complete_verified"])
            self.assertEqual(plan["coverage"]["operator_count"], 2)
            self.assertEqual(plan["coverage"]["edge_count"], 1)
            self.assertTrue(plan["coverage"]["all_stream_hashes_verified"])
            self.assertTrue(plan["coverage"]["all_operator_streams_decoded"])
            self.assertFalse(plan["coverage"]["mapping_ir_verified"])
            self.assertIsNone(plan["operators"][0]["mapping_ir"])
            manifest["edges"].append({"producer": "linear_b", "consumer": "linear_a"})
            with self.assertRaisesRegex(ValueError, "dependency cycle"):
                import_graph_descriptors(json.dumps(manifest).encode(), manifest_dir=root,
                                         hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA)

    def test_graph_manifest_binds_explicit_workload_and_exports_schema_valid_mapping_ir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stream.bin").write_bytes(GEMM_L1)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "bound",
                        "expected_active_slices": [0],
                        "operators": [{"op_id": "op0", "stream_path": "stream.bin", "stream_sha256": GEMM_SHA}],
                        "edges": []}
            workload = _workload()
            (root / "workload.json").write_text(json.dumps(workload))
            args = {"manifest_dir": root, "hw_cfg_dir": HW_CFG, "hw_cfg_commit": HW_CFG_PINNED_COMMIT_SHA,
                    "workload_json": (root / "workload.json").read_bytes()}
            plan = import_graph_descriptors(json.dumps(manifest).encode(), **args)
            self.assertEqual(plan["result_verdict"], "PARTIAL")
            self.assertTrue(plan["workload_binding"]["verified"])
            self.assertEqual(plan["workload_binding"]["operator_coverage"], 1)
            self.assertTrue(plan["coverage"]["mapping_ir_generated"])
            self.assertTrue(plan["coverage"]["mapping_ir_schema_validated"])
            self.assertFalse(plan["coverage"]["mapping_ir_verified"])
            mapping_ir = plan["mapping_ir"]
            self.assertEqual(mapping_ir["operator_mappings"][0]["op_id"], "op0")
            self.assertEqual(mapping_ir["operator_mappings"][0]["s_tile"], 64)
            self.assertEqual(mapping_ir["operator_mappings"][0]["k_tile"], 128)
            self.assertEqual(validate_against_schema(mapping_ir, load_ir_schema("mapping_ir")), [])
            self.assertIn("slice-0 tile", plan["missing_for_complete_mapping_ir"][0])

            parser = argparse.ArgumentParser()
            compiler_cli.register_parser(parser.add_subparsers(dest="command"))
            cli_args = parser.parse_args(["import-descriptors", "--manifest", str(root / "graph.json"),
                                          "--workload", str(root / "workload.json"), "--out-dir", str(root / "out"),
                                          "--hw-cfg-dir", str(HW_CFG), "--hw-cfg-commit", HW_CFG_PINNED_COMMIT_SHA])
            (root / "graph.json").write_text(json.dumps(manifest))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compiler_cli.run(cli_args), 0)
            exported = json.loads((root / "out/compiler_graph_mapping_plan.json").read_text())
            self.assertIsNotNone(exported["mapping_ir"])
            self.assertEqual(json.loads((root / "out/mapping_ir.json").read_text()), exported["mapping_ir"])
            self.assertEqual(json.loads((root / "out/workload_ir.json").read_text()), exported["workload_ir"])
            artifact_manifest = json.loads((root / "out/artifact_manifest.json").read_text())
            self.assertEqual(artifact_manifest["result_verdict"], "PARTIAL")
            for name in ("compiler_graph_mapping_plan.json", "mapping_ir.json", "workload_ir.json"):
                self.assertEqual(artifact_manifest["artifact_sha256"][name],
                                 sha256_bytes((root / "out" / name).read_bytes()))

    def test_graph_workload_binding_rejects_shape_semantics_edges_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stream.bin").write_bytes(GEMM_L1)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "bound",
                        "operators": [{"op_id": "op0", "stream_path": "stream.bin", "stream_sha256": GEMM_SHA}],
                        "edges": []}

            def run(workload, graph=manifest):
                return import_graph_descriptors(json.dumps(graph).encode(), manifest_dir=root,
                                                hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA,
                                                workload_json=json.dumps(workload).encode())

            changed = _workload(m=32)
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                run(changed)
            changed = _workload(quant="W4A16_RAW")
            with self.assertRaisesRegex(ValueError, "Unsupported workload semantics"):
                run(changed)
            changed = _workload()
            changed["operators"][0]["op_type"] = "attention"
            with self.assertRaisesRegex(ValueError, "Unsupported workload semantics"):
                run(changed)
            changed = _workload(op_id="other")
            with self.assertRaisesRegex(ValueError, "operator IDs"):
                run(changed)
            changed = _workload()
            edge = {"edge_id": "e", "src_op": "missing", "dst_op": "op0", "tensor_id": "t",
                    "logical_bytes": 0, "residency_state": "resident_l1",
                    "requires_multi_pass_reduction": False, "reduction_row_bytes": 0}
            changed["edges"] = [edge]
            with self.assertRaisesRegex(ValueError, "outside the bound graph"):
                run(changed)
            changed = _workload()
            changed["edges"] = [{**edge, "src_op": "op0"}]
            graph = {**manifest, "edges": [{"producer": "op0", "consumer": "op0", "tensor_id": "other"}]}
            with self.assertRaisesRegex(ValueError, "self-reference"):
                run(changed, graph)

    def test_graph_mapping_does_not_claim_four_slice_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stream.bin").write_bytes(GEMM_L1)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "four",
                        "expected_active_slices": [0, 1, 2, 3],
                        "operators": [{"op_id": "op0", "stream_path": "stream.bin", "stream_sha256": GEMM_SHA}],
                        "edges": []}
            with self.assertRaisesRegex(ValueError, "only the encoded slice 0"):
                import_graph_descriptors(json.dumps(manifest).encode(), manifest_dir=root,
                                         hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA,
                                         workload_json=json.dumps(_workload()).encode())

    def test_graph_mapping_binds_two_l1_streams_with_real_edge_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            second = self._second_l1_stream()
            (root / "first.bin").write_bytes(GEMM_L1)
            (root / "second.bin").write_bytes(second)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "chain",
                        "expected_active_slices": [0],
                        "operators": [
                            {"op_id": "op0", "stream_path": "first.bin", "stream_sha256": GEMM_SHA},
                            {"op_id": "op1", "stream_path": "second.bin",
                             "stream_sha256": sha256_bytes(second)}],
                        "edges": [{"producer": "op0", "consumer": "op1", "tensor_id": "hidden"}]}
            plan = import_graph_descriptors(json.dumps(manifest).encode(), manifest_dir=root,
                                            hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA,
                                            workload_json=json.dumps(self._two_l1_workload()).encode())
            self.assertEqual([m["op_id"] for m in plan["mapping_ir"]["operator_mappings"]], ["op0", "op1"])
            self.assertEqual(plan["mapping_ir"]["operator_mappings"][1]["k_tile"], 64)
            self.assertEqual(plan["workload_binding"]["edge_coverage"], 1)
            self.assertTrue(plan["coverage"]["mapping_ir_generated"])

    def test_graph_mapping_binds_two_ddr_streams_with_materialized_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            second = self._second_ddr_stream()
            (root / "first.bin").write_bytes(GEMM_DDR)
            (root / "second.bin").write_bytes(second)
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "ddr_chain",
                        "expected_active_slices": [0],
                        "operators": [
                            {"op_id": "op0", "stream_path": "first.bin", "stream_sha256": GEMM_DDR_SHA},
                            {"op_id": "op1", "stream_path": "second.bin",
                             "stream_sha256": sha256_bytes(second)}],
                        "edges": [{"producer": "op0", "consumer": "op1", "tensor_id": "hidden"}]}
            workload = self._two_l1_workload()
            workload["operators"][0].update(base_addr_act=0x800000, base_addr_wgt=0x810000, base_addr_out=0x820000)
            workload["operators"][1].update(base_addr_act=0x820000, base_addr_wgt=0x830000, base_addr_out=0x840000)
            workload["edges"][0]["residency_state"] = "materialized_ddr"
            plan = import_graph_descriptors(json.dumps(manifest).encode(), manifest_dir=root,
                                            hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA,
                                            workload_json=json.dumps(workload).encode())
            self.assertEqual(plan["mapping_ir"]["operator_mappings"][1]["k_tile"], 64)
            self.assertTrue(plan["coverage"]["mapping_ir_schema_validated"])

    def test_graph_mapping_rejects_edge_bytes_addresses_order_and_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            second = self._second_l1_stream()
            (root / "first.bin").write_bytes(GEMM_L1)
            (root / "second.bin").write_bytes(second)
            operators = [
                {"op_id": "op0", "stream_path": "first.bin", "stream_sha256": GEMM_SHA},
                {"op_id": "op1", "stream_path": "second.bin", "stream_sha256": sha256_bytes(second)},
            ]
            edge = {"producer": "op0", "consumer": "op1", "tensor_id": "hidden"}
            manifest = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "chain",
                        "expected_active_slices": [0], "operators": operators, "edges": [edge]}

            def run(workload, graph=manifest):
                return import_graph_descriptors(json.dumps(graph).encode(), manifest_dir=root,
                                                hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA,
                                                workload_json=json.dumps(workload).encode())

            changed = self._two_l1_workload()
            changed["edges"][0]["logical_bytes"] = 4096
            with self.assertRaisesRegex(ValueError, "shape/byte mismatch"):
                run(changed)
            changed = self._two_l1_workload()
            changed["operators"][1]["base_addr_act"] = 0x850000
            with self.assertRaisesRegex(ValueError, "buffer addresses"):
                run(changed)
            changed = self._two_l1_workload()
            changed["edges"][0]["requires_multi_pass_reduction"] = True
            with self.assertRaisesRegex(ValueError, "reduction or staging"):
                run(changed)
            changed = self._two_l1_workload()
            changed["edges"][0]["residency_state"] = "materialized_ddr"
            with self.assertRaisesRegex(ValueError, "resident_l1"):
                run(changed)
            changed = self._two_l1_workload()
            changed["edges"][0]["tensor_id"] = "other"
            with self.assertRaisesRegex(ValueError, "exactly match"):
                run(changed)
            changed = self._two_l1_workload()
            changed["operators"] = list(reversed(changed["operators"]))
            reversed_graph = {**manifest, "operators": list(reversed(operators))}
            with self.assertRaisesRegex(ValueError, "topological order"):
                run(changed, reversed_graph)
            changed = self._two_l1_workload()
            changed["operators"][1]["param_count"] = 4095
            with self.assertRaisesRegex(ValueError, "param_count"):
                run(changed)
            changed = self._two_l1_workload()
            changed["expected_total_params"] = 1
            with self.assertRaisesRegex(ValueError, "expected_total_params"):
                run(changed)
            changed = self._two_l1_workload()
            duplicate = {"producer": "op0", "consumer": "op1", "tensor_id": "other"}
            duplicate_graph = {**manifest, "edges": [edge, duplicate]}
            changed["edges"].append({**changed["edges"][0], "edge_id": "e1", "tensor_id": "other"})
            with self.assertRaisesRegex(ValueError, "multiple inputs"):
                run(changed, duplicate_graph)

    def test_graph_manifest_rejects_hash_path_id_and_edge_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "stream.bin").write_bytes(GEMM_L1)
            base = {"schema_version": "compiler_graph_manifest.v1", "graph_id": "g",
                    "operators": [{"op_id": "a", "stream_path": "stream.bin", "stream_sha256": GEMM_SHA}],
                    "edges": []}

            def run(payload):
                return import_graph_descriptors(json.dumps(payload).encode(), manifest_dir=root,
                                                 hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA)

            changed = json.loads(json.dumps(base))
            changed["operators"][0]["stream_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                run(changed)
            changed = json.loads(json.dumps(base))
            changed["operators"][0]["stream_path"] = "../stream.bin"
            with self.assertRaisesRegex(ValueError, "escapes manifest directory"):
                run(changed)
            changed = json.loads(json.dumps(base))
            changed["operators"].append(dict(changed["operators"][0]))
            with self.assertRaisesRegex(ValueError, "duplicate or invalid op_id"):
                run(changed)
            changed = json.loads(json.dumps(base))
            changed["edges"] = [{"producer": "a", "consumer": "missing"}]
            with self.assertRaisesRegex(ValueError, "unknown operator"):
                run(changed)

    def test_ddr_descriptor_and_pipeline_semantics_are_checked(self):
        plan = _import(GEMM_DDR)
        first = plan["pipeline"]["descriptors"][2]
        pos = first["fields"]["setevtcnt_en"]["stream_word_offset"]
        data = bytearray(GEMM_DDR)
        word = int.from_bytes(data[pos:pos+4], "little")
        spec = first["fields"]["setevtcnt_en"]
        data[pos:pos+4] = ((word & ~(((1 << spec["width"]) - 1) << spec["lsb"]))
                           | (3 << spec["lsb"])).to_bytes(4, "little")
        with self.assertRaisesRegex(ValueError, "setevtcnt_en"):
            _import(bytes(data))

    def test_recovered_real_tile_and_provenance(self):
        plan = self.plan
        self.assertEqual(plan["result_verdict"], "PARTIAL")
        self.assertIsNone(plan["mapping_ir"])
        self.assertEqual(plan["input"]["sha256"], GEMM_SHA)
        self.assertFalse(plan["provenance"]["hardware_execution_verified"])
        self.assertIsNone(plan["provenance"]["compiler_reference"])
        self.assertEqual(plan["pipeline"]["hsu_wait"], {"offset": 752, "opcode": 14})
        descriptors = plan["pipeline"]["descriptors"]
        self.assertEqual([len(d["fields"]) for d in descriptors], [53, 53, 90])
        self.assertEqual([d["engine"] for d in descriptors], ["MDMA0", "MDMA0", "TAE0"])
        self.assertEqual([d["fields"]["desc_id"]["value"] for d in descriptors], [0x2001, 0x2002, 0x2003])
        self.assertEqual([d["set_id"] for d in descriptors], [0, 0, 0])
        for d in descriptors:
            for f in d["fields"].values():
                offset = f["stream_word_offset"]
                word = int.from_bytes(GEMM_L1[offset:offset+4], "little")
                self.assertEqual((word >> f["lsb"]) & ((1 << f["width"]) - 1), f["value"])
        tile = plan["tile"]
        self.assertEqual(tile["geometry"], {"M": 64, "N": 64, "K": 128, "batch": 1})
        self.assertEqual(tile["useful_macs"], 524288)
        self.assertEqual(tile["precision"], "BF16")
        self.assertFalse(tile["mdma_broadcast"])
        self.assertEqual([d["src"]["base"] for d in tile["transfers"]], [0x800000, 0x810000])
        self.assertEqual([d["dst"]["base"] for d in tile["transfers"]], [0x100000, 0x110000])
        self.assertEqual([d["dst"]["allocation_bytes"] for d in tile["transfers"]], [65536, 65536])
        self.assertEqual([d["dst"]["payload_bytes"] for d in tile["transfers"]], [16384, 16384])
        self.assertEqual(tile["output"]["payload_bytes"], 8192)
        self.assertEqual(tile["output"]["base"], 0x820000)
        self.assertEqual(tile["event_dependency"], {"counter": 6, "threshold": 2, "producer_desc_ids": [8193, 8194],
                                                     "required_initial_value": 0, "initial_value_verified": False,
                                                     "requires_exclusive_counter": True})
        for name, digest in plan["provenance"]["hw_cfg"]["files_sha256"].items():
            self.assertEqual(digest, sha256_bytes((HW_CFG / name).read_bytes()))

    def test_synthetic_changed_shape_address_and_counter_are_inferred(self):
        # Reduce only the lhs row count to 32. Keep the original larger allocations.
        updates = [(2, "W", 32), (2, "act_stride_N", 8192), (2, "odma_w", 32), (2, "waitevtcnt_idx", 4),
                   (0, "setevtcnt_en", 16), (1, "setevtcnt_en", 16), (0, "sc0_src_base", 0x830000)]
        for axis in ("h", "D", "n"):
            updates.append((2, f"odma_stride_{axis}", 4096))
        for side in ("src", "dst"):
            updates.extend([(0, f"sc0_{side}_dimsize1", 32), (0, f"sc0_{side}_stride2", 8192),
                            (0, f"sc0_{side}_stride3", 8192)])
        tile = _import(self._rewrite(updates))["tile"]
        self.assertEqual(tile["geometry"], {"M": 32, "N": 64, "K": 128, "batch": 1})
        self.assertEqual(tile["output"]["payload_bytes"], 4096)
        self.assertEqual(tile["transfers"][0]["src"]["offset_bytes"], 0x30000)
        self.assertEqual(tile["event_dependency"]["counter"], 4)

    def test_changed_git_checkout_and_wrong_compiler_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "hw_cfg"
            subprocess.run(["git", "clone", "--quiet", "--local", str(HW_CFG), str(clone)], check=True)
            (clone / "regs/tae_desc.h").write_text("bad")
            with self.assertRaisesRegex(ValueError, "Modified source regs/tae_desc.h"):
                import_descriptors(GEMM_L1, hw_cfg_dir=clone, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA)
        with self.assertRaisesRegex(ValueError, "Revision mismatch"):
            _import(GEMM_L1, compiler_dir=HW_CFG)

    def test_csv_header_layout_mismatch(self):
        src = {name: (HW_CFG / name).read_bytes() for name in ("regs/tae_desc.h", "regs/spec/tae.csv")}
        header = src["regs/tae_desc.h"]
        src["regs/tae_desc.h"] = header.replace(b"{0x080,  0,  4,", b"{0x080,  2,  4,")
        with self.assertRaisesRegex(ValueError, "CSV/header mismatch"):
            _layout(src, "tae")
        src["regs/spec/tae.csv"] += b"\n"
        with self.assertRaisesRegex(ValueError, "Stale tae header"):
            _layout(src, "tae")

    def test_synthetic_invalid_registers_and_engine_order(self):
        for data, error in (
            (_xor(GEMM_L1, 6, 8), "engine ID"), (_xor(GEMM_L1, 8, 1), "control value"),
            (_xor(GEMM_L1, 25, 2), "control value"), (_xor(GEMM_L1, 53, 32), "changed SET"),
            (_xor(GEMM_L1, 56, 2), "reserved bits"), (_xor(GEMM_L1, 751, 1), "reserved bits"),
            (_xor(GEMM_L1, 637, 16), "missing START"),
            (self._rewrite([(2, "W", 0)]), "Empty GEMM"),
            (self._rewrite([(2, "K", 63)]), "group_k"),
            (self._rewrite([(0, "sc0_dst_dimsize1", 32)]), "dst_dimsize1"),
            (self._rewrite([(2, "act_src_base", 0x100001)]), "Unaligned"),
            (self._rewrite([(2, "out_src_base", 0xC00000)]), "L1 buffer"),
            (self._rewrite([(2, "waitevtcnt_th", 1)]), "Unsupported TAE event threshold"),
            (self._rewrite([(0, "setevtcnt_en", 0)]), "setevtcnt_en"),
            (self._rewrite([(2, "calc_mode", 1)]), "calc_mode"),
            (self._rewrite([(2, "l0_act_pairs_num", 3)]), "outside its L0 partition"),
        ):
            with self.subTest(reason=error), self.assertRaisesRegex(ValueError, error):
                _import(data)

    def test_deterministic_replay(self):
        expected = sha256_bytes(canonical_json(self.plan).encode())
        for _ in range(4):
            self.assertEqual(sha256_bytes(canonical_json(_import(GEMM_L1)).encode()), expected)
