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
from perf_agent.adapters.compiler_descriptor import _layout, _writes, import_descriptors
from perf_agent.ir.base import HW_CFG_PINNED_COMMIT_SHA, canonical_json, sha256_bytes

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
HW_CFG = Path(os.environ.get("PERF_AGENT_HW_CFG_DIR", Path(__file__).resolve().parents[2] / "hw_cfg_gerrit_work"))


def _xor(payload, index, mask):
    result = bytearray(payload)
    result[index] ^= mask
    return bytes(result)


def _import(payload, **options):
    return import_descriptors(payload, hw_cfg_dir=HW_CFG, hw_cfg_commit=HW_CFG_PINNED_COMMIT_SHA, **options)


class TestCommandStream(unittest.TestCase):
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
class TestCompilerDescriptorIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = _import(GEMM_L1)

    def _rewrite(self, updates):
        data = bytearray(GEMM_L1)
        for descriptor, name, value in updates:
            spec = self.plan["pipeline"]["descriptors"][descriptor]["fields"][name]
            pos = spec["stream_word_offset"]
            mask = ((1 << spec["width"]) - 1) << spec["lsb"]
            word = int.from_bytes(data[pos:pos+4], "little")
            data[pos:pos+4] = ((word & ~mask) | (value << spec["lsb"])).to_bytes(4, "little")
        return bytes(data)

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
