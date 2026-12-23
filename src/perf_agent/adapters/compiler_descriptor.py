"""Read-only importer for the pinned assembler's single-slice L1 BF16 GEMM pipeline."""

from __future__ import annotations

import csv
import io
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from perf_agent.adapters.hw_cfg_adapter import HwCfgAdapterError, parse_hw_cfg_directory
from perf_agent.ir.base import HW_CFG_PINNED_COMMIT_SHA, sha256_bytes

COMPILER_COMMIT = "67197e4125a8fa0e7173502f6d90f235c7ae9150"
_HW_FILES = (
    "hardware_spec.h", "hardware_spec_0x0001_0001.h", "hw_cfg.h", "address_map.h", "hardware/address_map.csv",
    "regs/hsu_cmd.h", "regs/reg_field.h", "regs/mdma_desc.h", "regs/tae_desc.h",
    "regs/spec/mdma.csv", "regs/spec/tae.csv",
)
_COMPILER_FILES = (
    "assembler/include/hsu/hsu_instruction.h", "assembler/tools/stream_view.h",
    "assembler/examples/gemm_l1/gemm_l1_encode_example.cpp",
)
# Checked against regs/hsu_cmd.h before accepting any input. Each payload beat occupies 8 bytes.
_WRITE_LAYOUT = {
    "transfer_op": (1, 2), "wdata_src": (0, 1), "length": (3, 4), "src_index": (7, 5),
    "id_offset_addr": (12, 28), "width": (42, 2), "start": (44, 1), "set": (45, 2), "id": (47, 17),
}
_WAIT = 0x0E


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "--no-replace-objects", "-C", str(root), *args], capture_output=True)
    if result.returncode:
        raise ValueError(f"Cannot verify source checkout {root} ({result.stderr.decode(errors='replace').strip()})")
    return result.stdout


def _verified_sources(root: Path, revision: str, names: tuple[str, ...]) -> dict[str, bytes]:
    head = _git(root, "rev-parse", "HEAD").decode().strip()
    _check(head == revision, f"Revision mismatch at {root}, expected {revision}, found {head}")
    sources = {}
    for name in names:
        data = (root / name).read_bytes()
        _check(data == _git(root, "cat-file", "blob", f"{revision}:{name}"), f"Modified source {name}")
        sources[name] = data
    return sources


def _check_hsu(header: str) -> None:
    prefix = header.partition("} // namespace write")[0]
    fields = {name: (int(shift), int(width)) for name, shift, width in
              re.findall(r"inline constexpr cmd_field (\w+)\{(\d+),\s*(\d+)\}", prefix)}
    _check(fields == _WRITE_LAYOUT, "Unsupported HSU_Write layout")
    for name, expected in (("TRANSFER_OP_WRITE", 1), ("WDATA_SRC_COMMAND_STREAM", 1), ("OPCODE_WAIT", _WAIT)):
        match = re.search(rf"\b{name}\s*=\s*(\w+);", header)
        _check(match is not None and int(match[1], 0) == expected, f"Unsupported HSU {name}")


@dataclass(frozen=True)
class _Layout:
    begin: int
    end: int
    fields: dict[str, dict[str, Any]]
    masks: dict[int, int]


def _layout(sources: dict[str, bytes], engine: str) -> _Layout:
    """Cross-check all generated scalar fields with the corresponding CSV bit ranges."""
    header = sources[f"regs/{engine}_desc.h"].decode()
    snapshot = sources[f"regs/spec/{engine}.csv"]
    _check(f"// SHA-256: {sha256_bytes(snapshot)}" in header, f"Stale {engine} header")
    bounds = {k: int(v, 0) for k, v in re.findall(r"\b(DESC_BEGIN|DESC_END)\s*=\s*(0x\w+);", header)}
    begin, end = bounds["DESC_BEGIN"], bounds["DESC_END"]
    generated = {}
    pattern = (r'inline constexpr field (\w+)\s*\{(0x\w+),\s*(\d+),\s*(\d+),\s*(0x\w+),\s*(\d+),\s*"\1"\}')
    for name, *spec in re.findall(pattern, header):
        generated[name] = tuple(int(v, 0) for v in spec)
    fields = {}
    masks = dict.fromkeys(range(begin, end, 4), 0)
    for row in csv.DictReader(io.StringIO(snapshot.decode())):
        raw = row["name"]
        if row["class"] != "set" or raw == "reserved" or raw.endswith("_reserved"):
            continue
        name = re.sub(r"^reg_(?:mdma0_|tae_)?", "", raw)
        address, width = int(row["address"], 0), int(row["width"])
        bits = [int(x) for x in row["bits"].strip("[]").split(":")]
        lsb, align = bits[-1], int(row["align"])
        spec = (address, lsb, width, int(row["default"], 0), align)
        _check(generated.pop(name, None) == spec and bits[0] - lsb + 1 == width,
               f"{engine} CSV/header mismatch for {name}")
        mask = ((1 << width) - 1) << lsb
        _check(address in masks and not masks[address] & mask, f"Invalid register layout {raw}")
        masks[address] |= mask
        fields[name] = {"address": address, "lsb": lsb, "width": width, "align": align, "source": row["source"]}
    _check(not generated and bool(fields), f"Incomplete {engine} register layout")
    return _Layout(begin, end, fields, masks)


def _writes(data: bytes) -> list[dict[str, Any]]:
    """Read every command byte, rejecting instructions outside this linear HSU subset."""
    writes = []
    offset = 0
    while offset < len(data):
        at = offset
        _check(at + 8 <= len(data), f"Truncated command at byte {at}")
        word = int.from_bytes(data[at:at+8], "little")
        offset += 8
        if word == _WAIT:
            _check(offset == len(data) and bool(writes), f"Unexpected HSU Wait at byte {at}")
            return writes
        f = {k: (word >> shift) & ((1 << size) - 1) for k, (shift, size) in _WRITE_LAYOUT.items()}
        _check(f["transfer_op"] == 1 and f["wdata_src"] == 1, f"Unsupported HSU instruction at byte {at}")
        _check((word >> 40) & 3 == 0 and f["src_index"] == 0, f"Reserved HSU bits at byte {at}")
        beats, width, addr = f["length"] + 1, 1 << f["width"], f["id_offset_addr"]
        _check(width in (4, 8) and addr % width == 0, f"Unsupported width/alignment at byte {at}")
        _check(not (f["start"] and beats == 1), f"Unsupported pure enable at byte {at}")
        _check(offset + beats * 8 <= len(data), f"Truncated payload at byte {offset}")
        for _ in range(beats):
            _check(not any(data[offset+width:offset+8]), f"Nonzero payload padding at byte {offset+width}")
            offset += 8
        writes.append({"offset": at, "word": f"0x{word:016x}", "engine_id": f["id"], "wire_set": f["set"],
                       "address": addr, "beats": beats, "width_bytes": width, "start": bool(f["start"])})
    raise ValueError("Missing final HSU Wait")


def _descriptor(data: bytes, writes: list[dict[str, Any]], engine: str, layout: _Layout) -> dict[str, Any]:
    controls = [0x078, 0x058] if engine == "mdma" else [0x078]
    _check(len(writes) > len(controls), f"Incomplete {engine} descriptor")
    wire_set = writes[len(controls)]["wire_set"]
    _check(wire_set in (2, 3), f"Invalid {engine} descriptor SET")
    for write, address in zip(writes[:len(controls)], controls, strict=True):
        _check(write["wire_set"] == 0 and write["address"] == address and write["width_bytes"] == 4
               and write["beats"] == 1, f"Unsupported {engine} control write at byte {write['offset']}")
        pos = write["offset"] + 8
        value = int.from_bytes(data[pos:pos+4], "little")
        expected = wire_set | (wire_set << 2) if address == 0x078 else 0
        _check(value == expected, f"Unsupported {engine} control value at 0x{address:03x}")
        write["control_value"] = value
    # Each register has its own source offset even when the beat carries two registers.
    offsets = {}
    address = layout.begin
    for write in writes[len(controls):]:
        _check(write["wire_set"] == wire_set and write["address"] == address,
               f"Noncontiguous {engine} descriptor or changed SET at byte {write['offset']}")
        for beat in range(write["beats"]):
            for byte in range(0, write["width_bytes"], 4):
                offsets[address] = write["offset"] + 8 + beat * 8 + byte
                address += 4
    _check(address == layout.end, f"Incomplete or oversized {engine} descriptor")
    words = {addr: int.from_bytes(data[pos:pos+4], "little") for addr, pos in offsets.items()}
    for addr, value in words.items():
        _check(not value & ~layout.masks[addr], f"Nonzero reserved bits in {engine} at 0x{addr:03x}")
    decoded = {}
    for name, spec in layout.fields.items():
        addr = spec["address"]
        value = (words[addr] >> spec["lsb"]) & ((1 << spec["width"]) - 1)
        _check(value % spec["align"] == 0, f"Unaligned {engine}.{name}")
        decoded[name] = {**spec, "stream_word_offset": offsets[addr], "value": value}
    return {"engine": engine.upper() + "0", "set_id": wire_set - 2, "fields": decoded, "writes": writes}


def _decode(data: bytes, layouts: dict[str, _Layout], ids: dict[str, int]) -> list[dict[str, Any]]:
    sequence = [("mdma", ids["kEngDma0"]), ("mdma", ids["kEngDma0"]), ("tae", ids["kEngTae0"])]
    group = []
    decoded = []
    for write in _writes(data):
        _check(len(decoded) < len(sequence), "Extra descriptor in HSU stream")
        engine, expected_id = sequence[len(decoded)]
        _check(write["engine_id"] == expected_id, f"Unsupported engine ID/order at byte {write['offset']}")
        group.append(write)
        if write["start"]:
            decoded.append(_descriptor(data, group, engine, layouts[engine]))
            group = []
    _check(not group and len(decoded) == len(sequence), "Incomplete pipeline or missing START")
    return decoded


def _require_values(engine: str, fields: dict[str, int], expected: dict[str, int], dynamic: set[str]) -> None:
    """Require unmodelled modes to be disabled, including the unused second DMA subchannel."""
    for name, value in fields.items():
        if name not in dynamic:
            want = expected.get(name, 0)
            _check(value == want, f"Unsupported {engine}.{name}, expected {want}, got {value}")


def _buffer(base: int, length: int, size: int, space: str, memory: dict[str, Any]) -> dict[str, Any]:
    prefix = space.lower()
    origin = memory["l0_base_addr"][0] if space == "L0" else memory["l1_base_addr"]
    offset = base - origin
    alignment = memory[f"{prefix}_alignment_size_bytes"]
    _check(offset >= 0 and size <= length and offset + length <= memory[f"{prefix}_size_bytes"],
           f"{space} buffer out of range, too short or wrapping at 0x{base:x}")
    _check(offset % alignment == 0 and length % alignment == 0, f"Unaligned {space} allocation")
    return {"space": space, "base": base, "offset_bytes": offset, "allocation_bytes": length,
            "payload_bytes": size}


def _recover_tile(descriptors: list[dict[str, Any]], memory: dict[str, Any]) -> dict[str, Any]:
    lhs, rhs, tae = [{key: spec["value"] for key, spec in desc["fields"].items()} for desc in descriptors]
    m, n, k = tae["W"], tae["K"], tae["C"]
    _check(min(m, n, k) > 0, "Empty GEMM tile")
    out_bytes = m * n * 2
    counter = tae["waitevtcnt_idx"]
    threshold = tae["waitevtcnt_th"]
    _require_values("TAE0", tae, {
        "act_preci": 10, "wgt_preci": 10, "output_preci": 10, "act_blk_size": 15, "wgt_blk_size": 15,
        "N": 1, "groups": 1, "group_c": k, "group_k": n,
        "act_stride_W": k * 2, "act_stride_N": m * k * 2, "wgt_stride_K": k * 2,
        "output_cast_scale": 0x3F800000, "dequant_scale": 0x3F800000,
        "odma_c": n, "odma_w": m, "odma_h": 1, "odma_n": 1,
        "odma_stride_c": 2, "odma_stride_w": n * 2, "odma_stride_h": out_bytes,
        "odma_stride_D": out_bytes, "odma_stride_n": out_bytes, "waitevtcnt_en": 1,
    }, {"desc_id", "W", "K", "C", "act_src_base", "act_src_len", "wgt_src_base", "wgt_src_len",
        "out_src_base", "out_src_len", "l0_act_pairs_num", "l0_vae_pairs_num", "l0_scale_act_num",
        "waitevtcnt_idx", "waitevtcnt_th"})
    _check(threshold == 2, "Unsupported TAE event threshold, expected two DMA completions")
    act_pairs, vae_pairs = tae["l0_act_pairs_num"], tae["l0_vae_pairs_num"]
    _check(act_pairs > 0 and act_pairs + vae_pairs <= 7 and 1 <= tae["l0_scale_act_num"] <= 7,
           "Unsupported L0 pair/scale partition")
    pair_size = memory["l0_alignment_size_bytes"]
    boundary = pair_size * act_pairs
    limit = memory["l0_size_bytes"] - pair_size * vae_pairs
    transfers = []
    for role, count, dma, key, low, high in (("lhs", m, lhs, "act", 0, boundary),
                                              ("rhs", n, rhs, "wgt", boundary, limit)):
        size = k * count * 2
        expected = {"sc0_en": 1, "sc0_data_preci": 10, "setevtcnt_en": 1 << counter,
                    "sc0_dst_base": tae[f"{key}_src_base"], "sc0_dst_len": tae[f"{key}_src_len"]}
        for side in ("src", "dst"):
            for i, (dim, stride) in enumerate(((k, 2), (count, k * 2), (1, size), (1, size))):
                expected[f"sc0_{side}_dimsize{i}"] = dim
                expected[f"sc0_{side}_stride{i}"] = stride
        _require_values(f"MDMA0({role})", dma, expected, {"desc_id", "sc0_src_base", "sc0_src_len"})
        src = _buffer(dma["sc0_src_base"], dma["sc0_src_len"], size, "L1", memory)
        dst = _buffer(dma["sc0_dst_base"], dma["sc0_dst_len"], size, "L0", memory)
        _check(low <= dst["offset_bytes"] and dst["offset_bytes"] + dst["allocation_bytes"] <= high,
               f"{role} outside its L0 partition")
        transfers.append({"role": role, "desc_id": dma["desc_id"], "shape": [count, k], "src": src, "dst": dst})
    output = _buffer(tae["out_src_base"], tae["out_src_len"], out_bytes, "L1", memory)
    return {
        "operator": "MatMul", "desc_id": tae["desc_id"], "precision": "BF16", "transpose_rhs": True,
        "geometry": {"M": m, "N": n, "K": k, "batch": 1}, "useful_macs": m * n * k,
        "slice": 0, "mdma_broadcast": False, "mdma_bwp_en": False, "transfers": transfers,
        "output": {"shape": [m, n], **output},
        "l0_partition": {"act_pairs": act_pairs, "vae_pairs": vae_pairs, "scale_act_banks": tae["l0_scale_act_num"]},
        "event_dependency": {"counter": counter, "threshold": threshold,
                             "producer_desc_ids": [lhs["desc_id"], rhs["desc_id"]],
                             "required_initial_value": 0, "initial_value_verified": False,
                             "requires_exclusive_counter": True},
    }


def _provenance(sources: dict[str, bytes], revision: str) -> dict[str, Any]:
    return {"commit_sha": revision, "files_sha256": {path: sha256_bytes(data) for path, data in sources.items()}}


def import_descriptors(stream: bytes, *, hw_cfg_dir: Path, hw_cfg_commit: str,
                       compiler_dir: Path | None = None) -> dict[str, Any]:
    """Recover a tile, keeping graph-wide and runtime facts absent from the stream explicit."""
    _check(hw_cfg_commit == HW_CFG_PINNED_COMMIT_SHA, f"Unsupported hw_cfg revision {hw_cfg_commit}")
    _check(bool(stream), "Empty HSU command stream")
    sources = _verified_sources(hw_cfg_dir, HW_CFG_PINNED_COMMIT_SHA, _HW_FILES)
    try:
        hw = parse_hw_cfg_directory(hw_cfg_dir, expected_commit_sha=HW_CFG_PINNED_COMMIT_SHA)
    except HwCfgAdapterError as exc:
        raise ValueError(str(exc)) from exc
    _check_hsu(sources["regs/hsu_cmd.h"].decode())
    layouts = {engine: _layout(sources, engine) for engine in ("mdma", "tae")}
    descriptors = _decode(stream, layouts, hw["hsu_enum"])
    tile = _recover_tile(descriptors, hw["memory"])
    compiler = None
    if compiler_dir is not None:
        checked = _verified_sources(compiler_dir, COMPILER_COMMIT, _COMPILER_FILES)
        compiler = _provenance(checked, COMPILER_COMMIT)
    return {
        "schema_version": "compiler_mapping_plan.v1", "result_verdict": "PARTIAL",
        "input": {"sha256": sha256_bytes(stream), "size_bytes": len(stream), "declared_hw_cfg_commit": hw_cfg_commit},
        "provenance": {"hw_cfg": _provenance(sources, hw_cfg_commit), "compiler_reference": compiler,
                       "binary_build_verified": False, "hardware_execution_verified": False},
        "pipeline": {"descriptors": descriptors, "hsu_wait": {"opcode": _WAIT, "offset": len(stream) - 8}},
        "tile": tile, "mapping_ir": None,
        "missing_for_complete_mapping_ir": [
            "Whole-graph op_id bindings and outer M/N/K tiling",
            "Global slice placement and inter-slice scheduling",
            "DDR materialization and L1 refill schedule",
            "Runtime ESU counter initial state and absence of intervening increments",
        ],
        "source_conflicts": [
            "The act_src_base description in regs/spec/tae.csv quotes an older L0 origin. "
            "Address checks use hardware/address_map.csv and hardware_spec_0x0001_0001.h."
        ],
    }
