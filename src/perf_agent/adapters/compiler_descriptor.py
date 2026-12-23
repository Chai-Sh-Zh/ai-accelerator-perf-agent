"""Read-only importer for pinned single-slice BF16 GEMM L1 and DDR pipelines."""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

from perf_agent.adapters.hw_cfg_adapter import HwCfgAdapterError, parse_hw_cfg_directory
from perf_agent.ir.base import (
    HW_CFG_PINNED_COMMIT_SHA,
    EngineType,
    MemorySpace,
    sha256_bytes,
    to_serializable,
)
from perf_agent.ir.mapping import MappingIR, MemoryAccessDescriptor, OperatorMapping, SchedulingConfig
from perf_agent.ir.schema_validator import load_ir_schema, validate_against_schema

COMPILER_COMMIT = "67197e4125a8fa0e7173502f6d90f235c7ae9150"
_HW_FILES = (
    "hardware_spec.h", "hardware_spec_0x0001_0001.h", "hw_cfg.h", "address_map.h", "hardware/address_map.csv",
    "regs/hsu_cmd.h", "regs/reg_field.h", "regs/mdma_desc.h", "regs/tae_desc.h",
    "regs/spec/mdma.csv", "regs/spec/tae.csv",
    "regs/ldma_desc.h", "regs/spec/ldma.csv",
)
_COMPILER_FILES = (
    "assembler/include/hsu/hsu_instruction.h", "assembler/tools/stream_view.h",
    "assembler/examples/gemm_l1/gemm_l1_encode_example.cpp",
    "assembler/examples/gemm_ddr/gemm_ddr_encode_example.cpp",
    "assembler/include/common/memory_base.h", "assembler/include/hsu/ddr_window.h",
    "assembler/src/ldst/ldma_command.h", "assembler/src/ldst/ldma_command.cpp",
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
        name = re.sub(r"^reg_(?:mdma0_|tae_|ldma_)?", "", raw)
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
    writes = _writes(data)
    sequence = ["mdma", "mdma", "tae"]
    if writes[0]["engine_id"] == ids["kEngLdma0"]:
        sequence = ["ldma", "ldma", *sequence, "ldma"]
    engine_ids = {"mdma": ids["kEngDma0"], "tae": ids["kEngTae0"], "ldma": ids["kEngLdma0"]}
    group = []
    decoded = []
    for write in writes:
        _check(len(decoded) < len(sequence), "Extra descriptor in HSU stream")
        engine = sequence[len(decoded)]
        expected_id = engine_ids[engine]
        _check(write["engine_id"] == expected_id, f"Unsupported engine ID/order at byte {write['offset']}")
        group.append(write)
        if write["start"]:
            decoded.append(_descriptor(data, group, engine, layouts[engine]))
            group = []
    _check(not group and len(decoded) == len(sequence), "Incomplete pipeline or missing START")
    desc_ids = [desc["fields"]["desc_id"]["value"] for desc in decoded]
    _check(len(set(desc_ids)) == len(desc_ids), "Duplicate descriptor IDs in pipeline")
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
    is_ddr = len(descriptors) == 6
    values = [{key: spec["value"] for key, spec in desc["fields"].items()} for desc in descriptors]
    lhs, rhs, tae = values[2:5] if is_ddr else values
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
        "setevtcnt_en": tae["setevtcnt_en"] if is_ddr else 0,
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
        if is_ddr:
            expected.update({"waitevtcnt_en": 1, "waitevtcnt_idx": lhs["waitevtcnt_idx"],
                             "waitevtcnt_th": 1 if role == "lhs" else 2})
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


def _check_context(context: dict[str, Any], descriptors: list[dict[str, Any]], tile: dict[str, Any],
                   counters: set[int]) -> None:
    """Reject assertions contradicted by the encoded L1 or DDR pipeline."""
    _check(context["desc_ids"] == [desc["fields"]["desc_id"]["value"] for desc in descriptors],
           "Compiler context descriptor IDs do not match the stream")
    _check(context["slice_id"] == 0 and context["core_id"] == 0,
           "Only slice 0 / core 0 locality is supported by this pipeline")
    _check(context["active_slices"] == [0], "Command stream does not encode the declared active-slice set")
    _check(context["tile_geometry"] == tile["geometry"], "Compiler context geometry disagrees with descriptors")
    _check(all(context["initial_esu_counters"].get(str(counter)) == 0 for counter in counters),
           "Compiler context must declare zero for all required ESU counter initial values")
    _check(counters.issubset(context["exclusive_esu_counters"]),
           "Compiler context must declare exclusive use of all pipeline ESU counters")


def _recover_ddr(descriptors: list[dict[str, Any]], tile: dict[str, Any],
                 sources: dict[str, bytes], memory: dict[str, Any], context: dict[str, Any] | None
                 ) -> dict[str, Any]:
    values = [{key: spec["value"] for key, spec in desc["fields"].items()} for desc in descriptors]
    load_lhs, load_rhs, mdma_lhs, _, tae, store = values
    load_counter = mdma_lhs["waitevtcnt_idx"]
    tae_counter = tae["waitevtcnt_idx"]
    store_counter = store["waitevtcnt_idx"]
    _check(len({load_counter, tae_counter, store_counter}) == 3, "DDR pipeline event counters must be distinct")
    _check(tae["setevtcnt_en"] == 1 << store_counter, "TAE completion does not signal the store counter")
    snapshot = sources["hardware/address_map.csv"]
    _check(f"// SHA-256: {sha256_bytes(snapshot)}" in sources["address_map.h"].decode(),
           "Stale address map header")
    windows = {row["name"]: row for row in csv.DictReader(io.StringIO(snapshot.decode()))
               if row["scope"] == "window"}
    core_base = int(windows["NPU_C0_CORE0"]["start"], 0)
    m, n, k = (tile["geometry"][axis] for axis in ("M", "N", "K"))
    transfers = []
    for role, dims, ldma, l1, is_load in (
        ("lhs", (k, m), load_lhs, tile["transfers"][0]["src"], True),
        ("rhs", (k, n), load_rhs, tile["transfers"][1]["src"], True),
        ("out", (n, m), store, tile["output"], False),
    ):
        size = dims[0] * dims[1] * 2
        expected = {"dtype": 10, "src_is_ddr": int(is_load), "dst_is_ddr": int(not is_load),
                    "esu_enable": 1, "src_dim_shape": 0xE4, "dst_dim_shape": 0xE4,
                    "setevtcnt_en": 1 << load_counter if is_load else 0,
                    "waitevtcnt_en": int(not is_load),
                    "waitevtcnt_idx": 0 if is_load else store_counter,
                    "waitevtcnt_th": 0 if is_load else 1}
        dynamic = {"desc_id"}
        buffers = {}
        for side, is_ddr in (("src", is_load), ("dst", not is_load)):
            for axis, (dim, stride) in enumerate(((dims[0], 2), (dims[1], dims[0] * 2), (1, size), (1, size))):
                expected[f"{side}_dimsize_{axis}"] = dim
                expected[f"{side}_stride_{axis}"] = stride
            base = ldma[f"{side}_base_addr_l"] | (ldma[f"{side}_base_addr_h"] << 32)
            length = ldma[f"{side}_length_l"] | (ldma[f"{side}_length_h"] << 32)
            dynamic.update(f"{side}_{field}_{part}" for field in ("base_addr", "length") for part in ("l", "h"))
            if is_ddr:
                _check(size <= length <= memory["ddr_capacity_gb"] * 1024**3 and base + length <= 1 << 40,
                       f"DDR {role} allocation out of range or too short")
                _check(length % memory["l1_alignment_size_bytes"] == 0, "Unaligned DDR allocation")
                region_value = context["ldma_ddr_region_addr"] if context else None
                physical = (region_value << 8) + base if region_value is not None else None
                if physical is not None:
                    _check(physical + length <= memory["ddr_capacity_gb"] * 1024**3,
                           f"Physical DDR {role} allocation exceeds configured capacity")
                buffers[side] = {"space": "DDR", "encoded_base": base, "region_register_value": region_value,
                                 "physical_base": physical,
                                 "allocation_bytes": length, "payload_bytes": size}
            else:
                local = _buffer(base - core_base, length, size, "L1", memory)
                _check(local["base"] == l1["base"] and local["payload_bytes"] <= l1["allocation_bytes"],
                       f"LDMA {role} L1 endpoint differs from the compute pipeline")
                buffers[side] = {**local, "bus_base": base, "core_id": 0}
        _require_values(f"LDMA0({role})", ldma, expected, dynamic)
        transfers.append({"role": role, "desc_id": ldma["desc_id"],
                          "direction": "load" if is_load else "store", **buffers})
    dependencies = [
        {"counter": load_counter, "threshold": 1, "producer_desc_ids": [load_lhs["desc_id"]],
         "consumer_desc_id": values[2]["desc_id"]},
        {"counter": load_counter, "threshold": 2,
         "producer_desc_ids": [load_lhs["desc_id"], load_rhs["desc_id"]],
         "consumer_desc_id": values[3]["desc_id"]},
        {"counter": tae_counter, "threshold": 2,
         "producer_desc_ids": tile["event_dependency"]["producer_desc_ids"], "consumer_desc_id": tae["desc_id"]},
        {"counter": store_counter, "threshold": 1, "producer_desc_ids": [tae["desc_id"]],
         "consumer_desc_id": store["desc_id"]},
    ]
    if context is not None:
        _check_context(context, descriptors, tile, {load_counter, tae_counter, store_counter})
        _check(context["ldma_ddr_region_addr"] == 0,
               "Only the compiler example's default-zero LDMA DDR region register is supported")
    return {"transfers": transfers, "event_dependencies": dependencies,
            "required_zero_counters": sorted({load_counter, tae_counter, store_counter}),
            "ddr_region_register": {"address": 0x058, "name": "reg_ldma_ddr_region_addr",
                                    "value": context["ldma_ddr_region_addr"] if context else None,
                                    "initialized_in_stream": False,
                                    "value_source": "hash_bound_context_assertion" if context else None},
            "initial_counter_values": ({str(counter): context["initial_esu_counters"][str(counter)]
                                        for counter in sorted({load_counter, tae_counter, store_counter})}
                                       if context else None),
            "exclusive_counter_use_declared": bool(context),
            "runtime_trace_sha256": context["runtime_trace_sha256"] if context else None,
            "runtime_preconditions_declared": bool(context),
            # Context is a hash-bound declaration. It cannot independently prove runtime state.
            "runtime_preconditions_verified": False,
            "graph_binding": context,
            # A whole_graph flag in context is an assertion until an independent graph/runtime
            # artifact is checked. Keep verification false to avoid upgrading PARTIAL evidence.
            "whole_graph_binding_verified": False,
            "whole_graph_binding_declared": bool(context and context["whole_graph"])}


def _parse_context(context_json: bytes | None, stream_sha: str) -> dict[str, Any] | None:
    if context_json is None:
        return None
    try:
        context = json.loads(context_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid compiler context JSON: {exc}") from exc
    required = {"schema_version", "stream_sha256", "desc_ids", "op_id", "slice_id", "core_id",
                "active_slices", "tile_geometry", "ldma_ddr_region_addr", "initial_esu_counters",
                "exclusive_esu_counters", "runtime_trace_sha256", "whole_graph"}
    _check(isinstance(context, dict) and set(context) == required, "Invalid compiler_context.v1 fields")
    _check(context["schema_version"] == "compiler_context.v1", "Unsupported compiler context schema")
    _check(context["stream_sha256"] == stream_sha, "Compiler context is bound to another stream")
    _check(len(stream_sha) == 64, "Invalid command stream SHA-256")
    _check(isinstance(context["desc_ids"], list) and all(type(value) is int for value in context["desc_ids"]),
           "Compiler context desc_ids must be integer array")
    _check(isinstance(context["op_id"], str) and bool(context["op_id"].strip()), "Invalid compiler context op_id")
    _check(type(context["slice_id"]) is int and type(context["core_id"]) is int,
           "Compiler context slice/core IDs must be integers")
    _check(isinstance(context["active_slices"], list) and all(type(value) is int for value in context["active_slices"]),
           "Compiler context active_slices must be an integer array")
    _check(isinstance(context["tile_geometry"], dict)
           and set(context["tile_geometry"]) == {"M", "N", "K", "batch"}
           and all(type(value) is int and value > 0 for value in context["tile_geometry"].values()),
           "Invalid compiler context tile_geometry")
    _check(type(context["ldma_ddr_region_addr"]) is int and 0 <= context["ldma_ddr_region_addr"] < 1 << 32,
           "Invalid LDMA DDR region register value")
    _check(isinstance(context["initial_esu_counters"], dict)
           and all(re.fullmatch(r"[0-9]|1[0-5]", key) and type(value) is int and 0 <= value < 1 << 16
                   for key, value in context["initial_esu_counters"].items()),
           "Invalid compiler context ESU counter state")
    _check(isinstance(context["exclusive_esu_counters"], list)
           and all(type(value) is int and 0 <= value < 16 for value in context["exclusive_esu_counters"]),
           "Invalid compiler context exclusive_esu_counters")
    _check(context["runtime_trace_sha256"] is None or
           (isinstance(context["runtime_trace_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", context["runtime_trace_sha256"])),
           "Invalid runtime trace SHA-256")
    _check(context["runtime_trace_sha256"] is not None,
           "Compiler context must identify a runtime-state evidence artifact")
    _check(type(context["whole_graph"]) is bool, "Compiler context whole_graph must be boolean")
    return context


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _manifest_path(root: Path, value: Any, label: str) -> Path:
    _check(isinstance(value, str) and value and not Path(value).is_absolute(),
           f"Graph manifest {label} must be a relative path")
    path = (root / value).resolve()
    root_resolved = root.resolve()
    _check(path == root_resolved or root_resolved in path.parents,
           f"Graph manifest {label} escapes manifest directory")
    return path


def _validated_workload(data: bytes) -> dict[str, Any]:
    try:
        workload = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid WorkloadIR JSON: {exc}") from exc
    schema = load_ir_schema("workload_ir")
    # The schema also accepts series and missing-input placeholders. Require a concrete graph here.
    errors = validate_against_schema(workload, {**schema, "$ref": "#/$defs/WorkloadIRDocument"})
    if errors:
        raise ValueError(f"Invalid WorkloadIR schema: {errors[0]}")
    _check(workload["batch_size"] == 1 and workload["moe_spec"] is None,
           "Only dense batch-1 WorkloadIR graphs are supported")
    return workload


def _operator_mapping(op: dict[str, Any], plan: dict[str, Any]) -> OperatorMapping:
    """Bind one TAE GEMM to the exact descriptor, without default tiling or implicit repeats."""
    op_id = op["op_id"]
    tile = plan["tile"]
    dims = tile["geometry"]
    _check(tile["slice"] == 0 and tile["precision"] == "BF16" and tile["transpose_rhs"]
           and tile["operator"] == "MatMul" and not tile["mdma_broadcast"] and not tile["mdma_bwp_en"],
           f"Unsupported descriptor layout for {op_id}")
    _check(op["op_type"] in {"linear", "matmul"} and op["is_mac_op"] and op["engine_hint"] == "TAE"
           and op["quant_format"] == "W16A16" and op["act_bytes_per_elem"] == op["out_bytes_per_elem"] == 2
           and not op["vector_elements"] and not op["vae_operator_mode"] and not op["uses_tbd_engine"]
           and not op["tbd_item_ids"] and op["cold_fetch_reason"] != "indirect_deref_cold_fetch",
           f"Unsupported workload semantics for {op_id}, expected dense BF16 TAE linear or matmul")
    _check((op["m_tokens"], op["n_dim"], op["k_dim"], 1) == (dims["M"], dims["N"], dims["K"], dims["batch"]),
           f"WorkloadIR shape mismatch for {op_id}, one tile must cover M/N/K exactly")
    _check(op["param_count"] in (None, dims["K"] * dims["N"]), f"WorkloadIR param_count differs from K*N for {op_id}")
    _check(op["inner_dim_bytes_override"] in (None, dims["K"] * 2),
           f"Unsupported WorkloadIR inner dimension for {op_id}")
    lhs, rhs = tile["transfers"]
    buffers = [lhs["src"], rhs["src"], tile["output"]]
    _check([op["base_addr_act"], op["base_addr_wgt"], op["base_addr_out"]] == [buf["base"] for buf in buffers],
           f"WorkloadIR L1 buffer addresses disagree with descriptors for {op_id}")
    intervals = sorted((buf["base"], buf["base"] + buf["allocation_bytes"]) for buf in buffers)
    _check(all(end <= start for (_, end), (start, _) in zip(intervals[:-1], intervals[1:], strict=True)),
           f"Unsupported overlapping L1 allocations for {op_id}")
    act, wgt = lhs["dst"], rhs["dst"]
    _check(act["offset_bytes"] + act["allocation_bytes"] == wgt["offset_bytes"],
           f"MappingIR requires a contiguous L0 allocation for {op_id}")

    accesses: list[MemoryAccessDescriptor] = []
    ddr = plan["ddr_schedule"]
    for engine, transfers in ((EngineType.LDMA0, ddr["transfers"] if ddr else ()),
                              (EngineType.MDMA0, tile["transfers"])):
        for transfer in transfers:
            role = {"lhs": "Act", "rhs": "Wgt", "out": "Out"}[transfer["role"]]
            for side, direction in (("src", "read"), ("dst", "write")):
                space = MemorySpace(transfer[side]["space"])
                accesses.append(MemoryAccessDescriptor(engine, space, direction, role))
    accesses.extend(MemoryAccessDescriptor(EngineType.TAE, MemorySpace.L0, "read", role) for role in ("Act", "Wgt"))
    accesses.append(MemoryAccessDescriptor(EngineType.TAE, MemorySpace.L1, "write", "Out"))
    return OperatorMapping(
        op_id=op_id, assigned_engine=EngineType.TAE, l1_tile_n=dims["N"], l0_tile_n=dims["N"],
        s_tile=dims["M"], k_tile=dims["K"], l0_alloc_offset_bytes=act["offset_bytes"],
        l0_alloc_size_bytes=act["allocation_bytes"] + wgt["allocation_bytes"],
        mdma_engine=EngineType.MDMA0, mdma_broadcast=False, mdma_bwp_en=False,
        scheduling=SchedulingConfig(esu_counters_used=len(ddr["required_zero_counters"]) if ddr else 1),
        explicit_accesses=tuple(accesses))


def _check_graph_edges(workload: dict[str, Any], plans: dict[str, dict[str, Any]],
                       edges: list[dict[str, Any]]) -> None:
    """One tensor can fan out, but every consumer has exactly one activation port."""
    workload_edges = workload["edges"]
    edge_ids = {edge["edge_id"] for edge in workload_edges}
    _check(len(edge_ids) == len(workload_edges) and all(name.strip() for name in edge_ids),
           "WorkloadIR has duplicate or empty edge IDs")
    _check(all(edge["src_op"] in plans and edge["dst_op"] in plans for edge in workload_edges),
           "WorkloadIR edge references an operator outside the bound graph")
    expected = {(e["producer"], e["consumer"], e.get("tensor_id")) for e in edges}
    actual = {(e["src_op"], e["dst_op"], e["tensor_id"]) for e in workload_edges}
    _check(len(actual) == len(workload_edges) and actual == expected,
           "WorkloadIR edges do not exactly match graph manifest producer/consumer/tensor IDs")
    order = {op["op_id"]: index for index, op in enumerate(workload["operators"])}
    consumed: set[str] = set()
    outputs: dict[str, str] = {}
    sources: dict[str, str] = {}
    for edge in workload_edges:
        src, dst, tensor = edge["src_op"], edge["dst_op"], edge["tensor_id"]
        label = f"WorkloadIR edge {edge['edge_id']}"
        _check(order[src] < order[dst], f"{label} violates topological order")
        _check(dst not in consumed, f"{label} supplies multiple inputs to a single GEMM activation")
        consumed.add(dst)
        _check(outputs.setdefault(src, tensor) == tensor and sources.setdefault(tensor, src) == src,
               f"{label} has ambiguous output tensor identity")
        _check(not edge["requires_multi_pass_reduction"] and not edge["reduction_row_bytes"]
               and not edge.get("ldma_staging_tile_bytes"), f"{label} requires unsupported reduction or staging")
        producer, consumer = plans[src], plans[dst]
        output = producer["tile"]["output"]
        lhs = consumer["tile"]["transfers"][0]
        _check(output["shape"] == lhs["shape"] and edge["logical_bytes"] == output["payload_bytes"]
               == lhs["src"]["payload_bytes"], f"{label} shape/byte mismatch")
        store, load = producer["ddr_schedule"], consumer["ddr_schedule"]
        _check(bool(store) == bool(load), f"{label} crosses unsupported L1/DDR pipeline modes")
        if store:
            _check(edge["residency_state"] == "materialized_ddr", f"{label} requires materialized_ddr")
            out_buf, in_buf = store["transfers"][-1]["dst"], load["transfers"][0]["src"]
            address = "encoded_base"
        else:
            _check(edge["residency_state"] == "resident_l1", f"{label} requires resident_l1")
            out_buf, in_buf = output, lhs["src"]
            address = "base"
        _check(out_buf[address] == in_buf[address] and out_buf["payload_bytes"] == in_buf["payload_bytes"],
               f"{label} buffer endpoints differ, no copy descriptor is available")
        # A later writer can invalidate a previously matched endpoint before the consumer reads it.
        start = out_buf[address]
        end = start + out_buf["payload_bytes"]
        for op in workload["operators"][order[src] + 1:order[dst]]:
            plan = plans[op["op_id"]]
            writes = [plan["tile"]["output"]]
            if plan["ddr_schedule"]:
                writes.extend(t["dst"] for t in plan["ddr_schedule"]["transfers"])
            for buf in writes:
                if buf["space"] == out_buf["space"]:
                    _check(buf[address] >= end or buf[address] + buf["payload_bytes"] <= start,
                           f"{label} is overwritten by {op['op_id']} before consumption")


def _bound_mapping_ir(workload: dict[str, Any], plans: list[dict[str, Any]], edges: list[dict[str, Any]],
                      graph_id: str, expected_slices: list[int] | None) -> MappingIR:
    _check(expected_slices in (None, [0]), "MappingIR covers only the encoded slice 0")
    ids = [op["op_id"] for op in workload["operators"]]
    by_id = {plan["manifest_op_id"]: plan for plan in plans}
    _check(len(ids) == len(set(ids)), "WorkloadIR has duplicate operator IDs")
    _check(set(ids) == set(by_id), "WorkloadIR operator IDs do not exactly match graph manifest operators")
    _check(ids == list(by_id), "WorkloadIR and manifest operator order differ")
    mappings = tuple(_operator_mapping(op, by_id[op["op_id"]]) for op in workload["operators"])
    _check(all(mapping.s_tile == workload["seq_len"] for mapping in mappings),
           "WorkloadIR seq_len must equal each batch-1 GEMM tile M")
    _check(workload["expected_total_params"] == sum(op["k_dim"] * op["n_dim"] for op in workload["operators"]),
           "WorkloadIR expected_total_params differs from the sum of K*N")
    _check_graph_edges(workload, by_id, edges)
    return MappingIR(mapping_id=f"compiler_slice0_{graph_id}", operator_mappings=mappings)


def import_graph_descriptors(manifest: bytes, *, manifest_dir: Path, hw_cfg_dir: Path,
                             hw_cfg_commit: str, compiler_dir: Path | None = None,
                             workload_json: bytes | None = None) -> dict[str, Any]:
    """Import multiple pinned streams and aggregate them into an evidence-backed graph manifest.

    A manifest binds each operator to a stream SHA and optional context assertion. It does
    not invent outer tiling, global slice placement or runtime facts. Consequently the
    aggregate remains PARTIAL even when every listed stream decodes successfully.
    """
    try:
        payload = json.loads(manifest)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid compiler graph manifest JSON: {exc}") from exc
    required = {"schema_version", "graph_id", "operators", "edges"}
    _check(isinstance(payload, dict) and set(payload).issubset(
        required | {"expected_active_slices", "graph_complete"}),
           "Invalid compiler graph manifest fields")
    _check(required.issubset(payload), "Compiler graph manifest is missing required fields")
    _check(payload["schema_version"] == "compiler_graph_manifest.v1",
           "Unsupported compiler graph manifest schema")
    _check(isinstance(payload["graph_id"], str) and payload["graph_id"].strip(),
           "Compiler graph manifest graph_id must be non-empty")
    operators = payload["operators"]
    _check(isinstance(operators, list) and operators, "Compiler graph manifest operators must be non-empty")
    expected_slices = payload.get("expected_active_slices")
    if "expected_active_slices" in payload:
        _check(isinstance(expected_slices, list) and expected_slices
               and all(type(item) is int and 0 <= item < 4 for item in expected_slices)
               and len(expected_slices) == len(set(expected_slices)), "Invalid expected_active_slices")
    operator_ids: set[str] = set()
    plans: list[dict[str, Any]] = []
    stream_hashes: dict[str, str] = {}
    for index, entry in enumerate(operators):
        _check(isinstance(entry, dict), f"Graph manifest operator {index} must be an object")
        allowed = {"op_id", "stream_path", "stream_sha256", "context_path"}
        _check(set(entry).issubset(allowed) and {"op_id", "stream_path", "stream_sha256"}.issubset(entry),
               f"Graph manifest operator {index} has invalid fields")
        op_id = entry["op_id"]
        _check(isinstance(op_id, str) and op_id.strip() and op_id not in operator_ids,
               f"Graph manifest duplicate or invalid op_id {op_id!r}")
        operator_ids.add(op_id)
        declared_sha = entry["stream_sha256"]
        _check(isinstance(declared_sha, str) and _SHA256_RE.fullmatch(declared_sha),
               f"Graph manifest {op_id} has invalid stream_sha256")
        stream_path = _manifest_path(manifest_dir, entry["stream_path"], f"stream_path for {op_id}")
        try:
            stream = stream_path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Cannot read graph manifest stream for {op_id}: {exc}") from exc
        actual_sha = sha256_bytes(stream)
        _check(actual_sha == declared_sha, f"Graph manifest stream hash mismatch for {op_id}")
        context_json = None
        if "context_path" in entry:
            context_path = _manifest_path(manifest_dir, entry["context_path"], f"context_path for {op_id}")
            try:
                context_json = context_path.read_bytes()
            except OSError as exc:
                raise ValueError(f"Cannot read graph manifest context for {op_id}: {exc}") from exc
        plan = import_descriptors(stream, hw_cfg_dir=hw_cfg_dir, hw_cfg_commit=hw_cfg_commit,
                                  compiler_dir=compiler_dir, context_json=context_json)
        if context_json is not None:
            _check(plan["context_binding"]["op_id"] == op_id,
                   f"Compiler context op_id does not match graph manifest operator {op_id}")
        plan["manifest_op_id"] = op_id
        plans.append(plan)
        stream_hashes[op_id] = actual_sha
    edges = payload["edges"]
    _check(isinstance(edges, list), "Compiler graph manifest edges must be an array")
    dependencies = TopologicalSorter()
    seen_edges: set[tuple[str, str, str | None]] = set()
    for index, edge in enumerate(edges):
        _check(isinstance(edge, dict) and set(edge).issubset({"producer", "consumer", "tensor_id"})
               and {"producer", "consumer"}.issubset(edge),
               f"Graph manifest edge {index} is invalid")
        producer, consumer = edge["producer"], edge["consumer"]
        _check(isinstance(producer, str) and producer in operator_ids
               and isinstance(consumer, str) and consumer in operator_ids,
               f"Graph manifest edge {index} references an unknown operator")
        _check(producer != consumer, f"Graph manifest edge {index} cannot self-reference")
        if "tensor_id" in edge:
            _check(isinstance(edge["tensor_id"], str) and edge["tensor_id"].strip(),
                   f"Graph manifest edge {index} tensor_id must be non-empty")
        key = (producer, consumer, edge.get("tensor_id"))
        _check(key not in seen_edges, f"Graph manifest edge {index} is a duplicate")
        seen_edges.add(key)
        dependencies.add(consumer, producer)
    try:
        dependencies.prepare()
    except CycleError as exc:
        raise ValueError("Graph manifest contains a dependency cycle") from exc
    graph_complete_declared = payload.get("graph_complete", False)
    _check(type(graph_complete_declared) is bool, "graph_complete must be boolean")
    observed_slices = sorted({int(plan["tile"]["slice"]) for plan in plans if "tile" in plan})
    if expected_slices is not None:
        _check(set(observed_slices).issubset(expected_slices), "expected_active_slices excludes a decoded slice")
    missing = [
        "WorkloadIR shape and graph edge bindings are absent unless an explicit workload file is supplied",
        "Global four-slice placement and inter-operator scheduling require compiler graph evidence",
        "Runtime ESU initialization and retirement require an independent runtime trace",
    ]
    mapping_ir = workload = None
    workload_binding: dict[str, Any] = {"provided": workload_json is not None, "verified": False}
    if workload_json is not None:
        workload = _validated_workload(workload_json)
        mapping_ir = to_serializable(_bound_mapping_ir(workload, plans, edges, payload["graph_id"], expected_slices))
        errors = validate_against_schema(mapping_ir, load_ir_schema("mapping_ir"))
        if errors:
            raise ValueError(f"Generated MappingIR schema failure: {errors[0]}")
        workload_binding.update(verified=True, workload_id=workload["workload_id"],
                                workload_sha256=sha256_bytes(workload_json), operator_coverage=len(plans),
                                edge_coverage=len(edges), exact_single_tile_shape_match=True)
        missing = [
            "Each stream encodes one slice-0 tile. Production four-slice assignment is not represented",
            "Inter-stream sequencing, runtime ESU initialization and retirement require an independent trace",
            "Descriptor decoding does not verify hardware execution or measured performance",
        ]
    return {
        "schema_version": "compiler_graph_mapping_plan.v1",
        "result_verdict": "PARTIAL",
        "graph": {"graph_id": payload["graph_id"], "operator_ids": sorted(operator_ids),
                  "expected_active_slices": sorted(expected_slices) if expected_slices is not None else None,
                  "observed_stream_slices": observed_slices,
                  "graph_complete_declared": graph_complete_declared,
                  "graph_complete_verified": False,
                  "global_slice_placement_verified": False},
        "operators": plans,
        "edges": edges,
        "workload_binding": workload_binding,
        "workload_ir": workload,
        "mapping_ir": mapping_ir,
        "mapping_ir_scope": {"represented_stream_slices": observed_slices,
                             "production_required_slices": [0, 1, 2, 3],
                             "production_four_slice_coverage_verified": False,
                             "assumptions": ([
                                 "W16A16 inputs use BF16 and weights are stored as [N,K]",
                                 "Streams execute serially with external inputs ready and counters reset between streams",
                                 "MappingIR solver flags use analytical defaults without auto-retile",
                             ] + (["LDMA streams share a stable zero DDR region register"]
                                  if any(plan["ddr_schedule"] for plan in plans) else []))
                             if mapping_ir else []},
        "coverage": {"operator_count": len(plans), "edge_count": len(edges),
                     "all_stream_hashes_verified": True,
                     "all_operator_streams_decoded": True,
                     "global_slice_placement_verified": False,
                     # This importer generates and schema-validates a sidecar MappingIR.
                     # It cannot verify production placement or execution from descriptor bytes.
                     "mapping_ir_generated": mapping_ir is not None,
                     "mapping_ir_verified": False,
                     "mapping_ir_schema_validated": mapping_ir is not None,
                     "runtime_trace_verified": False},
        "stream_sha256": stream_hashes,
        "missing_for_complete_mapping_ir": missing,
        "source_manifest_sha256": sha256_bytes(manifest),
    }


def _provenance(sources: dict[str, bytes], revision: str) -> dict[str, Any]:
    return {"commit_sha": revision, "files_sha256": {path: sha256_bytes(data) for path, data in sources.items()}}


def import_descriptors(stream: bytes, *, hw_cfg_dir: Path, hw_cfg_commit: str,
                       compiler_dir: Path | None = None, context_json: bytes | None = None) -> dict[str, Any]:
    """Recover a tile, keeping graph-wide and runtime facts absent from the stream explicit."""
    _check(hw_cfg_commit == HW_CFG_PINNED_COMMIT_SHA, f"Unsupported hw_cfg revision {hw_cfg_commit}")
    _check(bool(stream), "Empty HSU command stream")
    context = _parse_context(context_json, sha256_bytes(stream))
    sources = _verified_sources(hw_cfg_dir, HW_CFG_PINNED_COMMIT_SHA, _HW_FILES)
    try:
        hw = parse_hw_cfg_directory(hw_cfg_dir, expected_commit_sha=HW_CFG_PINNED_COMMIT_SHA)
    except HwCfgAdapterError as exc:
        raise ValueError(str(exc)) from exc
    _check_hsu(sources["regs/hsu_cmd.h"].decode())
    layouts = {engine: _layout(sources, engine) for engine in ("ldma", "mdma", "tae")}
    descriptors = _decode(stream, layouts, hw["hsu_enum"])
    tile = _recover_tile(descriptors, hw["memory"])
    ddr = _recover_ddr(descriptors, tile, sources, hw["memory"], context) if len(descriptors) == 6 else None
    if ddr is None and context is not None:
        _check_context(context, descriptors, tile, {tile["event_dependency"]["counter"]})
    compiler = None
    if compiler_dir is not None:
        checked = _verified_sources(compiler_dir, COMPILER_COMMIT, _COMPILER_FILES)
        compiler = _provenance(checked, COMPILER_COMMIT)
    return {
        "schema_version": "compiler_mapping_plan.v1", "result_verdict": "PARTIAL",
        "input": {"sha256": sha256_bytes(stream), "size_bytes": len(stream), "declared_hw_cfg_commit": hw_cfg_commit},
        "provenance": {"hw_cfg": _provenance(sources, hw_cfg_commit), "compiler_reference": compiler,
                       "binary_build_verified": False, "hardware_execution_verified": False},
        # Context JSON is retained as a hash-bound declaration. Its fields are not
        # evidence of graph completeness or runtime state by themselves.
        "context_sha256": sha256_bytes(context_json) if context_json is not None else None,
        "context_binding": context,
        "context_binding_verified": False,
        "pipeline": {"descriptors": descriptors, "hsu_wait": {"opcode": _WAIT, "offset": len(stream) - 8}},
        "tile": tile, "ddr_schedule": ddr, "mapping_ir": None,
        "missing_for_complete_mapping_ir": [
            "Whole-graph op_id bindings and outer M/N/K tiling",
            "Global slice placement and inter-slice scheduling",
            "Runtime ESU counter state and absence of intervening increments are not independently verified",
        ],
        "source_conflicts": [
            "The act_src_base description in regs/spec/tae.csv quotes an older L0 origin. "
            "Address checks use hardware/address_map.csv and hardware_spec_0x0001_0001.h."
        ],
    }
