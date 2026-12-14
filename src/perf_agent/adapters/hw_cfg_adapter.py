"""Read-only C++17 constexpr parser and loader for ai_soc/hw_cfg (Commit 783b5578)."""

from __future__ import annotations

import ast
import csv
import json
import operator
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from perf_agent.ir.base import (
    HW_CFG_PINNED_COMMIT_SHA,
    CoverageTag,
    DeploymentStatus,
    EvidenceType,
    load_yaml_file,
    sha256_bytes,
)
from perf_agent.ir.hardware import (
    ConfiguredSpecTrack,
    EsuSpec,
    HardwarePerformanceIR,
    HsuSpec,
    MeasuredEffectiveTrack,
    OnlineFifoSpec,
    TaeEfficiencyModel,
    TheoreticalPeakTrack,
    TierBAssumptions,
)


class HwCfgAdapterError(RuntimeError):
    """Raised when hw_cfg headers fail parsing, Commit-SHA pinning, or static_assert invariants."""


@dataclass(frozen=True)
class HwCfgBaselineCheckResult:
    passed: bool
    tests_run: int
    skipped: int
    commit_sha: str
    stdout: str
    stderr: str


_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}


def _strip_cpp_comments(src: str) -> str:
    """Remove C++ // and /* */ comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _safe_eval_cpp_int(expr: str, symbols: dict[str, int] | None = None) -> int:
    """Safely evaluate a C++17 integer constant expression (supporting 0x0001'0001, 512 * 1024, u suffix)."""
    cleaned = expr.strip()
    # Strip C++14/17 digit separators inside numbers
    cleaned = re.sub(r"(?<=[0-9a-fA-F])'(?=[0-9a-fA-F])", "", cleaned)
    # Strip integer suffixes (u, U, ul, ull, etc.)
    cleaned = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", cleaned)
    # Strip static_cast<...>(x)
    cleaned = re.sub(r"static_cast<[^>]+>\s*", "", cleaned)

    tree = ast.parse(cleaned, mode="eval")
    sym = symbols or {}

    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id not in sym:
                raise HwCfgAdapterError(f"Unknown C++ constant symbol: {node.id}")
            return sym[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return int(_SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        raise HwCfgAdapterError(f"Unsupported C++ constant expression: {expr!r}")

    return _eval(tree)


def _split_top_level_braces(body: str) -> list[str]:
    """Split a comma-separated C++ initializer list at brace depth 0."""
    items: list[str] = []
    depth = 0
    in_str = False
    buf: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(body):
                buf.append(body[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                items.append(item)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _unwrap_braces(text: str) -> str:
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise HwCfgAdapterError(f"Expected brace-enclosed initializer, got: {s[:40]!r}")
    return s[1:-1].strip()


def _parse_struct_field_names(cleaned_header: str, struct_name: str) -> list[str]:
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{(.*?)\}}\s*;", cleaned_header, re.S)
    if not m:
        raise HwCfgAdapterError(f"Could not find struct {struct_name} in hardware_spec.h")
    body = m.group(1).strip()
    if not body:
        return []
    fields: list[str] = []
    for stmt in body.split(";"):
        s = stmt.strip()
        if not s or "operator" in s or "(" in s:
            continue
        # Match final identifier (optionally followed by [array_len])
        fm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]+\])?\s*$", s)
        if fm:
            fields.append(fm.group(1))
    return fields


def _parse_hsu_enum(cleaned_header: str) -> dict[str, int]:
    m = re.search(r"\benum\s+HsuEngineId\s*:\s*uint16_t\s*\{(.*?)\}\s*;", cleaned_header, re.S)
    if not m:
        raise HwCfgAdapterError("Could not find enum HsuEngineId in hardware_spec.h")
    symbols: dict[str, int] = {}
    for entry in m.group(1).split(","):
        line = entry.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        symbols[key] = _safe_eval_cpp_int(v.strip(), symbols)
    return symbols


def _parse_address_map_csv(csv_path: Path) -> dict[str, dict[str, int]]:
    regions: dict[str, dict[str, int]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            name = (row.get("name") or "").strip()
            if not name or name == "Reserved":
                continue
            regions[name] = {
                "offset": int(row["start"].strip(), 0),
                "size_bytes": int(row["size_bytes"].strip(), 0),
            }
    return regions


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_snapshot_dir() -> Path:
    return _resolve_repo_root() / "configs" / "hw_cfg_snapshot"


def _resolve_hw_cfg_files(hw_cfg_dir: Path) -> dict[str, Path]:
    addr_live = hw_cfg_dir / "hardware" / "address_map.csv"
    addr_snap = hw_cfg_dir / "address_map.csv"
    addr_path = addr_live if addr_live.exists() else addr_snap
    files = {
        "hw_cfg.h": hw_cfg_dir / "hw_cfg.h",
        "hardware_spec.h": hw_cfg_dir / "hardware_spec.h",
        "hardware_spec_0x0001_0001.h": hw_cfg_dir / "hardware_spec_0x0001_0001.h",
        "address_map.csv": addr_path,
    }
    missing = [name for name, p in files.items() if not p.exists()]
    if missing:
        raise HwCfgAdapterError(f"Missing required hw_cfg files in {hw_cfg_dir}: {missing}")
    return files


def _verify_commit_or_snapshot(hw_cfg_dir: Path, files: dict[str, Path], expected_commit_sha: str) -> tuple[str, dict[str, str]]:
    """Gate 4 read-only pin verification: checks Git HEAD SHA or SNAPSHOT_MANIFEST.json checksums."""
    file_hashes = {name: sha256_bytes(path.read_bytes()) for name, path in files.items()}
    git_dir = hw_cfg_dir / ".git"
    manifest_path = hw_cfg_dir / "SNAPSHOT_MANIFEST.json"

    if git_dir.exists():
        try:
            head_sha = subprocess.check_output(
                ["git", "-C", str(hw_cfg_dir), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.PIPE,
            ).strip()
        except subprocess.CalledProcessError as exc:
            raise HwCfgAdapterError(f"Failed to read Git HEAD of {hw_cfg_dir}: {exc.stderr}") from exc
        if expected_commit_sha and head_sha != expected_commit_sha:
            raise HwCfgAdapterError(
                f"Gate 4 Commit-SHA mismatch in {hw_cfg_dir}: expected {expected_commit_sha}, got {head_sha}"
            )
        return head_sha, file_hashes

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snap_sha = str(manifest.get("commit_sha", ""))
        if expected_commit_sha and snap_sha != expected_commit_sha:
            raise HwCfgAdapterError(
                f"Gate 4 snapshot Commit-SHA mismatch: expected {expected_commit_sha}, got {snap_sha}"
            )
        for name, expected_meta in manifest.get("files", {}).items():
            actual = file_hashes.get(name)
            expected = expected_meta.get("sha256")
            if actual != expected:
                raise HwCfgAdapterError(
                    f"Gate 4 snapshot SHA-256 mismatch for {name}: expected {expected}, got {actual}"
                )
        return snap_sha, file_hashes

    raise HwCfgAdapterError(
        f"Gate 4 violation: {hw_cfg_dir} has neither .git metadata nor SNAPSHOT_MANIFEST.json for Commit-SHA pinning"
    )


def parse_hw_cfg_directory(
    hw_cfg_dir: Path | None = None,
    *,
    expected_commit_sha: str = HW_CFG_PINNED_COMMIT_SHA,
) -> dict[str, Any]:
    """Parse C++17 constexpr hardware headers and address_map.csv with full static_assert verification."""
    root = Path(hw_cfg_dir) if hw_cfg_dir is not None else _default_snapshot_dir()
    files = _resolve_hw_cfg_files(root)
    commit_sha, file_hashes = _verify_commit_or_snapshot(root, files, expected_commit_sha)

    hw_cfg_clean = _strip_cpp_comments(files["hw_cfg.h"].read_text(encoding="utf-8"))
    spec_clean = _strip_cpp_comments(files["hardware_spec.h"].read_text(encoding="utf-8"))
    inst_clean = _strip_cpp_comments(files["hardware_spec_0x0001_0001.h"].read_text(encoding="utf-8"))
    regions = _parse_address_map_csv(files["address_map.csv"])

    m_def_id = re.search(r"kDefaultHardwareId\s*=\s*([^;]+);", hw_cfg_clean)
    if not m_def_id:
        raise HwCfgAdapterError("Could not parse kDefaultHardwareId from hw_cfg.h")
    default_hw_id = _safe_eval_cpp_int(m_def_id.group(1))

    m_slices = re.search(r"kNumSlices\s*=\s*([^;]+);", spec_clean)
    if not m_slices:
        raise HwCfgAdapterError("Could not parse kNumSlices from hardware_spec.h")
    num_slices = _safe_eval_cpp_int(m_slices.group(1))

    hsu_enum = _parse_hsu_enum(spec_clean)
    mem_fields = _parse_struct_field_names(spec_clean, "MemorySpec")
    tae_fields = _parse_struct_field_names(spec_clean, "TaeSpec")
    dve_fields = _parse_struct_field_names(spec_clean, "DveSpec")
    vae_fields = _parse_struct_field_names(spec_clean, "VaeSpec")

    m_inst = re.search(
        r"kHardwareSpec_0x0001_0001\s*=\s*(\{.*?\})\s*;",
        inst_clean,
        re.S,
    )
    if not m_inst:
        raise HwCfgAdapterError("Could not parse kHardwareSpec_0x0001_0001 initializer")

    top_blocks = _split_top_level_braces(_unwrap_braces(m_inst.group(1)))
    if len(top_blocks) != 5:
        raise HwCfgAdapterError(f"Expected 5 sub-spec blocks in HardwareSpec, got {len(top_blocks)}")

    info_items = _split_top_level_braces(_unwrap_braces(top_blocks[0]))
    hw_id = _safe_eval_cpp_int(info_items[0])
    hw_name = info_items[1].strip().strip('"')
    ver_items = _split_top_level_braces(_unwrap_braces(info_items[2]))
    hw_version = tuple(_safe_eval_cpp_int(x) for x in ver_items)

    mem_items = _split_top_level_braces(_unwrap_braces(top_blocks[1]))
    if len(mem_items) != len(mem_fields):
        raise HwCfgAdapterError(
            f"MemorySpec field count mismatch: struct has {len(mem_fields)}, initializer has {len(mem_items)}"
        )
    memory: dict[str, Any] = {}
    for fname, raw_val in zip(mem_fields, mem_items, strict=True):
        if raw_val.strip().startswith("{"):
            arr = _split_top_level_braces(_unwrap_braces(raw_val))
            memory[fname] = tuple(_safe_eval_cpp_int(x) for x in arr)
        else:
            memory[fname] = _safe_eval_cpp_int(raw_val)

    tae_items = _split_top_level_braces(_unwrap_braces(top_blocks[2]))
    if len(tae_items) != len(tae_fields):
        raise HwCfgAdapterError(
            f"TaeSpec field count mismatch: struct has {len(tae_fields)}, initializer has {len(tae_items)}"
        )
    tae = {fname: _safe_eval_cpp_int(raw_val) for fname, raw_val in zip(tae_fields, tae_items, strict=True)}

    dve_items = _split_top_level_braces(_unwrap_braces(top_blocks[3]))
    vae_items = _split_top_level_braces(_unwrap_braces(top_blocks[4]))

    # Mirror every static_assert from hardware_spec.h and hardware_spec_0x0001_0001.h
    _verify_static_asserts(default_hw_id, hw_id, num_slices, memory, tae, hsu_enum, regions)

    # Machine-independent logical source identifier (never leak local absolute filesystem paths into IRs)
    if (root / ".git").exists():
        logical_source = f"git:ai_soc/hw_cfg@{commit_sha}"
    elif root.resolve() == _default_snapshot_dir().resolve():
        logical_source = f"bundled:configs/hw_cfg_snapshot@{commit_sha}"
    else:
        logical_source = f"snapshot:hw_cfg@{commit_sha}"

    return {
        "commit_sha": commit_sha,
        "source_path": logical_source,
        "files_sha256": file_hashes,
        "default_hardware_id": default_hw_id,
        "num_slices": num_slices,
        "info": {"hardware_id": hw_id, "name": hw_name, "version": hw_version},
        "memory": memory,
        "tae": tae,
        "dve_placeholder": len(dve_fields) == 0 and len(dve_items) == 0,
        "vae_placeholder": len(vae_fields) == 0 and len(vae_items) == 0,
        "hsu_enum": hsu_enum,
        "address_map_regions": regions,
    }


def _verify_static_asserts(
    default_hw_id: int,
    hw_id: int,
    num_slices: int,
    memory: dict[str, Any],
    tae: dict[str, int],
    hsu_enum: dict[str, int],
    regions: dict[str, dict[str, int]],
) -> None:
    if default_hw_id != hw_id:
        raise HwCfgAdapterError(f"kDefaultHardwareId {hex(default_hw_id)} != parsed hw_id {hex(hw_id)}")
    if len(memory["l0_base_addr"]) != num_slices:
        raise HwCfgAdapterError("l0_base_addr length != kNumSlices")
    for s in range(num_slices):
        reg = regions[f"S{s}_L0"]
        if memory["l0_base_addr"][s] != reg["offset"]:
            raise HwCfgAdapterError(f"S{s}_L0 offset mismatch")
        if memory["l0_size_bytes"] != reg["size_bytes"]:
            raise HwCfgAdapterError(f"S{s}_L0 size mismatch")
    if memory["l0_scale_buffer_address"] != regions["S0_L0_SCALE"]["offset"]:
        raise HwCfgAdapterError("S0_L0_SCALE offset mismatch")
    if memory["l0_scale_buffer_size_bytes"] != regions["S0_L0_SCALE"]["size_bytes"]:
        raise HwCfgAdapterError("S0_L0_SCALE size mismatch")
    if memory["l1_base_addr"] != regions["CORE_L1"]["offset"]:
        raise HwCfgAdapterError("CORE_L1 offset mismatch")
    if memory["l1_size_bytes"] != regions["CORE_L1"]["size_bytes"]:
        raise HwCfgAdapterError("CORE_L1 size mismatch")
    if (
        memory["tae_vae_online_fifo_slot_bytes"]
        != memory["tae_vae_online_fifo_slot_elements"] * memory["tae_vae_online_fifo_element_bits"] // 8
    ):
        raise HwCfgAdapterError("Online FIFO slot_bytes static_assert failed")
    if (
        memory["tae_vae_online_fifo_size_bytes"]
        != memory["tae_vae_online_fifo_slot_num"] * memory["tae_vae_online_fifo_slot_bytes"]
    ):
        raise HwCfgAdapterError("Online FIFO total size_bytes static_assert failed")
    # TAE peak MAC ratio static_asserts
    w8a8 = tae["peak_macs_w8a8"]
    if w8a8 != tae["mac_rows"] * tae["mac_cols"]:
        raise HwCfgAdapterError("TAE W8A8 baseline != mac_rows * mac_cols")
    if tae["peak_macs_w4a4"] != 2 * w8a8:
        raise HwCfgAdapterError("TAE W4A4 != 2x W8A8")
    if tae["peak_macs_w4a8"] != 2 * w8a8:
        raise HwCfgAdapterError("TAE W4A8 != 2x W8A8")
    if tae["peak_macs_w4a16"] != w8a8:
        raise HwCfgAdapterError("TAE W4A16 != 1x W8A8")
    if 2 * tae["peak_macs_w8a16"] != w8a8:
        raise HwCfgAdapterError("TAE W8A16 != 0.5x W8A8")
    if 4 * tae["peak_macs_w16a16"] != w8a8:
        raise HwCfgAdapterError("TAE W16A16 != 0.25x W8A8")
    # HSU broadcast masks static_asserts
    if (hsu_enum["kEngLdma0"] | hsu_enum["kEngLdma1"] | hsu_enum["kEngTrans"]) != 0x0007:
        raise HwCfgAdapterError("HSU group A mask mismatch")
    if (hsu_enum["kEngDma0"] | hsu_enum["kEngDma1"] | hsu_enum["kEngDma2"] | hsu_enum["kEngDma3"]) != 0x0078:
        raise HwCfgAdapterError("HSU group B mask mismatch")
    if (hsu_enum["kEngTae0"] | hsu_enum["kEngTae1"] | hsu_enum["kEngTae2"] | hsu_enum["kEngTae3"]) != 0x0780:
        raise HwCfgAdapterError("HSU group C mask mismatch")
    if (hsu_enum["kEngVae0"] | hsu_enum["kEngVae1"] | hsu_enum["kEngVae2"] | hsu_enum["kEngVae3"]) != 0xF000:
        raise HwCfgAdapterError("HSU group D mask mismatch")
    if hsu_enum["kEngDve"] != 0x0800:
        raise HwCfgAdapterError("HSU DVE single mask mismatch")


def load_hardware_performance_ir(
    *,
    profile_id: str = "npu_a1_perform_4slice",
    hw_cfg_dir: Path | None = None,
    overlay_path: Path | None = None,
    pending_registry_path: Path | None = None,
    expected_commit_sha: str = HW_CFG_PINNED_COMMIT_SHA,
) -> HardwarePerformanceIR:
    """Compile HardwarePerformanceIR from pinned hw_cfg headers + YAML overlay (3-track isolated)."""
    repo_root = _resolve_repo_root()
    parsed = parse_hw_cfg_directory(hw_cfg_dir, expected_commit_sha=expected_commit_sha)

    ov_path = overlay_path or (repo_root / "configs" / "hw_overlays" / f"{profile_id}.yaml")
    if not ov_path.exists():
        raise HwCfgAdapterError(f"Hardware overlay not found: {ov_path}")
    overlay = load_yaml_file(ov_path)

    pend_path = pending_registry_path or (repo_root / "configs" / "pending_specs_registry.yaml")
    pending_items: tuple[dict[str, object], ...] = ()
    if pend_path.exists():
        pend_data = load_yaml_file(pend_path)
        pending_items = tuple(pend_data.get("pending_items", ()))

    mem = parsed["memory"]
    tae = parsed["tae"]
    is_ref_only = bool(overlay.get("reference_only", False))
    num_slices = int(overlay["num_slices_per_core"]) if (is_ref_only and "num_slices_per_core" in overlay) else int(parsed["num_slices"])
    display_name = str(overlay["display_name"]) if (is_ref_only and "display_name" in overlay) else str(parsed["info"]["name"])
    hw_id_val = int(str(overlay["hardware_id"]), 0) if (is_ref_only and "hardware_id" in overlay) else int(parsed["info"]["hardware_id"])
    clock_ghz = float(overlay.get("clock_ghz", 1.0))

    tae_peaks = {
        "w4a4": int(tae["peak_macs_w4a4"]),
        "w4a8": int(tae["peak_macs_w4a8"]),
        "w4a16": int(tae["peak_macs_w4a16"]),
        "w8a8": int(tae["peak_macs_w8a8"]),
        "w8a16": int(tae["peak_macs_w8a16"]),
        "w16a16": int(tae["peak_macs_w16a16"]),
    }

    online_fifo = OnlineFifoSpec(
        total_size_bytes=int(mem["tae_vae_online_fifo_size_bytes"]),
        slot_bytes=int(mem["tae_vae_online_fifo_slot_bytes"]),
        slot_num=int(mem["tae_vae_online_fifo_slot_num"]),
        slot_elements=int(mem["tae_vae_online_fifo_slot_elements"]),
        element_bits=int(mem["tae_vae_online_fifo_element_bits"]),
        link_bw_bytes_per_cycle=int(mem["tae_vae_link_bw_bytes"]),
    )

    path_caps = overlay.get("engine_path_caps", {})
    eng_ov = overlay.get("engine_overlays", {})
    tb_ov = overlay.get("tier_b_assumptions", {})
    hsu_ov = eng_ov.get("hsu", {})
    esu_ov = eng_ov.get("esu", {})
    tae_ov = eng_ov.get("tae", {})
    dve_ov = eng_ov.get("dve", {})
    vae_ov = eng_ov.get("vae", {})
    mdma_ov = eng_ov.get("mdma", {})

    dve_macs = int(dve_ov.get("peak_macs_per_cycle", 512))
    scale_total = int(mem["l0_scale_buffer_size_bytes"])

    theoretical_peak = TheoreticalPeakTrack(
        num_slices=num_slices,
        clock_ghz=clock_ghz,
        tae_peak_macs_per_slice=dict(tae_peaks),
        dve_peak_macs_per_cycle=dve_macs,
        ddr_bw_bytes_per_cycle=float(mem["ddr_bw_bytes"]),
        l1_bw_bytes_per_cycle=float(mem["l1_bw_bytes"]),
        l0_read_bw_bytes_per_slice=float(mem["l0_read_bw_bytes"]),
        l0_write_bw_bytes_per_slice=float(mem["l0_write_bw_bytes"]),
        slice_link_bw_bytes_per_cycle=float(mem["slice_link_bw_bytes"]),
        tae_vae_link_bw_bytes_per_cycle=float(mem["tae_vae_link_bw_bytes"]),
    )

    configured_spec = ConfiguredSpecTrack(
        hardware_id=hw_id_val,
        hardware_name=display_name,
        version=tuple(parsed["info"]["version"]),
        num_slices=num_slices,
        clock_ghz=clock_ghz,
        l0_size_bytes=int(mem["l0_size_bytes"]),
        l0_read_bw_bytes=int(mem["l0_read_bw_bytes"]),
        l0_write_bw_bytes=int(mem["l0_write_bw_bytes"]),
        l0_bank_size_bytes=int(mem["l0_bank_size_bytes"]),
        l0_bank_num=int(mem["l0_bank_num"]),
        l0_alignment_size_bytes=int(mem["l0_alignment_size_bytes"]),
        l0_base_addr=tuple(mem["l0_base_addr"][:num_slices]),
        l0_scale_buffer_size_bytes=scale_total,
        l0_scale_buffer_address=int(mem["l0_scale_buffer_address"]),
        l0_scale_act_slot_bytes=scale_total // 2,
        l0_scale_wgt_slot_bytes=scale_total // 2,
        l1_size_bytes=int(mem["l1_size_bytes"]),
        l1_bw_bytes=int(mem["l1_bw_bytes"]),
        l1_bank_size_bytes=int(mem["l1_bank_size_bytes"]),
        l1_bank_num=int(mem["l1_bank_num"]),
        l1_alignment_size_bytes=int(mem["l1_alignment_size_bytes"]),
        l1_base_addr=int(mem["l1_base_addr"]),
        ddr_capacity_gb=int(mem["ddr_capacity_gb"]),
        ddr_bw_bytes=int(mem["ddr_bw_bytes"]),
        ddr_latency_cycles=int(mem["ddr_latency_cycles"]),
        slice_link_bw_bytes=int(mem["slice_link_bw_bytes"]),
        online_fifo=online_fifo,
        tae_description_size_bytes=int(tae["description_size_bytes"]),
        tae_mac_rows=int(tae["mac_rows"]),
        tae_mac_cols=int(tae["mac_cols"]),
        tae_lut_depth=int(tae["lut_depth"]),
        tae_peak_macs_per_slice=dict(tae_peaks),
        tae_l0_read_path_bw_bytes=int(path_caps.get("tae_l0_read_bw_bytes", {}).get("value", 192)),
        mdma_l0_write_path_bw_bytes=int(path_caps.get("mdma_l0_write_bw_bytes", {}).get("value", 128)),
        dve_spec_is_placeholder=bool(parsed["dve_placeholder"]),
        vae_spec_is_placeholder=bool(parsed["vae_placeholder"]),
        vae_lanes_per_slice=int(vae_ov.get("lanes_per_slice", 64)),
        vae_m1_cache_bytes=int(vae_ov.get("m1_cache_bytes", 8192)),
        dve_peak_macs_per_cycle=dve_macs,
        mdma_broadcast_engines=tuple(mdma_ov.get("broadcast_engines", ["MDMA0"])),
    )

    measured_effective = MeasuredEffectiveTrack(
        calibration_version=None,
        applicable_scope="",
        coverage_tag=CoverageTag.REF_ALIGNED_ONLY,
    )

    tier_b = TierBAssumptions(
        eta_l1_default=float(tb_ov.get("eta_l1", {}).get("default", 0.85)),
        eta_l1_low=float(tb_ov.get("eta_l1", {}).get("low", 0.75)),
        eta_l1_high=float(tb_ov.get("eta_l1", {}).get("high", 0.95)),
        ddr_n_outstanding_default=int(tb_ov.get("ddr_n_outstanding", {}).get("default", 16)),
        ddr_n_outstanding_low=int(tb_ov.get("ddr_n_outstanding", {}).get("low", 8)),
        ddr_n_outstanding_high=int(tb_ov.get("ddr_n_outstanding", {}).get("high", 32)),
        ddr_req_bytes_default=int(tb_ov.get("ddr_default_req_bytes", {}).get("default", 8192)),
        tae_op_startup_cycles=int(tb_ov.get("tae_op_startup_cycles", {}).get("default", 64)),
        tae_op_teardown_cycles=int(tb_ov.get("tae_op_teardown_cycles", {}).get("default", 32)),
        tae_k_split_drain_cycles=int(tb_ov.get("tae_k_split_drain_cycles", {}).get("default", 49)),
    )

    tae_eff = TaeEfficiencyModel(
        mac_rows=int(tae["mac_rows"]),
        mac_cols=int(tae["mac_cols"]),
        small_dim_threshold=int(tae_ov.get("small_dim_threshold", 32)),
        k_align_8bit=int(tae_ov.get("k_align_8bit", 64)),
        m_align_slice=int(tae_ov.get("m_align_slice", 16)),
        k_split_drain_cycles=int(tae_ov.get("k_split_drain_cycles", 49)),
    )

    hsu_groups = {
        k: tuple(v)
        for k, v in hsu_ov.get(
            "dispatch_groups",
            {
                "G0": ["LDMA0", "LDMA1", "TRANS"],
                "G1": ["MDMA0", "MDMA1", "MDMA2", "MDMA3"],
                "G2": ["TAE0", "TAE1", "TAE2", "TAE3", "DVE"],
                "G3": ["VAE0", "VAE1", "VAE2", "VAE3"],
            },
        ).items()
    }
    raw_masks = hsu_ov.get(
        "broadcast_masks", {"A": "0x0007", "B": "0x0078", "C": "0x0780", "D": "0xF000"}
    )
    hsu_masks = {k: int(str(v), 0) for k, v in raw_masks.items()}
    hsu_spec = HsuSpec(
        dispatch_groups=hsu_groups,
        broadcast_masks=hsu_masks,
        dve_single_mask=int(str(hsu_ov.get("non_broadcast_dve_mask", "0x0800")), 0),
        engine_id_masks=dict(parsed["hsu_enum"]),
    )

    esu_spec = EsuSpec(
        num_counters=int(esu_ov.get("num_counters", 16)),
        counter_bits=int(esu_ov.get("counter_bits", 16)),
        vae_bypass_operator_modes=(int(vae_ov.get("fa_operator_mode_bypass_esu", 5)),),
    )

    return HardwarePerformanceIR(
        profile_id=str(overlay.get("profile_id", profile_id)),
        display_name=display_name,
        deployment_status=DeploymentStatus(str(overlay.get("deployment_status", "CONFIRMED"))),
        evidence_type=EvidenceType(str(overlay.get("evidence_type", "SPEC"))),
        hw_cfg_commit_sha=str(parsed["commit_sha"]),
        hw_cfg_source_path=str(parsed["source_path"]),
        hw_cfg_files_sha256=dict(parsed["files_sha256"]),
        theoretical_peak=theoretical_peak,
        configured_spec=configured_spec,
        measured_effective=measured_effective,
        tier_b_assumptions=tier_b,
        tae_efficiency=tae_eff,
        hsu_spec=hsu_spec,
        esu_spec=esu_spec,
        address_map_regions=dict(parsed["address_map_regions"]),
        pending_items=pending_items,
        reference_only=is_ref_only,
    )


def verify_snapshot_matches_live_repo(
    live_repo_dir: Path,
    snapshot_dir: Path | None = None,
) -> dict[str, bool]:
    """Verify byte-level SHA-256 parity between locked snapshot fixture and live hw_cfg repo."""
    snap = snapshot_dir or _default_snapshot_dir()
    live_files = _resolve_hw_cfg_files(live_repo_dir)
    snap_files = _resolve_hw_cfg_files(snap)
    results: dict[str, bool] = {}
    for name in sorted(live_files.keys()):
        results[name] = sha256_bytes(live_files[name].read_bytes()) == sha256_bytes(snap_files[name].read_bytes())
    return results


def run_hw_cfg_baseline_check(live_repo_dir: Path) -> HwCfgBaselineCheckResult:
    """Execute read-only hw_cfg tools/check.sh and verify 51-test baseline integrity."""
    check_script = live_repo_dir / "tools" / "check.sh"
    if not check_script.exists():
        raise HwCfgAdapterError(f"tools/check.sh not found in {live_repo_dir}")
    commit_sha = subprocess.check_output(
        ["git", "-C", str(live_repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    proc = subprocess.run(
        ["bash", str(check_script)],
        cwd=str(live_repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    m_ran = re.search(r"Ran\s+(\d+)\s+tests", combined)
    m_skip = re.search(r"skipped=(\d+)", combined)
    tests_run = int(m_ran.group(1)) if m_ran else 0
    skipped = int(m_skip.group(1)) if m_skip else 0
    passed = proc.returncode == 0 and tests_run == 51 and "OK" in combined
    return HwCfgBaselineCheckResult(
        passed=passed,
        tests_run=tests_run,
        skipped=skipped,
        commit_sha=commit_sha,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
