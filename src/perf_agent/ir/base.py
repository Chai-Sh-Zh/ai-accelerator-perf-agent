"""Shared enums, canonical serialization, hashing, and evidence primitives."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

EPS_REL: float = 1e-9
HW_CFG_PINNED_COMMIT_SHA: str = "783b5578f7718ab1a3d2bd39b99fb2851df2a0b5"


class RunMode(str, Enum):
    OFFICIAL = "official"
    SCENARIO = "scenario"


class SolverMode(str, Enum):
    PHYSICS_STRICT = "physics-strict"
    V6_COMPAT = "v6-compat"


class ResultVerdict(str, Enum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    INVALID = "INVALID"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DeploymentStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    CANDIDATE = "CANDIDATE"
    CONFLICTED = "CONFLICTED"
    UNKNOWN = "UNKNOWN"


class EvidenceType(str, Enum):
    SPEC = "SPEC"
    SPEC_DERIVED = "SPEC(derived)"
    ANALYTICAL_DERIVATION = "ANALYTICAL_DERIVATION"
    ESTIMATED = "ESTIMATED"
    ASSUMED = "ASSUMED"
    MEASURED = "MEASURED"
    TBD = "TBD"
    CONFLICTED = "CONFLICTED"


class CoverageTag(str, Enum):
    ANCHORED = "anchored"
    INTERPOLATED = "interpolated"
    REF_ALIGNED_ONLY = "ref_aligned_only"
    EXTRAPOLATED = "extrapolated"


class OptimalityLevel(str, Enum):
    EXACT_GLOBAL = "EXACT_GLOBAL"
    EXACT_WITHIN_SUBSPACE = "EXACT_WITHIN_SUBSPACE"
    HEURISTIC_BEST_FOUND = "HEURISTIC_BEST_FOUND"
    SINGLE_POLICY = "SINGLE_POLICY"


class ExecutionPhase(str, Enum):
    PREFILL = "prefill"
    CHUNKED_PREFILL = "chunked_prefill"
    DECODE = "decode"
    VISION_ENCODE = "vision_encode"


class ResidencyState(str, Enum):
    MATERIALIZED_DDR = "materialized_ddr"
    RESIDENT_L1 = "resident_l1"
    FUSED_ONLINE_FIFO = "fused_online_fifo"
    IN_PLACE_L1 = "in_place_l1"


class EngineType(str, Enum):
    TAE = "TAE"
    VAE = "VAE"
    DVE = "DVE"
    LDMA0 = "LDMA0"
    LDMA1 = "LDMA1"
    MDMA0 = "MDMA0"
    MDMA1 = "MDMA1"
    MDMA2 = "MDMA2"
    MDMA3 = "MDMA3"
    TRANS = "TRANS"
    HSU = "HSU"
    ESU = "ESU"
    RVV = "RVV"


class MemorySpace(str, Enum):
    DDR = "DDR"
    L1 = "L1"
    L0 = "L0"
    SCALE_SRAM = "SCALE_SRAM"
    ONLINE_FIFO = "ONLINE_FIFO"


class QuantFormat(str, Enum):
    W4A4 = "W4A4"
    W4A8 = "W4A8"
    W4A16_RAW = "W4A16_RAW"
    W4A16_G128_SCALE = "W4A16_G128_SCALE"
    W4A16_G128_SCALE_ZP = "W4A16_G128_SCALE_ZP"
    W4A16_MX32 = "W4A16_MX32"
    W4A16_NV16 = "W4A16_NV16"
    W8A8 = "W8A8"
    W8A16 = "W8A16"
    W16A16 = "W16A16"

    @property
    def weight_bytes_per_param(self) -> float:
        mapping = {
            QuantFormat.W4A4: 0.5,
            QuantFormat.W4A8: 0.5,
            QuantFormat.W4A16_RAW: 0.5,
            QuantFormat.W4A16_G128_SCALE: 0.515625,
            QuantFormat.W4A16_G128_SCALE_ZP: 0.53125,
            QuantFormat.W4A16_MX32: 0.53125,
            QuantFormat.W4A16_NV16: 0.5625,
            QuantFormat.W8A8: 1.0,
            QuantFormat.W8A16: 1.0,
            QuantFormat.W16A16: 2.0,
        }
        return mapping[self]

    @property
    def raw_weight_bytes_per_param(self) -> float:
        if self in {
            QuantFormat.W4A4,
            QuantFormat.W4A8,
            QuantFormat.W4A16_RAW,
            QuantFormat.W4A16_G128_SCALE,
            QuantFormat.W4A16_G128_SCALE_ZP,
            QuantFormat.W4A16_MX32,
            QuantFormat.W4A16_NV16,
        }:
            return 0.5
        if self in {QuantFormat.W8A8, QuantFormat.W8A16}:
            return 1.0
        return 2.0

    @property
    def scale_bytes_per_param(self) -> float:
        return self.weight_bytes_per_param - self.raw_weight_bytes_per_param

    @property
    def act_bytes_per_elem(self) -> float:
        if self == QuantFormat.W4A4:
            return 0.5
        if self in {QuantFormat.W4A8, QuantFormat.W8A8}:
            return 1.0
        return 2.0

    @property
    def tae_peak_key(self) -> str:
        if self == QuantFormat.W4A4:
            return "w4a4"
        if self == QuantFormat.W4A8:
            return "w4a8"
        if self in {
            QuantFormat.W4A16_RAW,
            QuantFormat.W4A16_G128_SCALE,
            QuantFormat.W4A16_G128_SCALE_ZP,
            QuantFormat.W4A16_MX32,
            QuantFormat.W4A16_NV16,
        }:
            return "w4a16"
        if self == QuantFormat.W8A8:
            return "w8a8"
        if self == QuantFormat.W8A16:
            return "w8a16"
        return "w16a16"

    @property
    def is_hw_block_quant(self) -> bool:
        return self in {QuantFormat.W4A16_MX32, QuantFormat.W4A16_NV16}

    @property
    def scale_group_size(self) -> int | None:
        if self in {QuantFormat.W4A16_G128_SCALE, QuantFormat.W4A16_G128_SCALE_ZP}:
            return 128
        if self == QuantFormat.W4A16_MX32:
            return 32
        if self == QuantFormat.W4A16_NV16:
            return 16
        return None


class BottleneckLabel(str, Enum):
    COMPUTE_TENSOR = "Compute-Tensor"
    COMPUTE_VECTOR_SFU = "Compute-Vector/SFU"
    PIPELINE_BOUNDARY = "Pipeline-Boundary (Startup/End)"
    STEADY_DDR_WEIGHT = "Steady-DDR-Weight"
    STEADY_DDR_KV = "Steady-DDR-KV"
    STEADY_L1L0 = "Steady-L1L0"
    SRAM_CAPACITY_RETILE = "SRAM-Capacity-Retile"
    LOAD_IMBALANCE_ALIGNMENT = "Load-Imbalance/Alignment"
    HSU_LAUNCH_SYNC = "HSU/Launch-Sync"
    DISPATCH_LAYOUT_OVERHEAD = "Dispatch/Layout-Overhead"


class StateName(str, Enum):
    CREATED = "Created"
    PLANNING = "Planning"
    WAITING_FOR_INPUT = "WaitingForInput"
    EXECUTING = "Executing"
    VALIDATING = "Validating"
    REVISING = "Revising"
    DELIVERING = "Delivering"
    TERMINATED = "Terminated"


class ColdFetchReason(str, Enum):
    NONE = "none"
    PROLOGUE_COLD_FETCH = "prologue_cold_fetch"
    INDIRECT_DEREF_COLD_FETCH = "indirect_deref_cold_fetch"


@dataclass(frozen=True)
class IntervalBound:
    low: float
    high: float
    nominal: float | None = None
    unit: str = "cycles"
    parameter: str = ""

    def __post_init__(self) -> None:
        if self.low > self.high + EPS_REL:
            raise ValueError(f"IntervalBound low ({self.low}) > high ({self.high})")


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    metric_name: str
    value: float | int | str | None
    unit: str
    evidence_type: EvidenceType
    source: str
    formula: str = ""
    commit_sha: str = HW_CFG_PINNED_COMMIT_SHA
    coverage_tag: CoverageTag = CoverageTag.REF_ALIGNED_ONLY
    interval: IntervalBound | None = None
    notes: str = ""


@dataclass(frozen=True)
class ConstraintDiagnostic:
    code: str
    subsystem: str
    message: str
    observed: float | int | str
    limit: float | int | str
    unit: str = ""
    op_id: str = ""
    auto_fixable: bool = False
    remediation: str = ""


@dataclass(frozen=True)
class UnresolvedItem:
    item_id: str
    subsystem: str
    status: str  # "TBD" | "CONFLICTED" | "MISSING_TIER_C"
    description: str
    interval: IntervalBound | None = None
    override_key: str = ""
    override_applied: bool = False
    override_value: float | int | str | bool | None = None


def to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and special floats to deterministic JSON types."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return to_serializable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(x) for x in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return "+inf" if obj > 0 else "-inf"
        if math.isnan(obj):
            raise ValueError("NaN is strictly forbidden in deterministic IR serialization")
        if obj == 0.0:
            return 0.0
        return round(obj, 12)
    return obj


def canonical_json(obj: Any, indent: int | None = 2) -> str:
    """Emit byte-deterministic JSON with sorted keys and strict NaN prohibition."""
    data = to_serializable(obj)
    if indent is None:
        return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return json.dumps(data, sort_keys=True, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj, indent=None).encode("utf-8"))


def mint_evidence_id(namespace: str, metric_name: str, payload: Any) -> str:
    """Deterministically mint an evidence_id purely from structured engine inputs."""
    digest = sha256_obj({"ns": namespace, "metric": metric_name, "payload": payload})[:12]
    safe_ns = "".join(ch if ch.isalnum() else "_" for ch in namespace).lower()
    safe_metric = "".join(ch if ch.isalnum() else "_" for ch in metric_name).lower()
    return f"ev_{safe_ns}_{safe_metric}_{digest}"


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in {"null", "Null", "NULL", "~"}:
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s in {"true", "True", "TRUE"}:
        return True
    if s in {"false", "False", "FALSE"}:
        return False
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in inner.split(",")]
    try:
        if s.startswith(("0x", "0X")):
            return int(s, 16)
        if "." in s or "e" in s or "E" in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _strip_yaml_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def _stdlib_load_yaml(text: str) -> dict[str, Any]:
    """Zero-dependency YAML subset parser supporting nested mappings, lists, and inline arrays."""
    raw_lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        raw_lines.append((indent, cleaned.lstrip(" ")))

    def _parse_block(start: int, base_indent: int) -> tuple[Any, int]:
        if start >= len(raw_lines):
            return {}, start
        if raw_lines[start][1].startswith("- "):
            items: list[Any] = []
            i = start
            while i < len(raw_lines) and raw_lines[i][0] == base_indent and raw_lines[i][1].startswith("- "):
                rest = raw_lines[i][1][2:].strip()
                if ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                    k, v = rest.split(":", 1)
                    item_dict: dict[str, Any] = {k.strip(): _parse_yaml_scalar(v) if v.strip() else None}
                    i += 1
                    if i < len(raw_lines) and raw_lines[i][0] > base_indent:
                        sub_val, i = _parse_block(i, raw_lines[i][0])
                        if isinstance(sub_val, dict):
                            item_dict.update(sub_val)
                    items.append(item_dict)
                else:
                    items.append(_parse_yaml_scalar(rest))
                    i += 1
            return items, i

        mapping: dict[str, Any] = {}
        i = start
        while i < len(raw_lines) and raw_lines[i][0] == base_indent:
            line = raw_lines[i][1]
            if line.startswith("- "):
                break
            k, sep, v = line.partition(":")
            if not sep:
                raise ValueError(f"Invalid YAML line: {line!r}")
            key = k.strip().strip('"').strip("'")
            val_s = v.strip()
            if val_s:
                mapping[key] = _parse_yaml_scalar(val_s)
                i += 1
            else:
                i += 1
                if i < len(raw_lines) and raw_lines[i][0] > base_indent:
                    sub, i = _parse_block(i, raw_lines[i][0])
                    mapping[key] = sub
                else:
                    mapping[key] = None
        return mapping, i

    root, _ = _parse_block(0, raw_lines[0][0] if raw_lines else 0)
    if not isinstance(root, dict):
        raise ValueError(f"Expected mapping at YAML root, got {type(root).__name__}")
    return root


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file using PyYAML if available, falling back to zero-dependency stdlib YAML parser."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text)
    except ModuleNotFoundError:
        loaded = _stdlib_load_yaml(text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping at root of {path}, got {type(loaded).__name__}")
    return loaded


@dataclass
class EvidenceRegistry:
    """Deterministic registry of minted EvidenceRecords (Gate 1 backing store)."""

    records: dict[str, EvidenceRecord] = field(default_factory=dict)

    def register(
        self,
        *,
        namespace: str,
        metric_name: str,
        value: float | int | str | None,
        unit: str,
        evidence_type: EvidenceType,
        source: str,
        formula: str = "",
        commit_sha: str = HW_CFG_PINNED_COMMIT_SHA,
        coverage_tag: CoverageTag = CoverageTag.REF_ALIGNED_ONLY,
        interval: IntervalBound | None = None,
        notes: str = "",
    ) -> EvidenceRecord:
        ev_id = mint_evidence_id(
            namespace,
            metric_name,
            {
                "value": value,
                "unit": unit,
                "type": evidence_type.value,
                "source": source,
                "formula": formula,
                "interval": to_serializable(interval) if interval else None,
            },
        )
        rec = EvidenceRecord(
            evidence_id=ev_id,
            metric_name=metric_name,
            value=value,
            unit=unit,
            evidence_type=evidence_type,
            source=source,
            formula=formula,
            commit_sha=commit_sha,
            coverage_tag=coverage_tag,
            interval=interval,
            notes=notes,
        )
        self.records[ev_id] = rec
        return rec

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        return self.records.get(evidence_id)

    def ordered_records(self) -> list[EvidenceRecord]:
        return [self.records[k] for k in sorted(self.records.keys())]
