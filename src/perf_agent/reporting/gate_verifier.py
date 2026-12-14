"""Gate 1 (Zero-LLM-Math) and Gate 3 (Narrative / Optimality / Watermark / Scope Gate) verifiers."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from perf_agent.ir.base import (
    CoverageTag,
    EvidenceRecord,
    OptimalityLevel,
    RunMode,
)
from perf_agent.ir.result_evidence import (
    GateCheckResult,
    NarrativePayload,
    OperatorResult,
)

# Phrases forbidden when optimality_level != EXACT_GLOBAL (unless explicitly negated)
_GLOBAL_OPT_PATTERNS = (
    re.compile(r"(?<!非)(?<!不是)(?<!并非)(?:全局最优|唯一最优解|理论最佳映射)"),
    re.compile(r"(?<!not\s)(?<!non-)\b(?:global\s+optimum|globally\s+optimal|provably\s+optimal)\b", re.I),
)

# Phrases forbidden when run_mode == SCENARIO or scenario_watermark == True
_OFFICIAL_SIGNOFF_PATTERNS = (
    re.compile(r"(?:官方签字|官方基线结论|已正式冻结结论|正式签字放行)"),
    re.compile(r"\b(?:official\s+sign[- ]?off|official\s+baseline\s+conclusion|formally\s+signed\s+off)\b", re.I),
)

# Scope Gate (AD-4): Hardware expansion / PPA-E / Area / Energy / Hardware Pareto forbidden in recommendations
_SCOPE_GATE_FORBIDDEN_PATTERNS = (
    re.compile(r"(?:扩容\s*L[01]|增加\s*DDR\s*带宽|增大\s*SRAM|硬件扩容|面积评估|功耗优化|硬件选型\s*Pareto)"),
    re.compile(
        r"\b(?:areaCost|areaParts|estimateEnergy|ENERGY_PROXY_DEFAULTS|generateParetoCandidates|"
        r"paretoSceneObjective|hardware\s+expansion|expand\s+L[01]|increase\s+DDR\s+bandwidth|"
        r"power\s+budget|silicon\s+area|PPA-E)\b",
        re.I,
    ),
)

# Claiming anchored / silicon-verified when coverage_tag is ref_aligned_only or extrapolated
_FALSE_ANCHORED_PATTERNS = (
    re.compile(r"(?:已获硅后实测验证|已完成实测锚定|硅前\s*RTL\s*已锚定)"),
    re.compile(r"\b(?:silicon[- ]verified|hardware[- ]anchored)\b", re.I),
)

# Allowed software recommendation action types (AD-4)
ALLOWED_SOFTWARE_ACTION_TYPES = frozenset(
    {"tiling", "fusion", "scheduling", "kv_layout", "dtype_quant", "profiling"}
)

# Structural / identifier tokens containing digits that are NOT quantitative claims
_IDENTIFIER_STRIP_PATTERNS = (
    re.compile(r"\b0x[0-9a-fA-F_']+\b"),
    # Strip commit SHAs / hex hashes ONLY when containing BOTH at least one hex letter [a-fA-F] and one digit [0-9]
    # Pure decimal numbers (e.g. 99999999) are NEVER stripped as SHAs.
    re.compile(r"\b(?=[0-9a-fA-F]{8,40}\b)(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*[0-9])[0-9a-fA-F]{8,40}\b"),
    re.compile(r"\bev_[A-Za-z0-9_]+\b"),  # evidence IDs
    re.compile(r"\bop_[A-Za-z0-9_]+\b"),  # operator IDs (e.g. op_01_q_proj)
    re.compile(r"\brun_[0-9a-fA-F]+\b"),  # run IDs
    re.compile(r"\b(?:L0|L1|L2|L3|L4|G0|G1|G2|G3|S0|S1|S2|S3|M1|F1|F2|F3|F4|F5|F6|F7)\b"),
    re.compile(r"\b(?:W4A4|W4A8|W4A16|W8A8|W8A16|W16A16|FP16|BF16|FP32|INT4|INT8|INT16|MX-32|NV-16)\b", re.I),
    re.compile(r"\b(?:MDMA[0-3]|LDMA[0-1]|TAE[0-3]|VAE[0-3]|NPU-A1|MiniCPM5-15B-A2\.5B|v6-compat)\b", re.I),
    re.compile(r"\b(?:Phase\s*\d+[A-Z]?|Gate\s*[1-4]|Tier\s*[0-4A-C]|Layer\s*\d+|Step\s*\d+|7-step|8-state)\b", re.I),
    re.compile(r"\b(?:4-Slice|2-Slice|1-Core|16-bit|32-bit|64-bit)\b", re.I),
    re.compile(r"\bg=\d+\b", re.I),
    re.compile(r"\bmode=\d+\b", re.I),
    re.compile(r"\bN[01]\b"),
    re.compile(r"(?:第\s*\d+\s*步|阶段\s*\d+[A-Z]?|\d+\s*步瀑布|\d+\s*态状态机|\d+\s*道门禁|\d+\s*个\s*Slice)"),
)

_UNIT_DIMENSION: dict[str, str] = {
    "cycles": "cycles",
    "cyc": "cycles",
    "c": "cycles",
    "ki": "binary_scale",
    "k": "binary_scale",
    "mi": "binary_scale",
    "m": "binary_scale",
    "s": "time",
    "ms": "time",
    "us": "time",
    "µs": "time",
    "μs": "time",
    "ns": "time",
    "b": "bytes",
    "byte": "bytes",
    "bytes": "bytes",
    "kb": "bytes",
    "kib": "bytes",
    "mb": "bytes",
    "mib": "bytes",
    "gb": "bytes",
    "gib": "bytes",
    "b/c": "bandwidth",
    "b/cycle": "bandwidth",
    "byte/c": "bandwidth",
    "byte/cycle": "bandwidth",
    "bytes/c": "bandwidth",
    "bytes/cycle": "bandwidth",
    "b/s": "bandwidth",
    "byte/s": "bandwidth",
    "bytes/s": "bandwidth",
    "kb/s": "bandwidth",
    "mb/s": "bandwidth",
    "gb/s": "bandwidth",
    "%": "ratio",
    "pp": "ratio",
    "ratio": "ratio",
    "x": "multiplier",
    "×": "multiplier",
    "tops": "tops",
    "mac/c": "mac_per_cycle",
    "mac/b": "mac_per_byte",
    "op/b": "op_per_byte",
    "tok/s": "tok_per_s",
    "": "unitless",
}

_TIME_TO_SECONDS: dict[str, float] = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ns": 1e-9,
}

_BYTES_SCALE: dict[str, float] = {
    "b": 1.0,
    "byte": 1.0,
    "bytes": 1.0,
    "kb": 1e3,
    "kib": 1024.0,
    "mb": 1e6,
    "mib": 1024.0 * 1024.0,
    "gb": 1e9,
    "gib": float(1024**3),
}

_BINARY_SCALE: dict[str, float] = {
    "ki": 1024.0,
    "k": 1024.0,
    "mi": 1024.0 * 1024.0,
    "m": 1024.0 * 1024.0,
}

_CATEGORY_ALLOWED_DIMS: dict[str, frozenset[str]] = {
    "latency": frozenset({"cycles", "time"}),
    "cycles": frozenset({"cycles", "time"}),
    "bandwidth": frozenset({"bandwidth"}),
    "traffic": frozenset({"bytes"}),
    "memory": frozenset({"bytes"}),
    "capacity": frozenset({"bytes"}),
    "utilization": frozenset({"ratio", "cycles", "time"}),
}

_BANDWIDTH_TEXT_RE = re.compile(r"(?:\bbandwidth\b|带宽)", re.I)
_LATENCY_TEXT_RE = re.compile(r"(?:\blatency\b|\btotal\s+cycles\b|总周期|时延|延迟)", re.I)
_MEMORY_TEXT_RE = re.compile(
    r"(?:\b(?:memory\s+footprint|buffer\s+footprint|memory\s+traffic|traffic\s+volume)\b|显存占用|内存占用|搬运量)",
    re.I,
)
_UTIL_TEXT_RE = re.compile(r"(?:\b(?:mac\s+)?utilization\b|利用率)", re.I)

# Automatically derive longest-first known-unit alternation from _UNIT_DIMENSION so extractor & verifier never drift.
_KNOWN_UNITS_PATTERN = "|".join(
    re.escape(u) for u in sorted((k for k in _UNIT_DIMENSION if k), key=len, reverse=True)
)

# Quantitative number extractor: captures optional sign, decimals, scientific notation (e.g. 1e9),
# known units (spaced or tight), and arbitrary tight unit suffixes (e.g. 999999us, 999999B, 1234tok/s).
_QUANT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    rf"(?:\s*({_KNOWN_UNITS_PATTERN})(?![A-Za-z0-9_/])"
    r"|([A-Za-zµμ/]+)(?![A-Za-z0-9_/]))?",
    re.I,
)


@dataclass(frozen=True)
class ExtractedNumericToken:
    raw: str
    value: float
    unit: str
    decimals: int
    is_scientific: bool = False


def extract_numeric_claims(text: str) -> list[ExtractedNumericToken]:
    """Extract quantitative numeric claims from narrative text after stripping hardware/spec identifiers."""
    scrubbed = text.replace("\u2212", "-").replace("\uff0d", "-")
    for pat in _IDENTIFIER_STRIP_PATTERNS:
        scrubbed = pat.sub(" ", scrubbed)

    tokens: list[ExtractedNumericToken] = []
    for m in _QUANT_NUM_RE.finditer(scrubbed):
        num_str = m.group(1).replace(",", "")
        unit = (m.group(2) or m.group(3) or "").strip()
        try:
            val = float(num_str)
        except ValueError:
            continue
        is_sci = ("e" in num_str) or ("E" in num_str)
        if is_sci:
            mantissa = num_str.lower().split("e", 1)[0]
            decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        else:
            decimals = len(num_str.split(".")[1]) if "." in num_str else 0
        tokens.append(
            ExtractedNumericToken(
                raw=m.group(0).strip(),
                value=val,
                unit=unit,
                decimals=decimals,
                is_scientific=is_sci,
            )
        )
    return tokens


def _candidate_numeric_values(rec: EvidenceRecord) -> list[float]:
    """Expand an EvidenceRecord's scalar or interval values into canonical numeric forms."""
    vals: list[float] = []
    if isinstance(rec.value, (int, float)) and not isinstance(rec.value, bool):
        vals.append(float(rec.value))
    if rec.interval is not None:
        vals.extend([rec.interval.low, rec.interval.high])
        if rec.interval.nominal is not None:
            vals.append(rec.interval.nominal)
    return vals


def _unit_dim(unit: str) -> str:
    return _UNIT_DIMENSION.get(unit.strip().lower(), "unknown")


def _token_matches_evidence(
    tok: ExtractedNumericToken,
    recs: list[EvidenceRecord],
    *,
    clock_ghz: float = 1.0,
) -> bool:
    """Verify whether an extracted number strictly matches any cited EvidenceRecord with dimensional compatibility."""
    unit_low = tok.unit.strip().lower()
    tok_dim = _unit_dim(unit_low)
    if tok_dim == "unknown":
        return False

    if tok.is_scientific:
        half_ulp = max(1e-9, abs(tok.value) * (0.5 * (10.0 ** (-tok.decimals)) if tok.decimals > 0 else 1e-9))
    else:
        half_ulp = 0.5 * (10.0 ** (-tok.decimals)) + 1e-9

    cycles_per_second = clock_ghz * 1e9

    for rec in recs:
        rec_unit_low = rec.unit.strip().lower()
        rec_dim = _unit_dim(rec_unit_low)
        ev_vals = [v for v in _candidate_numeric_values(rec) if not (math.isnan(v) or math.isinf(v))]
        if not ev_vals:
            continue

        if tok_dim == "ratio":
            is_ratio_rec = rec_dim == "ratio" or (
                rec_dim == "unitless"
                and any(k in rec.metric_name.lower() for k in ("pct", "util", "eta", "ratio", "eff"))
            )
            if not is_ratio_rec:
                continue
            tol = max(0.01 + 1e-9, half_ulp)
            for ev_val in ev_vals:
                if rec_unit_low in {"%", "pp"}:
                    if abs(tok.value - ev_val) <= tol:
                        return True
                elif abs(tok.value / 100.0 - ev_val) <= (tol / 100.0) or abs(tok.value - ev_val) <= tol:
                    return True

        elif tok_dim == "time":
            tok_sec = tok.value * _TIME_TO_SECONDS[unit_low]
            tol_sec = half_ulp * _TIME_TO_SECONDS[unit_low]
            if rec_dim == "time":
                rec_scale = _TIME_TO_SECONDS[rec_unit_low]
                for ev_val in ev_vals:
                    if abs(tok_sec - ev_val * rec_scale) <= tol_sec + 1e-12:
                        return True
            elif rec_dim == "cycles":
                tok_cyc = tok_sec * cycles_per_second
                tol_cyc = tol_sec * cycles_per_second + 1e-6
                for ev_val in ev_vals:
                    if abs(tok_cyc - ev_val) <= tol_cyc:
                        return True

        elif tok_dim == "bytes":
            if rec_dim != "bytes":
                continue
            tok_b = tok.value * _BYTES_SCALE[unit_low]
            tol_b = half_ulp * _BYTES_SCALE[unit_low] + 1e-6
            rec_scale = _BYTES_SCALE[rec_unit_low]
            for ev_val in ev_vals:
                if abs(tok_b - ev_val * rec_scale) <= tol_b:
                    return True

        elif tok_dim == "binary_scale":
            if rec_dim not in {"cycles", "bytes", "unitless", "binary_scale"}:
                continue
            scale = _BINARY_SCALE[unit_low]
            if rec_dim == "bytes":
                rec_scale = _BYTES_SCALE[rec_unit_low]
            elif rec_dim == "binary_scale":
                rec_scale = _BINARY_SCALE[rec_unit_low]
            else:
                rec_scale = 1.0
            for ev_val in ev_vals:
                ev_canon = ev_val * rec_scale
                if abs(tok.value * scale - ev_canon) <= (half_ulp * scale + 1e-6):
                    return True

        elif tok_dim == "cycles":
            if rec_dim == "cycles":
                for ev_val in ev_vals:
                    if abs(tok.value - ev_val) <= (half_ulp + 1e-6):
                        return True
            elif rec_dim == "time":
                rec_scale = _TIME_TO_SECONDS[rec_unit_low]
                for ev_val in ev_vals:
                    ev_cyc = ev_val * rec_scale * cycles_per_second
                    if abs(tok.value - ev_cyc) <= (half_ulp + 1e-6):
                        return True

        elif tok_dim == "bandwidth":
            if rec_dim != "bandwidth":
                continue

            def _bw_to_bytes_per_sec(val: float, u: str) -> float:
                if u in {"b/c", "b/cycle", "byte/c", "byte/cycle", "bytes/c", "bytes/cycle"}:
                    return val * cycles_per_second
                if u == "gb/s":
                    return val * 1e9
                if u == "mb/s":
                    return val * 1e6
                if u == "kb/s":
                    return val * 1e3
                return val  # b/s, byte/s, bytes/s

            tok_bps = _bw_to_bytes_per_sec(tok.value, unit_low)
            tol_bps = _bw_to_bytes_per_sec(half_ulp, unit_low) + 1e-3
            for ev_val in ev_vals:
                ev_bps = _bw_to_bytes_per_sec(ev_val, rec_unit_low)
                if abs(tok_bps - ev_bps) <= tol_bps:
                    return True

        elif tok_dim == "multiplier":
            is_mult_rec = rec_dim == "multiplier" or (
                rec_dim == "unitless"
                and any(k in rec.metric_name.lower() for k in ("margin", "ratio", "speedup", "factor"))
            )
            if not is_mult_rec:
                continue
            for ev_val in ev_vals:
                if abs(tok.value - ev_val) <= (half_ulp + 1e-6):
                    return True

        elif tok_dim == "unitless":
            for ev_val in ev_vals:
                if abs(tok.value - ev_val) <= (half_ulp + 1e-6):
                    return True

        else:
            # Specific rate dimensions (TOPS, MAC/c, MAC/B, OP/B, tok/s) require exact dimension match
            if rec_dim != tok_dim:
                continue
            for ev_val in ev_vals:
                if abs(tok.value - ev_val) <= (half_ulp + 1e-6):
                    return True

    return False


def verify_gate1_zero_llm_math(
    narrative: NarrativePayload,
    evidence_map: dict[str, EvidenceRecord],
) -> GateCheckResult:
    """Gate 1: Every narrative claim/recommendation must bind strictly to engine-minted evidence_ids."""
    violations: list[str] = []
    for claim in narrative.diagnosis_claims:
        if not claim.evidence_ids:
            violations.append(f"Gate1[{claim.claim_id}]: missing evidence_id binding.")
            continue
        missing = [eid for eid in claim.evidence_ids if eid not in evidence_map]
        if missing:
            violations.append(f"Gate1[{claim.claim_id}]: unknown/fabricated evidence_ids {missing}.")
    for rec in narrative.recommendations:
        if not rec.evidence_ids:
            violations.append(f"Gate1[{rec.rec_id}]: recommendation missing evidence_id binding.")
            continue
        missing = [eid for eid in rec.evidence_ids if eid not in evidence_map]
        if missing:
            violations.append(f"Gate1[{rec.rec_id}]: unknown/fabricated evidence_ids {missing}.")
    return GateCheckResult(gate_id="Gate1_ZeroLLMMath", passed=len(violations) == 0, violations=tuple(violations))


_NON_MAC_TERM_RE = re.compile(
    r"\b(?:VAE|VAEC|TRANS|RVV|SiLU|RMSNorm|Softmax|RoPE|Sigmoid)\b",
    re.I,
)


def verify_gate3_narrative(
    *,
    narrative: NarrativePayload,
    evidence_map: dict[str, EvidenceRecord],
    optimality_level: OptimalityLevel,
    run_mode: RunMode,
    scenario_watermark: bool,
    coverage_tag: CoverageTag,
    operator_results: tuple[OperatorResult, ...] = (),
    clock_ghz: float = 1.0,
) -> GateCheckResult:
    """Gate 3: Verify numeric fidelity, evidence binding, optimality claims, scenario watermark, and Scope Gate."""
    violations: list[str] = []
    non_mac_op_ids = {op.op_id for op in operator_results if not op.is_mac_op}
    non_mac_ev_ids = {
        eid for op in operator_results if not op.is_mac_op for eid in op.evidence_ids.values()
    }
    all_ops_non_mac = bool(operator_results) and all(not op.is_mac_op for op in operator_results)

    all_items: list[tuple[str, str, tuple[str, ...], bool, str]] = [
        (c.claim_id, c.text, c.evidence_ids, False, c.category) for c in narrative.diagnosis_claims
    ] + [
        (r.rec_id, r.text, r.evidence_ids, True, r.action_type) for r in narrative.recommendations
    ]

    for item_id, text, eids, is_rec, action_or_cat in all_items:
        if not eids:
            violations.append(f"Gate3[{item_id}]: missing evidence_id.")
            cited_recs: list[EvidenceRecord] = []
        else:
            missing = [eid for eid in eids if eid not in evidence_map]
            if missing:
                violations.append(f"Gate3[{item_id}]: invalid evidence_ids {missing}.")
            cited_recs = [evidence_map[eid] for eid in eids if eid in evidence_map]

        # 1. Numeric fidelity & dimensional / metric-category binding against cited evidence_ids
        if cited_recs:
            extracted_tokens = extract_numeric_claims(text)
            for tok in extracted_tokens:
                if not _token_matches_evidence(tok, cited_recs, clock_ghz=clock_ghz):
                    violations.append(
                        f"Gate3[{item_id}]: ungrounded, cross-dimension, or mismatched numeric claim {tok.raw!r} "
                        f"for cited evidence {list(eids)}."
                    )
            cited_dims = {_unit_dim(rec.unit) for rec in cited_recs}
            if not is_rec:
                cat_key = action_or_cat.strip().lower()
                allowed_dims = _CATEGORY_ALLOWED_DIMS.get(cat_key)
                if allowed_dims is not None and not (cited_dims & allowed_dims):
                    violations.append(
                        f"Gate3[{item_id}]: claim category {action_or_cat!r} is incompatible with cited "
                        f"evidence dimensions {sorted(cited_dims)} ({list(eids)})."
                    )
            if (
                extracted_tokens
                and _BANDWIDTH_TEXT_RE.search(text)
                and "bandwidth" not in cited_dims
                and not any(
                    any(k in rec.metric_name.lower() for k in ("bw", "bandwidth")) for rec in cited_recs
                )
            ):
                violations.append(
                    f"Gate3[{item_id}]: bandwidth claim requires bandwidth evidence, got dimensions {sorted(cited_dims)}."
                )

            # For default category='diagnosis' claims containing unitless numbers, also bind
            # explicit latency / memory / utilization wording against cited evidence dimensions.
            has_unitless = any(tok.unit == "" for tok in extracted_tokens)
            if not is_rec and has_unitless:
                if (
                    _LATENCY_TEXT_RE.search(text)
                    and not (cited_dims & {"cycles", "time"})
                    and not any(
                        any(k in rec.metric_name.lower() for k in ("cycle", "latency", "time"))
                        for rec in cited_recs
                    )
                ):
                    violations.append(
                        f"Gate3[{item_id}]: latency claim with unitless number requires cycles/time evidence, "
                        f"got dimensions {sorted(cited_dims)}."
                    )
                if (
                    _MEMORY_TEXT_RE.search(text)
                    and "bytes" not in cited_dims
                    and not any(
                        any(k in rec.metric_name.lower() for k in ("byte", "traffic", "footprint", "mem"))
                        for rec in cited_recs
                    )
                ):
                    violations.append(
                        f"Gate3[{item_id}]: memory/traffic claim with unitless number requires bytes evidence, "
                        f"got dimensions {sorted(cited_dims)}."
                    )
                if (
                    _UTIL_TEXT_RE.search(text)
                    and not re.search(r"\bN/A\b", text, re.I)
                    and "ratio" not in cited_dims
                    and not any(
                        any(k in rec.metric_name.lower() for k in ("pct", "util", "eta", "ratio", "eff"))
                        for rec in cited_recs
                    )
                ):
                    violations.append(
                        f"Gate3[{item_id}]: utilization claim with unitless number requires ratio/utilization evidence, "
                        f"got dimensions {sorted(cited_dims)}."
                    )

        # 2. Optimality wording guard (D6)
        if optimality_level != OptimalityLevel.EXACT_GLOBAL:
            for pat in _GLOBAL_OPT_PATTERNS:
                if pat.search(text):
                    violations.append(
                        f"Gate3[{item_id}]: forbidden global-optimality claim when optimality_level={optimality_level.value}."
                    )
                    break

        # 3. Scenario sign-off wording guard
        if run_mode == RunMode.SCENARIO or scenario_watermark:
            for pat in _OFFICIAL_SIGNOFF_PATTERNS:
                if pat.search(text):
                    violations.append(
                        f"Gate3[{item_id}]: forbidden official sign-off wording under SCENARIO_ASSUMED mode."
                    )
                    break

        # 4. Coverage overclaim guard
        if coverage_tag in {CoverageTag.REF_ALIGNED_ONLY, CoverageTag.EXTRAPOLATED}:
            for pat in _FALSE_ANCHORED_PATTERNS:
                if pat.search(text):
                    violations.append(
                        f"Gate3[{item_id}]: forbidden silicon-anchored claim when coverage_tag={coverage_tag.value}."
                    )
                    break

        # 5. Non-MAC numeric MAC utilization guard (triggers even without explicit op_id in text)
        refers_non_mac = (
            any(op_id in text for op_id in non_mac_op_ids)
            or any(
                (rec.evidence_id in non_mac_ev_ids)
                or any(op_id in rec.evidence_id for op_id in non_mac_op_ids)
                or ("non_mac_solver" in rec.source)
                for rec in cited_recs
            )
            or bool(_NON_MAC_TERM_RE.search(text))
            or all_ops_non_mac
        )
        if (
            (non_mac_op_ids or _NON_MAC_TERM_RE.search(text))
            and refers_non_mac
            and re.search(r"MAC\s*(?:利用率|util)", text, re.I)
            and not re.search(r"\bN/A\b", text, re.I)
            and extract_numeric_claims(text)
        ):
            violations.append(
                f"Gate3[{item_id}]: pure non-MAC operator must report MAC utilization as 'N/A', not numeric."
            )

        # 6. Scope Gate (AD-4): enforced on BOTH diagnosis_claims AND recommendations
        if is_rec and action_or_cat not in ALLOWED_SOFTWARE_ACTION_TYPES:
            violations.append(
                f"Gate3[{item_id}]: recommendation action_type {action_or_cat!r} violates Scope Gate "
                f"(allowed: {sorted(ALLOWED_SOFTWARE_ACTION_TYPES)})."
            )
        for pat in _SCOPE_GATE_FORBIDDEN_PATTERNS:
            if pat.search(text):
                violations.append(
                    f"Gate3[{item_id}]: narrative violates Scope Gate (hardware expansion / PPA-E / Pareto forbidden)."
                )
                break

    return GateCheckResult(
        gate_id="Gate3_NarrativeAndOptimality",
        passed=len(violations) == 0,
        violations=tuple(violations),
    )


def build_deterministic_narrative(
    *,
    operator_results: tuple[OperatorResult, ...],
    total_cycles: float,
    total_cycles_ev_id: str,
    agg_util_ev_id: str | None,
    optimality_level: OptimalityLevel,
    run_mode: RunMode,
    scenario_watermark: bool,
) -> NarrativePayload:
    """Build a strictly grounded, Gate 1 & Gate 3 compliant default narrative directly from IR evidence."""
    claims: list[dict[str, object]] = []
    recs: list[dict[str, object]] = []

    from perf_agent.ir.result_evidence import DiagnosisClaim, SoftwareRecommendation

    ki_cycles = total_cycles / 1024.0
    mode_note = "SCENARIO_ASSUMED" if (run_mode == RunMode.SCENARIO or scenario_watermark) else run_mode.value
    opt_note = f"optimality={optimality_level.value}"
    diag_claims: list[DiagnosisClaim] = [
        DiagnosisClaim(
            claim_id="claim_01_total_cycles",
            text=(
                f"Deterministic total latency is {total_cycles:,.0f} cycles ({ki_cycles:.2f} Ki) "
                f"under {mode_note} ({opt_note}; non-global search scope)."
                if optimality_level != OptimalityLevel.EXACT_GLOBAL
                else f"Deterministic total latency is {total_cycles:,.0f} cycles ({ki_cycles:.2f} Ki) under {mode_note}."
            ),
            evidence_ids=(total_cycles_ev_id,),
            category="latency",
        )
    ]

    for op in operator_results:
        if op.is_mac_op and op.dual_mac_util.eta_eff_engine is not None:
            ev_u = op.evidence_ids.get("eta_eff_pct") or op.evidence_ids.get("mac_util_pct")
            if ev_u:
                diag_claims.append(
                    DiagnosisClaim(
                        claim_id=f"claim_util_{op.op_id}",
                        text=(
                            f"Operator {op.op_id} achieves effective MAC utilization "
                            f"{op.dual_mac_util.eta_eff_engine * 100.0:.2f}% "
                            f"(primary bottleneck: {op.primary_bottleneck.value})."
                        ),
                        evidence_ids=(ev_u,),
                        category="utilization",
                    )
                )
        elif not op.is_mac_op:
            ev_t = op.evidence_ids.get("total_cycles")
            if ev_t:
                diag_claims.append(
                    DiagnosisClaim(
                        claim_id=f"claim_nonmac_{op.op_id}",
                        text=(
                            f"Pure non-MAC operator {op.op_id} reports MAC utilization as N/A "
                            f"(total {op.t_total:,.0f} cycles)."
                        ),
                        evidence_ids=(ev_t,),
                        category="utilization",
                    )
                )

    sw_recs: list[SoftwareRecommendation] = [
        SoftwareRecommendation(
            rec_id="rec_01_tiling_and_profiling",
            action_type="tiling",
            text=(
                f"Tune software tiling (S/K/N1/N0) and operator fusion to reduce latency below "
                f"{total_cycles:,.0f} cycles without changing hardware resources."
            ),
            evidence_ids=(total_cycles_ev_id,),
        )
    ]
    _ = (claims, recs, agg_util_ev_id)
    return NarrativePayload(
        diagnosis_claims=tuple(diag_claims),
        recommendations=tuple(sw_recs),
    )
