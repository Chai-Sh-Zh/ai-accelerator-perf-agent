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

# Quantitative number extractor: captures optional sign, decimals, scientific notation (e.g. 1e9),
# known units (spaced or tight), and arbitrary tight unit suffixes (e.g. 999999us, 999999B, 1234tok/s).
_QUANT_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"(?:\s*(B/cycle|B/c|KiB|MiB|GiB|KB|MB|GB|Ki|Mi|cycles|cyc|ms|us|ns|TOPS|MAC/c|MAC/B|OP/B|tok/s|pp|%|K|M|B|s|x|×|c)(?![A-Za-z0-9_])"
    r"|([A-Za-zµμ/]+)(?![A-Za-z0-9_]))?",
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


def _token_matches_evidence(
    tok: ExtractedNumericToken,
    recs: list[EvidenceRecord],
    *,
    clock_ghz: float = 1.0,
) -> bool:
    """Verify whether an extracted number strictly matches any cited EvidenceRecord (exact/half-ULP/unit-aware)."""
    unit_low = tok.unit.lower()
    claimed_variants: list[tuple[float, float]] = []  # (value, abs_tolerance)
    if tok.is_scientific:
        half_ulp = max(1e-9, abs(tok.value) * (0.5 * (10.0 ** (-tok.decimals)) if tok.decimals > 0 else 1e-9))
    else:
        half_ulp = 0.5 * (10.0 ** (-tok.decimals)) + 1e-9

    if unit_low in {"%", "pp"}:
        # Allow +-0.01 pp (half-digit rounding tolerance specified in Gate 3)
        tol = max(0.01 + 1e-9, half_ulp)
        claimed_variants.append((tok.value, tol))
        claimed_variants.append((tok.value / 100.0, tol / 100.0))
    elif unit_low in {"ki", "k", "kib"}:
        scale = 1024.0
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    elif unit_low in {"mi", "mib"}:
        scale = 1024.0 * 1024.0
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    elif unit_low == "gib":
        scale = float(1024**3)
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    elif unit_low == "gb":
        scale = 1e9
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    elif unit_low == "mb":
        scale = 1e6
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    elif unit_low == "kb":
        scale = 1e3
        claimed_variants.append((tok.value * scale, half_ulp * scale + 1e-6))
        claimed_variants.append((tok.value, half_ulp + 1e-6))
    else:
        # Strict direct match ONLY — NEVER silently multiply unitless/cycles tokens by 1024!
        claimed_variants.append((tok.value, half_ulp + 1e-6))

    ms_scale = clock_ghz * 1e6
    for rec in recs:
        for ev_val in _candidate_numeric_values(rec):
            if math.isnan(ev_val) or math.isinf(ev_val):
                continue
            for c_val, tol in claimed_variants:
                if abs(c_val - ev_val) <= tol:
                    return True
            if (
                rec.unit == "cycles"
                and unit_low == "ms"
                and abs(tok.value * ms_scale - ev_val) <= (half_ulp * ms_scale + 1e-6)
            ):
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

        # 1. Numeric fidelity against cited evidence_ids
        if cited_recs:
            for tok in extract_numeric_claims(text):
                if not _token_matches_evidence(tok, cited_recs, clock_ghz=clock_ghz):
                    violations.append(
                        f"Gate3[{item_id}]: ungrounded or mismatched numeric claim {tok.raw!r} "
                        f"for cited evidence {list(eids)}."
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
