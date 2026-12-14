"""Deterministic Markdown summary and 100% offline self-contained interactive HTML renderer (Section 7.2).

Primary rendering path uses Jinja2 templates under ``perf_agent/reporting/templates/`` with strict
``autoescape=True`` for HTML. When Jinja2 is unavailable in a stripped/air-gapped runtime, rendering
deterministically falls back to an equivalent pure-stdlib implementation with matching structure,
XSS escaping, and stable SHA-256 output.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from perf_agent.ir.base import canonical_json
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.result_evidence import ResultEvidenceIR
from perf_agent.ir.workload import WorkloadIR

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _load_jinja2() -> Any | None:
    try:
        import jinja2  # type: ignore[import-untyped]
    except ImportError:
        return None
    return jinja2


def is_jinja2_available() -> bool:
    """Return True when Jinja2 is importable in the current Python runtime."""
    return _load_jinja2() is not None


def active_template_engine() -> str:
    """Report which rendering engine is active ('jinja2' or 'stdlib_fallback')."""
    return "jinja2" if is_jinja2_available() else "stdlib_fallback"


def _fmt_num(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "N/A"
    if math.isinf(v):
        return "+inf"
    return f"{v:,.{decimals}f}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100.0:.2f}%"


def _fmt_ki(cycles: float) -> str:
    return f"{cycles:,.0f} ({cycles / 1024.0:.2f} Ki)"


def _safe_json_for_script_tag(obj: object) -> str:
    """Serialize valid JSON safe for inline <script type='application/json'> without breaking quotes."""
    return (
        canonical_json(obj, indent=None)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _build_report_context(
    *,
    result: ResultEvidenceIR,
    hw: HardwarePerformanceIR | None,
    workload: WorkloadIR | None,
) -> dict[str, Any]:
    """Assemble deterministic view-model context shared by Jinja2 templates and stdlib fallback."""
    wl_id = workload.workload_id if workload is not None else "missing_workload"
    hw_profile = hw.profile_id if hw is not None else "missing_hardware"
    hw_name = hw.display_name if hw is not None else "N/A"
    hw_deploy = hw.deployment_status.value if hw is not None else "N/A"
    hw_sha = hw.hw_cfg_commit_sha[:12] if hw is not None else "N/A"
    clock_ghz = hw.configured_spec.clock_ghz if hw is not None else 1.0
    verdict_cls = {
        "COMPLETE": "good",
        "PARTIAL": "warn",
        "INVALID": "bad",
        "FAILED": "bad",
        "CANCELLED": "muted",
    }.get(result.result_verdict.value, "muted")

    operator_rows: list[dict[str, str]] = []
    capacity_cards: list[dict[str, Any]] = []
    for op in result.operator_results:
        operator_rows.append(
            {
                "op_id": op.op_id,
                "engine": op.engine,
                "solver_mode": op.solver_mode.value,
                "t_total_ki": _fmt_ki(op.t_total),
                "eta_eff": _fmt_pct(op.dual_mac_util.eta_eff_engine),
                "eta_exec": _fmt_pct(op.dual_mac_util.eta_exec_engine),
                "ddr_mib": f"{op.ddr_total_bytes / (1024**2):.2f}",
                "ddr_bw": f"{op.ddr_avg_bw:.2f}",
                "s_hide_ddr": _fmt_num(op.s_hiding_line_ddr, 0) if op.is_mac_op else "N/A",
                "bottleneck": op.primary_bottleneck.value,
            }
        )
        bars: list[dict[str, str]] = []
        for cb in op.capacity_budgets:
            pct = min(100.0, (cb.peak_bytes / cb.capacity_bytes * 100.0)) if cb.capacity_bytes > 0 else 0.0
            bars.append(
                {
                    "memory_space": cb.memory_space,
                    "status": "good" if cb.within_capacity else "bad",
                    "peak_fmt": f"{cb.peak_bytes:,}",
                    "cap_fmt": f"{cb.capacity_bytes:,}",
                    "pct_fmt": f"{pct:.1f}",
                }
            )
        capacity_cards.append({"op_id": op.op_id, "bars": bars})

    waterfall_rows = [
        {
            "step_index": wf.step_index,
            "name": wf.name,
            "cum_fmt": f"{wf.cumulative_cycles:,.2f}",
            "delta_fmt": f"{wf.delta_cycles:,.2f}",
            "loss_fmt": f"{wf.delta_util_loss * 100.0:.2f}",
        }
        for wf in result.waterfall_7step
    ]
    counterfactual_rows = [
        {
            "loss_source": cf.loss_source,
            "delta_fmt": f"{cf.marginal_delta_cycles:,.2f}",
            "gain_fmt": f"{cf.marginal_delta_util * 100.0:.2f}",
        }
        for cf in result.counterfactual_sensitivity
    ]
    interval = None
    if result.total_cycles_interval is not None:
        iv = result.total_cycles_interval
        interval = {
            "low_fmt": f"{iv.low:,.2f}",
            "high_fmt": f"{iv.high:,.2f}",
            "parameter": iv.parameter,
        }

    return {
        "wl_id": wl_id,
        "run_id": result.run_id,
        "verdict": result.result_verdict.value,
        "verdict_cls": verdict_cls,
        "run_mode": result.run_mode.value,
        "scenario_watermark": result.scenario_watermark,
        "solver_mode": result.solver_mode.value,
        "hw_profile": hw_profile,
        "hw_name": hw_name,
        "hw_deploy": hw_deploy,
        "hw_sha": hw_sha,
        "clock_ghz_fmt": f"{clock_ghz:.1f}",
        "optimality_level": result.optimality_level.value,
        "coverage_tag": result.coverage_tag.value,
        "primary_bottleneck": result.primary_bottleneck.value,
        "total_cycles_ki": _fmt_ki(result.total_cycles),
        "total_time_ms_fmt": _fmt_num(result.total_time_ms, 4),
        "t_phys_abs_lb_ki": _fmt_ki(result.lower_bounds.t_phys_abs_lb),
        "t_lb_pi_ki": _fmt_ki(result.lower_bounds.t_lb_pi),
        "t_lb_best_found_ki": _fmt_ki(result.lower_bounds.t_lb_best_found),
        "agg_eta_eff": _fmt_pct(result.aggregate_mac_util.eta_eff_engine),
        "agg_eta_exec": _fmt_pct(result.aggregate_mac_util.eta_exec_engine),
        "agg_eta_shape": _fmt_pct(result.aggregate_mac_util.eta_shape),
        "interval": interval,
        "legality_diagnostics": [
            {
                "code": d.code,
                "subsystem": d.subsystem,
                "op_id": d.op_id,
                "message": d.message,
                "observed": str(d.observed),
                "limit": str(d.limit),
            }
            for d in result.legality_diagnostics
        ],
        "unresolved_items": [
            {
                "item_id": u.item_id,
                "subsystem": u.subsystem,
                "status": u.status,
                "description": u.description,
            }
            for u in result.unresolved_items
        ],
        "missing_inputs_checklist": list(result.missing_inputs_checklist),
        "operator_rows": operator_rows,
        "capacity_cards": capacity_cards,
        "waterfall_rows": waterfall_rows,
        "counterfactual_rows": counterfactual_rows,
        "gate_rows": [
            {
                "gate_id": g.gate_id,
                "status": "PASS" if g.passed else "FAIL",
                "violations": list(g.violations),
            }
            for g in result.gate_results
        ],
        "conservation_rows": [
            {
                "check_id": c.check_id,
                "name": c.name,
                "status": c.status,
                "detail": c.detail,
            }
            for c in result.conservation_report.checks
        ],
        "profiling_rows": [
            {
                "priority": p.priority,
                "counter_name": p.counter_name,
                "target_subsystem": p.target_subsystem,
                "rationale": p.rationale,
            }
            for p in result.recommended_profiling_counters
        ],
        "claim_rows": [
            {
                "claim_id": cl.claim_id,
                "text": cl.text,
                "evidence_joined": ", ".join(cl.evidence_ids),
            }
            for cl in result.narrative.diagnosis_claims
        ],
        "rec_rows": [
            {
                "rec_id": rec.rec_id,
                "action_type": rec.action_type,
                "text": rec.text,
                "evidence_joined": ", ".join(rec.evidence_ids),
            }
            for rec in result.narrative.recommendations
        ],
        "embedded_json": _safe_json_for_script_tag(result),
    }


def _render_summary_markdown_stdlib(ctx: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# AI Accelerator Performance Analysis Report — `{ctx['wl_id']}`",
        "",
        f"- **Run ID**: `{ctx['run_id']}`",
        f"- **Result Verdict**: `{ctx['verdict']}`",
        f"- **Run Mode**: `{ctx['run_mode']}`"
        + (" **`[SCENARIO_ASSUMED]`**" if ctx["scenario_watermark"] else ""),
        f"- **Solver Mode**: `{ctx['solver_mode']}`",
        f"- **Hardware Profile**: `{ctx['hw_profile']}` (`{ctx['hw_name']}`, `deployment_status={ctx['hw_deploy']}`, Commit `{ctx['hw_sha']}`)",
        f"- **Optimality Level**: `{ctx['optimality_level']}`",
        f"- **Coverage Tag**: `{ctx['coverage_tag']}`",
        f"- **Primary Bottleneck**: `{ctx['primary_bottleneck']}`",
        "",
        "## 1. Core Performance KPIs",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Cycles | {ctx['total_cycles_ki']} |",
        f"| Total Time (@ {ctx['clock_ghz_fmt']} GHz) | {ctx['total_time_ms_fmt']} ms |",
        f"| `T_phys_abs_lb` (Mapping-Independent) | {ctx['t_phys_abs_lb_ki']} |",
        f"| `T_lb(pi)` (Graham Conditioned) | {ctx['t_lb_pi_ki']} |",
        f"| `T_lb_best_found` | {ctx['t_lb_best_found_ki']} |",
        f"| Aggregate Effective MAC Util (`eta_eff`) | {ctx['agg_eta_eff']} |",
        f"| Aggregate Executed MAC Util (`eta_exec`) | {ctx['agg_eta_exec']} |",
        f"| Shape Efficiency (`eta_shape`) | {ctx['agg_eta_shape']} |",
        "",
    ]

    if ctx["interval"] is not None:
        iv = ctx["interval"]
        lines.extend(
            [
                "## 2. Unresolved TBD Interval Bounds (`PARTIAL`)",
                "",
                f"- Total Cycles Interval: `[{iv['low_fmt']}, {iv['high_fmt']}]` cycles (parameter: `{iv['parameter']}`)",
            ]
        )
        for u in ctx["unresolved_items"]:
            lines.append(f"- `{u['item_id']}` ({u['subsystem']}, `{u['status']}`): {u['description']}")
        lines.append("")

    if ctx["legality_diagnostics"]:
        lines.extend(["## Legality Diagnostics (`INVALID`)", ""])
        for d in ctx["legality_diagnostics"]:
            lines.append(
                f"- **`{d['code']}`** [{d['subsystem']} / `{d['op_id']}`]: {d['message']} "
                f"(observed=`{d['observed']}`, limit=`{d['limit']}`)"
            )
        lines.append("")

    if ctx["missing_inputs_checklist"]:
        lines.extend(["## Missing Inputs Checklist (Tier C)", ""])
        for item in ctx["missing_inputs_checklist"]:
            lines.append(f"- {item}")
        lines.append("")

    lines.extend(
        [
            "## 3. Per-Operator Breakdown",
            "",
            "| Operator | Engine | Mode | Total Cycles | `eta_eff` | `eta_exec` | DDR Total (MiB) | Avg DDR BW (B/c) | `S_hide(DDR)` | Bottleneck |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for op in ctx["operator_rows"]:
        lines.append(
            f"| `{op['op_id']}` | `{op['engine']}` | `{op['solver_mode']}` | {op['t_total_ki']} | "
            f"{op['eta_eff']} | {op['eta_exec']} | {op['ddr_mib']} | {op['ddr_bw']} | "
            f"{op['s_hide_ddr']} | `{op['bottleneck']}` |"
        )
    lines.append("")

    lines.extend(
        [
            "## 4. 7-Step Conservative Ordered Waterfall (`additive=true`)",
            "",
            "| Step | Stage | Cumulative Cycles | Delta Cycles | Delta Util Loss |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for wf in ctx["waterfall_rows"]:
        lines.append(
            f"| {wf['step_index']} | {wf['name']} | {wf['cum_fmt']} | {wf['delta_fmt']} | {wf['loss_fmt']} pp |"
        )
    lines.append("")

    lines.extend(
        [
            "## 5. Independent Counterfactual Marginal Sensitivity (`additive=false`, Non-Additive)",
            "",
            "| Loss Source | Marginal Delta Cycles | Marginal Util Gain |",
            "|---|---:|---:|",
        ]
    )
    for cf in ctx["counterfactual_rows"]:
        lines.append(f"| {cf['loss_source']} | {cf['delta_fmt']} | +{cf['gain_fmt']} pp |")
    lines.append("")

    lines.extend(["## 6. Gate Verification & Conservation Status", ""])
    for g in ctx["gate_rows"]:
        lines.append(f"- `{g['gate_id']}`: **{g['status']}**")
        for v in g["violations"]:
            lines.append(f"  - Violation: {v}")
    for c in ctx["conservation_rows"]:
        lines.append(f"- `{c['check_id']}` ({c['name']}): **{c['status']}** — {c['detail']}")
    lines.append("")

    lines.extend(["## 7. Recommended Profiling Counters", ""])
    for p in ctx["profiling_rows"]:
        lines.append(f"{p['priority']}. **`{p['counter_name']}`** (`{p['target_subsystem']}`): {p['rationale']}")
    lines.append("")

    lines.extend(["## 8. Verified Diagnosis & Software Recommendations", ""])
    for cl in ctx["claim_rows"]:
        lines.append(f"- [{cl['claim_id']}] {cl['text']} (`evidence: {cl['evidence_joined']}`)")
    for rec in ctx["rec_rows"]:
        lines.append(f"- [{rec['rec_id']} | `{rec['action_type']}`] {rec['text']} (`evidence: {rec['evidence_joined']}`)")
    lines.append("")

    return "\n".join(lines)


def _html_escape(value: Any) -> str:
    """Escape HTML text identically to Jinja2/MarkupSafe autoescape."""
    return (
        str(value)
        .replace("&", "&amp;")
        .replace(">", "&gt;")
        .replace("<", "&lt;")
        .replace("'", "&#39;")
        .replace('"', "&#34;")
    )


def _render_analysis_html_stdlib(ctx: dict[str, Any]) -> str:
    esc = _html_escape
    watermark_html = '<span class="badge warn">SCENARIO_ASSUMED</span>' if ctx["scenario_watermark"] else ""

    op_rows = [
        (
            f"<tr><td><code>{esc(op['op_id'])}</code></td>"
            f"<td>{esc(op['engine'])}</td>"
            f"<td>{esc(op['solver_mode'])}</td>"
            f"<td class='num'>{esc(op['t_total_ki'])}</td>"
            f"<td class='num'>{esc(op['eta_eff'])}</td>"
            f"<td class='num'>{esc(op['eta_exec'])}</td>"
            f"<td class='num'>{esc(op['ddr_mib'])} MiB</td>"
            f"<td class='num'>{esc(op['ddr_bw'])} B/c</td>"
            f"<td>{esc(op['bottleneck'])}</td></tr>"
        )
        for op in ctx["operator_rows"]
    ]
    cap_cards = []
    for card in ctx["capacity_cards"]:
        bars = [
            (
                f"<div class='cap-row'><div class='cap-head'><span>{esc(b['memory_space'])}</span>"
                f"<span class='{esc(b['status'])}'>{esc(b['peak_fmt'])} / {esc(b['cap_fmt'])} B ({esc(b['pct_fmt'])}%)</span></div>"
                f"<div class='bar'><i style='width:{esc(b['pct_fmt'])}%' class='{esc(b['status'])}'></i></div></div>"
            )
            for b in card["bars"]
        ]
        cap_cards.append(f"<div class='card'><h4>{esc(card['op_id'])} SRAM/FIFO Budgets</h4>{''.join(bars)}</div>")

    wf_rows = [
        (
            f"<tr><td>{wf['step_index']}</td><td>{esc(wf['name'])}</td>"
            f"<td class='num'>{esc(wf['cum_fmt'])}</td>"
            f"<td class='num'>{esc(wf['delta_fmt'])}</td>"
            f"<td class='num'>{esc(wf['loss_fmt'])} pp</td></tr>"
        )
        for wf in ctx["waterfall_rows"]
    ]
    cf_rows = [
        (
            f"<tr><td>{esc(cf['loss_source'])}</td>"
            f"<td class='num'>{esc(cf['delta_fmt'])}</td>"
            f"<td class='num'>+{esc(cf['gain_fmt'])} pp</td></tr>"
        )
        for cf in ctx["counterfactual_rows"]
    ]

    banner_extra = ""
    if ctx["legality_diagnostics"]:
        diag_items = "".join(
            f"<li><code>{esc(d['code'])}</code> [{esc(d['subsystem'])}]: {esc(d['message'])}</li>"
            for d in ctx["legality_diagnostics"]
        )
        banner_extra += f"<div class='alert bad'><strong>Constraint Diagnostics (INVALID):</strong><ul>{diag_items}</ul></div>"
    if ctx["unresolved_items"]:
        unres_items = "".join(
            f"<li><code>{esc(u['item_id'])}</code> ({esc(u['status'])}): {esc(u['description'])}</li>"
            for u in ctx["unresolved_items"]
        )
        banner_extra += f"<div class='alert warn'><strong>Unresolved TBD/Conflicted Items:</strong><ul>{unres_items}</ul></div>"
    if ctx["missing_inputs_checklist"]:
        missing_items = "".join(f"<li>{esc(m)}</li>" for m in ctx["missing_inputs_checklist"])
        banner_extra += f"<div class='alert warn'><strong>Missing Inputs Checklist (Tier C PARTIAL):</strong><ul>{missing_items}</ul></div>"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perf Agent Report — {esc(ctx['wl_id'])}</title>
<style>
:root{{--bg:#f4f6fa;--card:#fff;--ink:#172033;--muted:#64748b;--line:#e2e8f0;--blue:#2563eb;--teal:#0f9d8a;--orange:#d97706;--red:#dc2626}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,sans-serif}}
.wrap{{max-width:1280px;margin:auto;padding:24px 20px 44px}}
.hero{{background:linear-gradient(120deg,#14233f,#1d4772);color:#fff;border-radius:16px;padding:22px 26px}}
.hero h1{{margin:0;font-size:24px}}.hero p{{margin:6px 0 0;color:#dbeafe}}
.badge{{display:inline-block;padding:3px 10px;border-radius:99px;font-size:12px;font-weight:700;margin:10px 6px 0 0;background:#ffffff22;color:#fff}}
.badge.good{{background:#16a34a}}.badge.warn{{background:#d97706}}.badge.bad{{background:#dc2626}}
.grid{{display:grid;gap:14px;margin-top:16px}}.g4{{grid-template-columns:repeat(4,minmax(0,1fr))}}.g2{{grid-template-columns:repeat(2,minmax(0,1fr))}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}}
.kpi .k{{font-size:12px;color:var(--muted)}}.kpi .v{{font-size:22px;font-weight:750;margin:4px 0}}.kpi .sub{{font-size:12px;color:var(--muted)}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid var(--line);text-align:left}}
th{{background:#f8fafc;color:#475569}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
.bar{{height:10px;background:#e2e8f0;border-radius:99px;overflow:hidden;margin:4px 0 10px}}.bar i{{display:block;height:100%;background:var(--blue)}}
.bar i.good{{background:var(--teal)}}.bar i.bad{{background:var(--red)}}
.cap-head{{display:flex;justify-content:space-between;font-size:12px}}
.good{{color:#0f766e}}.warn{{color:#b45309}}.bad{{color:#b91c1c}}
.alert{{margin-top:14px;padding:12px 16px;border-radius:10px;border-left:4px solid var(--orange);background:#fff7ed}}
.alert.bad{{border-left-color:var(--red);background:#fef2f2}}
.tabs{{display:flex;gap:8px;margin-top:16px}}.tab-btn{{padding:7px 14px;border:1px solid var(--line);border-radius:8px;background:#fff;cursor:pointer;font-weight:600}}
.tab-btn.active{{background:var(--blue);color:#fff;border-color:var(--blue)}}.hidden{{display:none}}
@media(max-width:900px){{.g4,.g2{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <h1>AI Accelerator Performance Report · {esc(ctx['wl_id'])}</h1>
    <p>{esc(ctx['hw_name'])} ({esc(ctx['hw_profile'])}) · hw_cfg Commit <code>{esc(ctx['hw_sha'])}</code> · Run <code>{esc(ctx['run_id'])}</code></p>
    <span class="badge {esc(ctx['verdict_cls'])}">Verdict: {esc(ctx['verdict'])}</span>
    <span class="badge">Run Mode: {esc(ctx['run_mode'])}</span>
    <span class="badge">Solver: {esc(ctx['solver_mode'])}</span>
    <span class="badge">Deployment: {esc(ctx['hw_deploy'])}</span>
    <span class="badge">Optimality: {esc(ctx['optimality_level'])}</span>
    <span class="badge">Coverage: {esc(ctx['coverage_tag'])}</span>
    {watermark_html}
  </header>

  {banner_extra}

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('overview', this)">Prediction &amp; Attribution</button>
    <button class="tab-btn" onclick="showTab('bounds', this)">Bounds &amp; Operators</button>
    <button class="tab-btn" onclick="showTab('sram', this)">SRAM Budgets</button>
    <button class="tab-btn" onclick="showTab('evidence', this)">Evidence Ledger</button>
  </div>

  <section id="tab-overview">
    <div class="grid g4">
      <div class="card kpi"><div class="k">Total Cycles</div><div class="v">{esc(ctx['total_cycles_ki'])}</div><div class="sub">{esc(ctx['total_time_ms_fmt'])} ms @ {esc(ctx['clock_ghz_fmt'])} GHz</div></div>
      <div class="card kpi"><div class="k">Effective MAC Util (eta_eff)</div><div class="v">{esc(ctx['agg_eta_eff'])}</div><div class="sub">Executed: {esc(ctx['agg_eta_exec'])}</div></div>
      <div class="card kpi"><div class="k">Graham Lower Bound T_lb(pi)</div><div class="v">{esc(ctx['t_lb_pi_ki'])}</div><div class="sub">Abs LB: {esc(ctx['t_phys_abs_lb_ki'])}</div></div>
      <div class="card kpi"><div class="k">Primary Bottleneck</div><div class="v" style="font-size:17px">{esc(ctx['primary_bottleneck'])}</div><div class="sub">Coverage: {esc(ctx['coverage_tag'])}</div></div>
    </div>
    <div class="grid g2">
      <div class="card">
        <h3>7-Step Ordered Waterfall (100% Conservative, Additive)</h3>
        <table><thead><tr><th>#</th><th>Stage</th><th class="num">Cum Cycles</th><th class="num">Delta Cycles</th><th class="num">Util Loss</th></tr></thead><tbody>{''.join(wf_rows)}</tbody></table>
      </div>
      <div class="card">
        <h3>Counterfactual Marginal Sensitivity (Non-Additive)</h3>
        <table><thead><tr><th>Loss Source Removed</th><th class="num">Delta Cycles</th><th class="num">Util Gain</th></tr></thead><tbody>{''.join(cf_rows)}</tbody></table>
      </div>
    </div>
  </section>

  <section id="tab-bounds" class="hidden">
    <div class="card" style="margin-top:16px">
      <h3>Per-Operator Breakdown</h3>
      <table><thead><tr><th>Operator</th><th>Engine</th><th>Mode</th><th class="num">Total Cycles</th><th class="num">eta_eff</th><th class="num">eta_exec</th><th class="num">DDR Total</th><th class="num">Avg DDR BW</th><th>Bottleneck</th></tr></thead><tbody>{''.join(op_rows)}</tbody></table>
    </div>
  </section>

  <section id="tab-sram" class="hidden">
    <div class="grid g2">{''.join(cap_cards)}</div>
  </section>

  <section id="tab-evidence" class="hidden">
    <div class="card" style="margin-top:16px">
      <h3>Embedded Machine-Readable Result &amp; Evidence IR</h3>
      <pre id="irPreview" style="max-height:420px;overflow:auto;background:#f8fafc;padding:12px;border-radius:8px;font-size:12px"></pre>
    </div>
  </section>
</div>
<script id="irData" type="application/json">{ctx['embedded_json']}</script>
<script>
'use strict';
function showTab(name, btn) {{
  ['overview','bounds','sram','evidence'].forEach(t => {{
    document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
  }});
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}}
const raw = document.getElementById('irData').textContent;
document.getElementById('irPreview').textContent = JSON.stringify(JSON.parse(raw), null, 2);
</script>
</body>
</html>
"""


def render_summary_markdown(
    *,
    result: ResultEvidenceIR,
    hw: HardwarePerformanceIR | None,
    workload: WorkloadIR | None,
) -> str:
    """Deterministically render summary.md via Jinja2 (with pure-stdlib fallback when Jinja2 is absent)."""
    ctx = _build_report_context(result=result, hw=hw, workload=workload)
    jinja2 = _load_jinja2()
    if jinja2 is not None and (_TEMPLATES_DIR / "summary.md.j2").is_file():
        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(_TEMPLATES_DIR)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        return str(env.get_template("summary.md.j2").render(**ctx))
    return _render_summary_markdown_stdlib(ctx)


def render_analysis_html(
    *,
    result: ResultEvidenceIR,
    hw: HardwarePerformanceIR | None,
    workload: WorkloadIR | None,
) -> str:
    """Render 100% offline self-contained interactive HTML via Jinja2 (with pure-stdlib fallback)."""
    ctx = _build_report_context(result=result, hw=hw, workload=workload)
    jinja2 = _load_jinja2()
    if jinja2 is not None and (_TEMPLATES_DIR / "analysis.html.j2").is_file():
        env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(str(_TEMPLATES_DIR)),
            autoescape=True,
            keep_trailing_newline=True,
        )
        return str(env.get_template("analysis.html.j2").render(**ctx))
    return _render_analysis_html_stdlib(ctx)
