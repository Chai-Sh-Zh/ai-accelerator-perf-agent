"""Deterministic Markdown summary and 100% offline self-contained interactive HTML renderer (Section 7.2)."""

from __future__ import annotations

import html
import math

from perf_agent.ir.base import canonical_json
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.result_evidence import ResultEvidenceIR
from perf_agent.ir.workload import WorkloadIR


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


def render_summary_markdown(
    *,
    result: ResultEvidenceIR,
    hw: HardwarePerformanceIR | None,
    workload: WorkloadIR | None,
) -> str:
    """Deterministically render summary.md straight from ResultEvidenceIR (zero LLM math)."""
    wl_id = workload.workload_id if workload is not None else "missing_workload"
    hw_profile = hw.profile_id if hw is not None else "missing_hardware"
    hw_name = hw.display_name if hw is not None else "N/A"
    hw_deploy = hw.deployment_status.value if hw is not None else "N/A"
    hw_sha = hw.hw_cfg_commit_sha[:12] if hw is not None else "N/A"
    clock_ghz = hw.configured_spec.clock_ghz if hw is not None else 1.0

    lines: list[str] = [
        f"# AI Accelerator Performance Analysis Report — `{wl_id}`",
        "",
        f"- **Run ID**: `{result.run_id}`",
        f"- **Result Verdict**: `{result.result_verdict.value}`",
        f"- **Run Mode**: `{result.run_mode.value}`"
        + (" **`[SCENARIO_ASSUMED]`**" if result.scenario_watermark else ""),
        f"- **Solver Mode**: `{result.solver_mode.value}`",
        f"- **Hardware Profile**: `{hw_profile}` (`{hw_name}`, `deployment_status={hw_deploy}`, Commit `{hw_sha}`)",
        f"- **Optimality Level**: `{result.optimality_level.value}`",
        f"- **Coverage Tag**: `{result.coverage_tag.value}`",
        f"- **Primary Bottleneck**: `{result.primary_bottleneck.value}`",
        "",
        "## 1. Core Performance KPIs",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total Cycles | {_fmt_ki(result.total_cycles)} |",
        f"| Total Time (@ {clock_ghz:.1f} GHz) | {_fmt_num(result.total_time_ms, 4)} ms |",
        f"| `T_phys_abs_lb` (Mapping-Independent) | {_fmt_ki(result.lower_bounds.t_phys_abs_lb)} |",
        f"| `T_lb(pi)` (Graham Conditioned) | {_fmt_ki(result.lower_bounds.t_lb_pi)} |",
        f"| `T_lb_best_found` | {_fmt_ki(result.lower_bounds.t_lb_best_found)} |",
        f"| Aggregate Effective MAC Util (`eta_eff`) | {_fmt_pct(result.aggregate_mac_util.eta_eff_engine)} |",
        f"| Aggregate Executed MAC Util (`eta_exec`) | {_fmt_pct(result.aggregate_mac_util.eta_exec_engine)} |",
        f"| Shape Efficiency (`eta_shape`) | {_fmt_pct(result.aggregate_mac_util.eta_shape)} |",
        "",
    ]

    if result.total_cycles_interval is not None:
        iv = result.total_cycles_interval
        lines.extend(
            [
                "## 2. Unresolved TBD Interval Bounds (`PARTIAL`)",
                "",
                f"- Total Cycles Interval: `[{iv.low:,.2f}, {iv.high:,.2f}]` cycles (parameter: `{iv.parameter}`)",
            ]
        )
        for item in result.unresolved_items:
            lines.append(f"- `{item.item_id}` ({item.subsystem}, `{item.status}`): {item.description}")
        lines.append("")

    if result.legality_diagnostics:
        lines.extend(["## Legality Diagnostics (`INVALID`)", ""])
        for d in result.legality_diagnostics:
            lines.append(f"- **`{d.code}`** [{d.subsystem} / `{d.op_id}`]: {d.message} (observed=`{d.observed}`, limit=`{d.limit}`)")
        lines.append("")

    if result.missing_inputs_checklist:
        lines.extend(["## Missing Inputs Checklist (Tier C)", ""])
        for item in result.missing_inputs_checklist:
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
    for op in result.operator_results:
        lines.append(
            f"| `{op.op_id}` | `{op.engine}` | `{op.solver_mode.value}` | {_fmt_ki(op.t_total)} | "
            f"{_fmt_pct(op.dual_mac_util.eta_eff_engine)} | {_fmt_pct(op.dual_mac_util.eta_exec_engine)} | "
            f"{op.ddr_total_bytes / (1024**2):.2f} | {op.ddr_avg_bw:.2f} | "
            f"{_fmt_num(op.s_hiding_line_ddr, 0) if op.is_mac_op else 'N/A'} | `{op.primary_bottleneck.value}` |"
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
    for wf in result.waterfall_7step:
        lines.append(
            f"| {wf.step_index} | {wf.name} | {wf.cumulative_cycles:,.2f} | "
            f"{wf.delta_cycles:,.2f} | {wf.delta_util_loss * 100.0:.2f} pp |"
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
    for cf in result.counterfactual_sensitivity:
        lines.append(
            f"| {cf.loss_source} | {cf.marginal_delta_cycles:,.2f} | +{cf.marginal_delta_util * 100.0:.2f} pp |"
        )
    lines.append("")

    lines.extend(["## 6. Gate Verification & Conservation Status", ""])
    for g in result.gate_results:
        lines.append(f"- `{g.gate_id}`: **{'PASS' if g.passed else 'FAIL'}**")
        for v in g.violations:
            lines.append(f"  - Violation: {v}")
    for c in result.conservation_report.checks:
        lines.append(f"- `{c.check_id}` ({c.name}): **{c.status}** — {c.detail}")
    lines.append("")

    lines.extend(["## 7. Recommended Profiling Counters", ""])
    for p in result.recommended_profiling_counters:
        lines.append(f"{p.priority}. **`{p.counter_name}`** (`{p.target_subsystem}`): {p.rationale}")
    lines.append("")

    lines.extend(["## 8. Verified Diagnosis & Software Recommendations", ""])
    for cl in result.narrative.diagnosis_claims:
        lines.append(f"- [{cl.claim_id}] {cl.text} (`evidence: {', '.join(cl.evidence_ids)}`)")
    for rec in result.narrative.recommendations:
        lines.append(f"- [{rec.rec_id} | `{rec.action_type}`] {rec.text} (`evidence: {', '.join(rec.evidence_ids)}`)")
    lines.append("")

    return "\n".join(lines)


def render_analysis_html(
    *,
    result: ResultEvidenceIR,
    hw: HardwarePerformanceIR | None,
    workload: WorkloadIR | None,
) -> str:
    """Render 100% offline self-contained interactive HTML report (zero CDN, pure HTML5/CSS3/JS)."""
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

    watermark_html = (
        '<span class="badge warn">SCENARIO_ASSUMED</span>' if result.scenario_watermark else ""
    )

    op_rows = []
    cap_cards = []
    for op in result.operator_results:
        op_rows.append(
            f"<tr><td><code>{html.escape(op.op_id)}</code></td>"
            f"<td>{html.escape(op.engine)}</td>"
            f"<td>{html.escape(op.solver_mode.value)}</td>"
            f"<td class='num'>{html.escape(_fmt_ki(op.t_total))}</td>"
            f"<td class='num'>{html.escape(_fmt_pct(op.dual_mac_util.eta_eff_engine))}</td>"
            f"<td class='num'>{html.escape(_fmt_pct(op.dual_mac_util.eta_exec_engine))}</td>"
            f"<td class='num'>{op.ddr_total_bytes / (1024**2):.2f} MiB</td>"
            f"<td class='num'>{op.ddr_avg_bw:.2f} B/c</td>"
            f"<td>{html.escape(op.primary_bottleneck.value)}</td></tr>"
        )
        bars = []
        for cb in op.capacity_budgets:
            pct = min(100.0, (cb.peak_bytes / cb.capacity_bytes * 100.0)) if cb.capacity_bytes > 0 else 0.0
            st = "good" if cb.within_capacity else "bad"
            bars.append(
                f"<div class='cap-row'><div class='cap-head'><span>{html.escape(cb.memory_space)}</span>"
                f"<span class='{st}'>{cb.peak_bytes:,} / {cb.capacity_bytes:,} B ({pct:.1f}%)</span></div>"
                f"<div class='bar'><i style='width:{pct:.1f}%' class='{st}'></i></div></div>"
            )
        cap_cards.append(f"<div class='card'><h4>{html.escape(op.op_id)} SRAM/FIFO Budgets</h4>{''.join(bars)}</div>")

    wf_rows = []
    for wf in result.waterfall_7step:
        wf_rows.append(
            f"<tr><td>{wf.step_index}</td><td>{html.escape(wf.name)}</td>"
            f"<td class='num'>{wf.cumulative_cycles:,.2f}</td>"
            f"<td class='num'>{wf.delta_cycles:,.2f}</td>"
            f"<td class='num'>{wf.delta_util_loss * 100.0:.2f} pp</td></tr>"
        )

    cf_rows = []
    for cf in result.counterfactual_sensitivity:
        cf_rows.append(
            f"<tr><td>{html.escape(cf.loss_source)}</td>"
            f"<td class='num'>{cf.marginal_delta_cycles:,.2f}</td>"
            f"<td class='num'>+{cf.marginal_delta_util * 100.0:.2f} pp</td></tr>"
        )

    diag_items = "".join(
        f"<li><code>{html.escape(d.code)}</code> [{html.escape(d.subsystem)}]: {html.escape(d.message)}</li>"
        for d in result.legality_diagnostics
    )
    unres_items = "".join(
        f"<li><code>{html.escape(u.item_id)}</code> ({html.escape(u.status)}): {html.escape(u.description)}</li>"
        for u in result.unresolved_items
    )
    missing_items = "".join(
        f"<li>{html.escape(m)}</li>" for m in result.missing_inputs_checklist
    )
    banner_extra = ""
    if diag_items:
        banner_extra += f"<div class='alert bad'><strong>Constraint Diagnostics (INVALID):</strong><ul>{diag_items}</ul></div>"
    if unres_items:
        banner_extra += f"<div class='alert warn'><strong>Unresolved TBD/Conflicted Items:</strong><ul>{unres_items}</ul></div>"
    if missing_items:
        banner_extra += f"<div class='alert warn'><strong>Missing Inputs Checklist (Tier C PARTIAL):</strong><ul>{missing_items}</ul></div>"

    embedded_json = _safe_json_for_script_tag(result)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Perf Agent Report — {html.escape(wl_id)}</title>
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
    <h1>AI Accelerator Performance Report · {html.escape(wl_id)}</h1>
    <p>{html.escape(hw_name)} ({html.escape(hw_profile)}) · hw_cfg Commit <code>{html.escape(hw_sha)}</code> · Run <code>{html.escape(result.run_id)}</code></p>
    <span class="badge {verdict_cls}">Verdict: {html.escape(result.result_verdict.value)}</span>
    <span class="badge">Run Mode: {html.escape(result.run_mode.value)}</span>
    <span class="badge">Solver: {html.escape(result.solver_mode.value)}</span>
    <span class="badge">Deployment: {html.escape(hw_deploy)}</span>
    <span class="badge">Optimality: {html.escape(result.optimality_level.value)}</span>
    <span class="badge">Coverage: {html.escape(result.coverage_tag.value)}</span>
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
      <div class="card kpi"><div class="k">Total Cycles</div><div class="v">{html.escape(_fmt_ki(result.total_cycles))}</div><div class="sub">{_fmt_num(result.total_time_ms, 4)} ms @ {clock_ghz:.1f} GHz</div></div>
      <div class="card kpi"><div class="k">Effective MAC Util (eta_eff)</div><div class="v">{html.escape(_fmt_pct(result.aggregate_mac_util.eta_eff_engine))}</div><div class="sub">Executed: {html.escape(_fmt_pct(result.aggregate_mac_util.eta_exec_engine))}</div></div>
      <div class="card kpi"><div class="k">Graham Lower Bound T_lb(pi)</div><div class="v">{html.escape(_fmt_ki(result.lower_bounds.t_lb_pi))}</div><div class="sub">Abs LB: {html.escape(_fmt_ki(result.lower_bounds.t_phys_abs_lb))}</div></div>
      <div class="card kpi"><div class="k">Primary Bottleneck</div><div class="v" style="font-size:17px">{html.escape(result.primary_bottleneck.value)}</div><div class="sub">Coverage: {html.escape(result.coverage_tag.value)}</div></div>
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
<script id="irData" type="application/json">{embedded_json}</script>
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
