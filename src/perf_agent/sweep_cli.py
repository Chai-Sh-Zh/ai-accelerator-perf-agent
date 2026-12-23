"""Deterministic M2 scan export and persistent cache."""

from __future__ import annotations

import argparse
import html
import json
import math
import sqlite3
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from perf_agent import __version__ as ENGINE_VERSION
from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.calibration.cli import add_tier1_options, apply_tier1_options
from perf_agent.engine.sensitivity import (
    CHUNK_SIZES,
    DECODE_BATCHES,
    DECODE_CONTEXTS,
    PREFILL_SEQUENCES,
    SCENARIO_OVERRIDES,
    scan_grid,
)
from perf_agent.ir.base import BottleneckLabel, canonical_json, sha256_bytes, sha256_obj

# Increment whenever the sweep model or the fixed grid changes independently
# of a package release. Rendering changes alone can reuse cached scan data.
SOLVER_VERSION = 'm2-sweep-v3'


def register_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("sweep", help="Run the fixed 56-point M2 sensitivity grid")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--hw-cfg-dir", type=Path)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--fusion-mask", default="1111111")
    parser.add_argument("--parquet", action="store_true", help="Also emit scan.parquet when pyarrow is available")
    add_tier1_options(parser)


_BOTTLENECK_COLORS = {
    BottleneckLabel.COMPUTE_TENSOR.value: 'tensor',
    BottleneckLabel.STEADY_DDR_WEIGHT.value: 'weights',
    BottleneckLabel.STEADY_DDR_KV.value: 'kv',
    BottleneckLabel.STEADY_L1L0.value: 'sram',
    BottleneckLabel.LOAD_IMBALANCE_ALIGNMENT.value: 'alignment',
}


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _number(value: object) -> str:
    if value is None:
        return '—'
    return f'{value:,.2f}' if isinstance(value, (float, int)) else _esc(value)


def _point_title(row: dict) -> str:
    if row['phase'] == 'prefill':
        return (f"Prefill S={row['sequence']}, requested Tc={row['chunk_size']}, "
                f"effective Tc={row['effective_chunk_size']}")
    if row['output_tokens'] == 128:
        return f"Decode accumulation B={row['batch']}, L0={row['context']}, output=128"
    return f"Decode step B={row['batch']}, L={row['context']}"


def _point_cell(index: int, row: dict) -> str:
    title = _esc(_point_title(row))
    if row['verdict'] == 'COMPLETE':
        style = _BOTTLENECK_COLORS.get(row['bottleneck'], 'other')
        label = _esc(row['bottleneck'])
        value = _number(row['prediction_cycles'] / 1e6) + ' M'
        if row['best_chunk']:
            style += ' best'
            label += ' · lowest cycles'
            title = _esc(_point_title(row) + ' · lowest predicted cycles among feasible Tc values for this S')
        if row['chunk_size'] != row['effective_chunk_size']:
            label += f" · effective Tc={row['effective_chunk_size']}"
    else:
        style, value = 'invalid', 'INVALID'
        label = _esc(', '.join(row['diagnostics']))
    return (f'<td><a class="point-cell {style}" href="#point-{index}" title="{title}">'
            f'<strong>{value}</strong><small>{label}</small></a></td>')


def _phase_map(rows: list[dict], *, prefill: bool) -> str:
    if prefill:
        name, title, axes = 'prefill', 'Prefill S × Tc', 'S / requested Tc'
        columns = CHUNK_SIZES
        coordinates = [(sequence, 0, f'{sequence:,}') for sequence in PREFILL_SEQUENCES]
    else:
        name, title, axes = 'decode', 'Decode B × L', 'B / L or L0'
        columns = DECODE_CONTEXTS
        coordinates = [(batch, 1, str(batch)) for batch in DECODE_BATCHES] + [(1, 128, '1 × 128 steps')]
    cells = {}
    for index, row in enumerate(rows):
        if row['phase'] == name:
            vertical, horizontal = ((row['sequence'], row['chunk_size']) if prefill
                                    else (row['batch'], row['context']))
            cells[vertical, row['output_tokens'], horizontal] = _point_cell(index, row)
    header = ''.join(f'<th scope="col">{column:,}</th>' for column in columns)
    body = []
    for vertical, output, label in coordinates:
        items = ''.join(cells[vertical, output, column] for column in columns)
        body.append(f'<tr><th scope="row">{label}</th>{items}</tr>')
    return (f'<section id="{name}"><h2>{title}</h2><div class="table-scroll"><table class="heatmap">'
            f'<thead><tr><th>{axes}</th>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div></section>')


def _gantt(index: int, events: list[dict], full_prediction: float) -> str:
    """Project every event onto the same linear time axis. Keep exact values in data attributes."""
    if not events:
        return '<p>No DES timeline is available for this invalid point.</p>'
    span = max(e['end'] for e in events) or 1.0
    path, tracks = [], []
    for number, event in enumerate(events):
        anchor = f'event-{index}-{number}'
        start, end = event['start'], event['end']
        left, width = 100 * start / span, 100 * (end - start) / span
        op_id = _esc(event['op_id'])
        engine = _esc(event['engine'])
        layer = _esc(event['layer'])
        blocker = _esc(event['blocked_by'] or '—')
        marker = ' critical' if event['critical'] else ''
        if event['critical']:
            path.append(f'<a href="#{anchor}">{op_id}</a>')
        tracks.append(
            f'<details id="{anchor}" class="gantt-row{marker}" data-layer="{layer}" '
            f'data-start="{start}" data-end="{end}"><summary>'
            f'<code>{op_id}</code><span>{layer} · {engine}</span>'
            f'<span class="gantt-track"><span class="gantt-bar" style="left:{left:.8f}%;width:{width:.8f}%"></span></span>'
            f'<span class="time">{_number(end-start)} c</span></summary>'
            f'<p>Start {_number(start)} c · End {_number(end)} c · Blocked by {blocker} '
            f'· Critical path {"yes" if event["critical"] else "no"}</p></details>')
    return ('<h4>Representative DES critical path</h4>'
            '<p class="critical-path" data-field="critical_path" data-scope="representative-trace">'
            f'{" → ".join(path)}</p>'
            '<h4>DES timeline Gantt</h4><p>First chunk or step only. The compressed trace shows Layer 0 '
            '(Dense) and one representative MoE layer. Totals include all 27 MoE layers and every chunk or '
            'decode step. Orange bars mark the critical path within this trace. Select an operator '
            'to inspect timing and blockers.</p>'
            f'<p>Representative axis from 0 to {_number(span)} cycles · Full system prediction '
            f'{_number(full_prediction)} cycles</p>'
            f'<div class="gantt" data-representative-span="{span}" data-full-prediction="{full_prediction}">'
            f'{"".join(tracks)}</div>')


def _system_gantt(row: dict) -> str:
    """Emit the complete segment axis and an offline explorer for each layer."""
    timeline = row['system_timeline']
    if not timeline:
        return ''
    span = row['prediction_cycles']
    kind = 'Step' if row['phase'] == 'decode' else 'Chunk'
    bars = []
    options = []
    for segment in timeline['segments']:
        start, end, i = segment['start'], segment['end'], segment['index']
        left, width = start * 100 / span, (end - start) * 100 / span
        label = f'{kind} {i} · {_number(start)} to {_number(end)} cycles'
        bars.append(f'<button type="button" class="segment" data-start="{start}" data-end="{end}" '
                    f'style="left:{left:.10f}%;width:{width:.10f}%" title="{label}" aria-label="{label}"></button>')
        options.append(f'<option>{label}</option>')
    # Keep numeric fields intact and prevent metadata ending the JSON element.
    payload = json.dumps(timeline, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return (f'<div class="system-gantt" data-field="system_timeline" data-span="{span}">'
            '<h4>Full system Gantt</h4>'
            '<p>Every segment runs embedding → Dense → 27 sequential copies of a representative MoE layer. '
            'The LM head runs on the final prefill chunk and every decode step. Each layer starts when '
            'the previous one finishes. The highlighted operator chains form the critical path under '
            'these barriers. Timing assumes identical MoE routing and mapping across layers.</p>'
            f'<div class="axis"><span>0 cycles</span><span>{len(bars)} {kind.lower()}(s)</span>'
            f'<span>{_number(span)} cycles</span></div><div class="segments">{"".join(bars)}</div>'
            f'<label>{kind} <select class="segment-selector">{"".join(options)}</select></label>'
            '<p class="segment-info"></p><div class="layers"></div>'
            '<label>Layer or I/O <select class="layer-selector"></select></label>'
            '<p class="layer-info" aria-live="polite"></p>'
            '<p>Orange marks the critical path. Blue marks concurrent work outside that path. '
            'Select an operator for absolute cycle times and its blocker.</p>'
            '<div class="layer-events"></div>'
            f'<script type="application/json">{payload}</script></div>')


def _drilldown(rows: list[dict]) -> str:
    """Index representative operator events by layer group and execution phase."""
    groups = {}
    for index, row in enumerate(rows):
        for number, event in enumerate(row['timeline']):
            operators = groups.setdefault(event['layer'], {})
            phases = operators.setdefault(event['op_id'], {})
            duration = _number(event['end'] - event['start'])
            phases.setdefault(row['phase'], []).append(
                f'<li><a href="#point-{index}">{_esc(_point_title(row))}</a> · '
                f'<a href="#event-{index}-{number}">{duration} cycles on {_esc(event["engine"])}</a></li>')

    labels = {'dense': 'Layer 0 Dense', 'moe': 'Layers 1–27 MoE', 'io': 'Embedding and LM head'}
    body = ['<section id="drilldown"><h2>System → Layer Group → Operator → Phase</h2>',
            '<details id="drill-system" data-level="system"><summary>System · MiniCPM5</summary>',
            '<p>Choose an operator to compare its first chunk or step across feasible points. '
            'The MoE group uses one representative trace for 27 layers. Select a workload to see its '
            'total or a duration to inspect the corresponding DES event.</p>']
    for group, operators in groups.items():
        body.append(f'<details data-level="layer-group"><summary>{_esc(labels[group])}</summary>')
        for op, phases in operators.items():
            body.append(f'<details data-level="operator"><summary>{_esc(op)}</summary>')
            for phase, links in phases.items():
                body.append(f'<details data-level="phase"><summary>{_esc(phase.title())} · {len(links)} points'
                            f'</summary><ul>{"".join(links)}</ul></details>')
            body.append('</details>')
        body.append('</details>')
    body.append('</details></section>')
    return ''.join(body)


def _decode_steps(row: dict) -> str:
    steps = row['step_cycles']
    if len(steps) <= 1:
        return ''
    body = ''.join(f'<tr><td>{i}</td><td>{row["context"] + i}</td><td>{_number(step)}</td>'
                   f'<td>{_number(math.fsum(steps[:i]))}</td></tr>' for i, step in enumerate(steps, 1))
    return (f'<details class="steps"><summary>Decode accumulation · {len(steps)} steps</summary>'
            '<div class="table-scroll"><table><thead><tr><th>Step</th><th>L</th><th>Cycles</th>'
            f'<th>Cumulative cycles</th></tr></thead><tbody>{body}</tbody></table></div></details>')


def _point_detail(index: int, row: dict) -> str:
    metrics = [('Prediction cycles', 'prediction_cycles'), ('Physical bound cycles', 'bound_cycles'),
               ('Useful cycles', 'useful_cycles'), ('Executed cycles', 'executed_cycles'),
               ('DDR read bytes', 'ddr_read_bytes'), ('DDR write bytes', 'ddr_write_bytes'),
               ('L1 bytes', 'l1_bytes'), ('Bottleneck', 'bottleneck')]
    values = ''.join(f'<div><dt>{label}</dt><dd>{_number(row[field])}</dd></div>' for label, field in metrics)
    counters = ' · '.join(f'<code>{_esc(counter)}</code>' for counter in row['recommended_profiling_counters'])
    diagnostic = '<p class="invalid">' + _esc(', '.join(row['diagnostics'])) + '</p>' if row['diagnostics'] else ''
    return (f'<details class="point-detail" id="point-{index}"><summary>{_esc(_point_title(row))} · '
            f'{_esc(row["verdict"])} · {_esc(row["coverage_tag"])}</summary>'
            f'{diagnostic}<dl>{values}</dl>{_decode_steps(row)}'
            f'<h4>Recommended profiling counters</h4><p data-field="recommended_profiling_counters">{counters or "—"}</p>'
            f'{_system_gantt(row)}'
            f'{_gantt(index, row["timeline"], row["prediction_cycles"])}'
            f'<a href="#{_esc(row["phase"])}">Back to phase map</a></details>')


_CSS = '''
:root{font:15px system-ui,sans-serif;color:#182f43;background:#f4f7fa;font-variant-numeric:tabular-nums}
body{max-width:1320px;margin:24px auto;padding:0 18px}h1,h2,h4{margin:.4em 0}header>strong{color:#935000}
header,section,.point-detail{background:white;border:1px solid #d8e0e7;border-radius:9px;padding:1rem;margin:.6rem 0}
a{color:#125d89}nav a{margin-right:1rem}summary,button{cursor:pointer;font-weight:600}summary{padding:.4rem 0}
header details{margin-top:.75rem}code,dd{overflow-wrap:anywhere}.table-scroll{overflow:auto}table{border-collapse:collapse;width:100%}
th,td{border:1px solid #d8e0e7;padding:5px;text-align:center}th{background:#eaf0f5}.heatmap{min-width:780px;table-layout:fixed}
.point-cell{display:flex;min-height:4.2rem;flex-direction:column;justify-content:center;gap:.3em;text-decoration:none;
 border-radius:6px;padding:5px;color:inherit;overflow-wrap:anywhere}.point-cell:hover{box-shadow:inset 0 0 0 2px #244564}
.tensor{background:#d9f4e8}.weights{background:#dbeafe}.kv{background:#e6ddfa}.sram{background:#ddf4fa}
.alignment{background:#ffefca}.other{background:#e8edf3}.invalid{background:#ffe3df;color:#8b2117}.best{outline:2px solid #bb7c00}
.point-detail:target,.gantt-row:target{outline:2px solid #126795}dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.75em}
dt{color:#52667b}dd{margin:0;font-weight:600}.gantt,.layer-events{overflow:auto;margin-bottom:1rem}.gantt-row{min-width:850px;border-bottom:1px solid #ecf0f6}
.gantt-row summary{display:grid;grid-template-columns:290px 115px 1fr 140px;gap:.5em;align-items:center;font-size:.9rem;font-weight:400}
.gantt-track{display:block;position:relative;height:16px;background:repeating-linear-gradient(90deg,#f5f7fa 0,#f5f7fa 9.8%,#dbe3ec 10%)}
.gantt-bar{position:absolute;top:2px;height:12px;min-width:1px;background:#3e7ba7;border-radius:2px}.critical .gantt-bar{background:#c66416}
.axis{display:flex;justify-content:space-between;gap:.5rem;font-size:.85rem}.system-gantt select{max-width:100%;padding:.35rem}
.segments,.layers{position:relative;height:28px;margin:.4rem 0 .7rem;background:#ecf0f6}
.segments button,.layers button{position:absolute;top:0;height:100%;padding:0;border:0;background:#36678b;color:white;overflow:hidden}
.segments button:nth-child(even),.layers button:nth-child(even){background:#6589a5}
.system-gantt button[aria-pressed="true"],.system-gantt button:hover{background:#a04f10;outline:2px solid #612d09;z-index:1}
#drilldown details details{margin-left:1rem;padding-left:.75rem;border-left:2px solid #d8e0e7}
#drilldown ul{line-height:1.7;padding-left:1.25rem}
.time{text-align:right}.steps .table-scroll{max-height:300px}#grid{font-size:.85rem}#grid td{white-space:nowrap}
'''

_SCRIPT = '''
function initTimeline(panel) {
    const {segments, templates} = JSON.parse(panel.querySelector('script').textContent);
    const segmentSelect = panel.querySelector('.segment-selector');
    const layerSelect = panel.querySelector('.layer-selector');
    const bars = panel.querySelectorAll('.segment');
    const layers = panel.querySelector('.layers');
    const events = panel.querySelector('.layer-events');
    const cycles = new Intl.NumberFormat('en-US', {maximumFractionDigits: 2});
    const range = (start, end) => cycles.format(start) + ' to ' + cycles.format(end) + ' cycles';
    const choices = [];
    function showLayer(i) {
        layerSelect.selectedIndex = i;
        const {group, copy, start, end} = choices[i];
        Array.from(layers.children).forEach((bar, j) => bar.setAttribute('aria-pressed', i === j));
        panel.querySelector('.layer-info').textContent = 'Layer axis · ' + range(start, end);
        const op = id => id.replace('layer_01.', 'layer_' + String(copy + 1).padStart(2, '0') + '.');
        events.replaceChildren();
        templates[group.template].forEach((event, j) => {
            const [a, b] = group.times[j];
            const row = document.createElement('details');
            row.className = 'gantt-row' + (event.critical ? ' critical' : '');
            row.dataset.start = start + a;
            row.dataset.end = b === group.layer_cycles ? end : start + b;
            const summary = document.createElement('summary');
            const label = document.createElement('code');
            label.textContent = op(event.op_id);
            const engine = document.createElement('span');
            engine.textContent = event.engine;
            const track = document.createElement('span');
            track.className = 'gantt-track';
            const bar = document.createElement('span');
            bar.className = 'gantt-bar';
            bar.style.left = 100 * a / group.layer_cycles + '%';
            bar.style.width = 100 * (b - a) / group.layer_cycles + '%';
            track.append(bar);
            const duration = document.createElement('span');
            duration.className = 'time';
            duration.textContent = cycles.format(b - a) + ' c';
            summary.append(label, engine, track, duration);
            const info = document.createElement('p');
            const blocker = event.blocked_by ? op(event.blocked_by) : start ? 'previous layer or segment barrier' : '—';
            info.textContent = range(row.dataset.start, row.dataset.end) + ' · Blocked by ' + blocker +
                ' · Critical path ' + (event.critical ? 'yes' : 'no');
            row.append(summary, info);
            events.append(row);
        });
    }
    function showSegment(i) {
        segmentSelect.selectedIndex = i;
        bars.forEach((bar, j) => bar.setAttribute('aria-pressed', i === j));
        const segment = segments[i];
        const span = segment.end - segment.start;
        const previous = layerSelect.selectedIndex;
        panel.querySelector('.segment-info').textContent = 'Segment axis · ' + range(segment.start, segment.end) +
            ' · ' + segment.past_tokens + ' past tokens · ' + segment.query_tokens + ' query tokens';
        choices.length = 0;
        layers.replaceChildren();
        layerSelect.replaceChildren();
        for (const group of segment.groups) {
            for (let copy = 0; copy < group.copies; copy++) {
                const start = group.start + copy * group.layer_cycles;
                const end = copy + 1 === group.copies ? group.end : group.start + (copy + 1) * group.layer_cycles;
                const name = {embedding:'Embedding', dense:'Layer 0 Dense', moe:'Layer ' + (copy + 1) + ' MoE',
                              head:'Output and LM head'}[group.name];
                const j = choices.length;
                choices.push({group, copy, start, end});
                layerSelect.add(new Option(name, j));
                const button = document.createElement('button');
                button.type = 'button';
                button.title = name + ' · ' + range(start, end);
                button.setAttribute('aria-label', button.title);
                button.style.left = 100 * (start - segment.start) / span + '%';
                button.style.width = 100 * (end - start) / span + '%';
                button.onclick = () => showLayer(j);
                layers.append(button);
            }
        }
        showLayer(previous >= 0 && previous < choices.length ? previous : 2);
    }
    bars.forEach((bar, i) => bar.onclick = () => showSegment(i));
    segmentSelect.onchange = () => showSegment(segmentSelect.selectedIndex);
    layerSelect.onchange = () => showLayer(layerSelect.selectedIndex);
    showSegment(0);
}
document.querySelectorAll('.system-gantt').forEach(initTimeline);
function reveal(hash) {
    const target = document.getElementById(hash.slice(1));
    if (!(target instanceof HTMLDetailsElement)) return;
    for (let node = target; node; node = node.parentElement) {
        if (node instanceof HTMLDetailsElement) node.open = true;
    }
    target.scrollIntoView();
}
window.addEventListener('hashchange', () => reveal(location.hash));
document.querySelectorAll('a[href^="#"]').forEach(a => a.addEventListener('click', () => reveal(a.hash)));
reveal(location.hash);
document.querySelectorAll('#grid button').forEach((button, i) => {
    let order = 1;
    button.onclick = () => {
        const body = button.closest('table').tBodies[0];
        const value = row => row.cells[i].textContent;
        const compare = (a, b) => Number.isFinite(+a) && Number.isFinite(+b) ? +a - +b : a.localeCompare(b);
        [...body.rows].sort((a, b) => order * compare(value(a), value(b))).forEach(row => body.append(row));
        order *= -1;
    };
});
'''


def _html(rows: list[dict], *, metadata: dict, parquet: bool) -> str:
    """Render a self-contained, stable report. Run-specific timings stay in scan_metadata.json."""
    fields = ('phase', 'batch', 'sequence', 'chunk_size', 'effective_chunk_size', 'context',
              'output_tokens', 'verdict', 'prediction_cycles', 'bottleneck')
    header = ''.join(f'<th><button type="button">{field}</button></th>' for field in fields)
    table = ''.join('<tr>' + ''.join(f'<td>{_esc(row[field]) if row[field] is not None else "—"}</td>'
                                     for field in fields) + f'<td><a href="#point-{i}">Details</a></td></tr>'
                    for i, row in enumerate(rows))
    complete = sum(row['verdict'] == 'COMPLETE' for row in rows)
    links = '<a href="scan.parquet">Parquet</a>' if parquet else ''
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>M2 sensitivity sweep</title><style>{_CSS}</style></head><body>
<header><strong>SCENARIO_ASSUMED · Level 1 · extrapolated</strong><h1>M2 sensitivity sweep</h1>
<p>{len(rows)} fixed points · {complete} complete · {len(rows) - complete} invalid
 · α={_esc(metadata['alpha'])} · F1–F7={_esc(metadata['fusion_mask'])}</p>
<nav><a href="scan.json">Scan data</a> <a href="scan_metadata.json">Run metadata</a> {links}</nav>
<details><summary>Provenance</summary><p>Hardware commit <code>{_esc(metadata['hw_cfg_commit_sha'])}</code></p>
<p>Solver <code>{_esc(SOLVER_VERSION)}</code> · package <code>{_esc(ENGINE_VERSION)}</code></p>
<p>Scenario overrides</p><pre>{_esc(canonical_json(SCENARIO_OVERRIDES))}</pre>
<p>Calibration scope</p><pre>{_esc(canonical_json(metadata.get('calibration')))}</pre>
<p>Cache key <code>{_esc(metadata['cache_key'])}</code></p>
<p>Scan SHA-256 <code>{_esc(metadata['result_sha256'])}</code></p></details></header>
<p>Each cell shows predicted cycles in millions and its dominant resource. Select a cell for details.
A gold outline marks the lowest predicted cycles among feasible chunk sizes for that sequence.</p>
{_phase_map(rows, prefill=True)}
<p>Effective Tc = min(S, requested Tc). Each chunk of n tokens with p past tokens attends to
n × p + n × (n + 1) / 2 query-key pairs per head.</p>
{_phase_map(rows, prefill=False)}
<p>Single-step L includes the current token. The last row starts with L0 past tokens and sums
128 steps at L0 + 1 through L0 + 128. Each step reads 1,024 × B × (L − 1) bytes of past KV per layer,
or 28,672 × B × (L − 1) bytes across all 28 layers.</p>
{_drilldown(rows)}
<h2>Point details</h2>
{''.join(_point_detail(index, row) for index, row in enumerate(rows))}
<section><h2>All points</h2><div class="table-scroll"><table id="grid">
<thead><tr>{header}<th>Report</th></tr></thead><tbody>{table}</tbody></table></div></section>
<script>{_SCRIPT}</script></body></html>'''


def _write_parquet(path: Path, rows: list[dict]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Parquet output requires the optional pyarrow dependency") from exc
    # Nested timelines/counters remain JSON strings so the schema is stable on
    # pyarrow versions with different list inference behavior.
    flat = []
    for row in rows:
        out = dict(row)
        for key in ("diagnostics", "timeline", "step_cycles", "recommended_profiling_counters"):
            out[key] = canonical_json(out[key])
        # The new column already passed through canonical_json on export. Keep
        # all segments in compact JSON to limit the warm path's export time.
        out["system_timeline"] = json.dumps(row["system_timeline"], sort_keys=True,
                                            separators=(',', ':'), allow_nan=False)
        flat.append(out)
    pq.write_table(pa.Table.from_pylist(flat), path, compression="zstd", use_dictionary=False)


def _lookup(db: Path, cache_key: str) -> bytes | None:
    with sqlite3.connect(db) as conn:
        # Serialize migration if multiple workers open a pre-digest cache.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("CREATE TABLE IF NOT EXISTS sweeps (cache_key TEXT PRIMARY KEY, "
                     "artifact TEXT NOT NULL, result_sha256 TEXT)")
        if 'result_sha256' not in {col[1] for col in conn.execute('PRAGMA table_info(sweeps)')}:
            conn.execute("ALTER TABLE sweeps ADD COLUMN result_sha256 TEXT")
        row = conn.execute("SELECT artifact, result_sha256 FROM sweeps WHERE cache_key=?",
                           (cache_key,)).fetchone()
    if not row or not row[1]:
        return None
    try:
        payload = Path(row[0]).read_bytes()
    except OSError:
        return None
    return payload if sha256_bytes(payload) == row[1] else None


def _store(db: Path, cache_key: str, payload: bytes) -> None:
    target = db.parent.resolve() / (cache_key + '.json')
    with TemporaryDirectory(dir=target.parent) as tmp:
        artifact = Path(tmp) / target.name
        artifact.write_bytes(payload)
        artifact.replace(target)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT OR REPLACE INTO sweeps (cache_key, artifact, result_sha256) VALUES (?, ?, ?)",
                     (cache_key, str(target), sha256_bytes(payload)))


def run(args: argparse.Namespace) -> int:
    hw = apply_tier1_options(args, load_hardware_performance_ir(hw_cfg_dir=args.hw_cfg_dir))
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        raise ValueError("--alpha must be finite and positive")
    cache_root = args.cache_root or (args.out_dir / ".cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    db = cache_root / "sweep.sqlite3"
    settings = {"alpha": args.alpha, "fusion_mask": args.fusion_mask, "solver_version": SOLVER_VERSION,
                "engine_version": ENGINE_VERSION, "assumption_overrides": SCENARIO_OVERRIDES}
    cache_key = sha256_obj({"hw": hw.canonical_identity_payload(), **settings})
    start = time.perf_counter()
    payload = _lookup(db, cache_key)
    cache_hit = payload is not None
    if payload is None:
        rows = scan_grid(hw, alpha=args.alpha, fusion_mask=args.fusion_mask)
        payload = canonical_json(rows).encode("utf-8")
        _store(db, cache_key, payload)
    # Render both paths from the same canonical values, including any rounding.
    rows = json.loads(payload)
    elapsed = time.perf_counter() - start
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "scan.json").write_bytes(payload)
    calibration = {"version": hw.measured_effective.calibration_version,
                   "cache_state": args.cache_state, "sw_revision": args.sw_revision,
                   "coverage_tag": "extrapolated"}
    metadata = {"cache_key": cache_key, "cache_hit": cache_hit, "points": len(rows),
                "calibration": calibration,
                "elapsed_seconds": elapsed, "result_sha256": sha256_bytes(payload),
                "hw_cfg_commit_sha": hw.hw_cfg_commit_sha, **settings}
    (args.out_dir / "scan_metadata.json").write_text(canonical_json(metadata), encoding="utf-8")
    if args.parquet:
        _write_parquet(args.out_dir / "scan.parquet", rows)
    report = _html(rows, metadata=metadata, parquet=args.parquet)
    (args.out_dir / "analysis.html").write_text(report, encoding="utf-8")
    print(canonical_json(metadata), end="")
    return 0
