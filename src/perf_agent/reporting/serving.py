"""Render a finite Level 2 run with deterministic, scenario-scoped evidence."""

from __future__ import annotations

import html
from typing import Any

from perf_agent.ir.base import EvidenceRegistry, EvidenceType, to_serializable

_METRICS = {'queue_ns': 'Queue', 'ttft_ns': 'TTFT', 'latency_ns': 'End to end', 'avg_tpot_ns': 'Mean TPOT'}


def _cell(value: Any) -> str:
    if value is None:
        return 'N/A'
    return html.escape(str(value)).replace('|', '&#124;').replace('\n', ' ').replace('\r', ' ')


def serving_reports(result: dict[str, Any]) -> dict[str, Any]:
    report = to_serializable(result)
    summary = report['summary']
    evidence = EvidenceRegistry()
    ids = {}
    for metric, values in summary.items():
        if isinstance(values, str):
            continue
        for suffix, value in (values.items() if isinstance(values, dict) else [('', values)]):
            name = f'{metric}.{suffix}' if suffix else metric
            unit = {'request_count': 'requests', 'output_tokens_per_s': 'tokens/s', 'peak_kv_live_bytes': 'B',
                    'peak_kv_reserved_bytes': 'B'}.get(metric, 'ns')
            record = evidence.register(namespace='serving', metric_name=name, value=value, unit=unit,
                source=f"serving_scenario.json#{report['scenario_hash']}", commit_sha='',
                evidence_type=EvidenceType.ESTIMATED, coverage_tag=result['coverage_tag'],
                formula='nearest_rank over eligible requests' if suffix else 'simulate_serving',
                notes='Finite scenario with supplied service times')
            ids[name] = record.evidence_id
    lines = [
        '# Level 2 serving scenario', '',
        f"{report['result_verdict']} · {report['watermark']} · {report['coverage_tag']}", '',
        f"The {_cell(report['source_id'])} scenario completes {summary['request_count']} requests in "
        f"{summary['makespan_ns']} ns at {summary['output_tokens_per_s']:.6f} output tokens/s.", '',
        f"Scenario SHA-256 `{report['scenario_hash']}`", '',
        'The FIFO scheduler gives prefill priority. Percentiles use nearest rank across this trace. '
        'Mean TPOT excludes requests with zero decode steps.', '',
        '| Metric | P50 (ns) | P95 (ns) | P99 (ns) |', '| --- | ---: | ---: | ---: |',
    ]
    for key, label in _METRICS.items():
        cells = [_cell(summary[key][p]) for p in ('p50', 'p95', 'p99')]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines.extend(['', '## Recommended profiling counters', ''])
    lines.extend(f'- {counter}' for counter in report['recommended_profiling_counters'])
    md = '\n'.join(lines) + '\n'
    try:
        from jinja2 import Environment, PackageLoader, StrictUndefined
    except ImportError:
        page = '<!doctype html><meta charset=utf-8><pre>' + html.escape(md) + '</pre>'
    else:
        env = Environment(loader=PackageLoader('perf_agent.reporting'), autoescape=True, undefined=StrictUndefined)
        page = env.get_template('serving.html.j2').render(
            result=report, summary=summary, metrics=_METRICS, ids=ids, origin=report['requests'][0]['arrival_ns'])
    return {'summary.md': md, 'analysis.html': page,
            'evidence_manifest.json': {'scenario_hash': report['scenario_hash'], 'records': evidence.ordered_records()}}
