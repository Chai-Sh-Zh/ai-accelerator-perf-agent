"""Offline M2 report maps point back to the frozen scan records."""
import html.parser
import json
import unittest

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.sensitivity import scan_grid
from perf_agent.ir.base import sha256_obj
from perf_agent.sweep_cli import _html


class _LinksAndDetails(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []
        self.phase_point_links = []
        self.open_detail = None
        self.nested_detail_depth = 0
        self.details = {}
        self.level_stack = []
        self.event_links = {}
        self.gantt_scopes = {}
        self.system_scopes = {}
        self.segments = {}
        self.embedded = []
        self.json_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ids.add(attrs['id'])
        if tag == 'details':
            self.level_stack.append(attrs.get('data-level'))
        if tag == 'div' and attrs.get('class') == 'gantt':
            self.gantt_scopes[self.open_detail] = (float(attrs['data-representative-span']),
                                                   float(attrs['data-full-prediction']))
        if tag == 'div' and attrs.get('class') == 'system-gantt':
            self.system_scopes[self.open_detail] = float(attrs['data-span'])
        if tag == 'button' and attrs.get('class') == 'segment':
            self.segments.setdefault(self.open_detail, []).append(
                (float(attrs['data-start']), float(attrs['data-end'])))
        if tag == 'script' and attrs.get('type') == 'application/json':
            self.json_script = True
        if tag == 'a' and 'href' in attrs:
            self.hrefs.append(attrs['href'])
            levels = tuple(level for level in self.level_stack if level)
            if 'phase' in levels and attrs['href'].startswith('#event-'):
                self.event_links[attrs['href']] = levels
            if 'point-cell' in attrs.get('class', '').split():
                self.phase_point_links.append(attrs['href'])
        if tag == 'details' and attrs.get('id', '').startswith('point-'):
            self.open_detail = attrs['id']
            self.nested_detail_depth = 0
            self.details[self.open_detail] = []
        elif tag == 'details' and self.open_detail is not None:
            self.nested_detail_depth += 1

    def handle_endtag(self, tag):
        if tag == 'script':
            self.json_script = False
        if tag == 'details' and self.level_stack:
            self.level_stack.pop()
        if tag == 'details' and self.open_detail is not None:
            if self.nested_detail_depth:
                self.nested_detail_depth -= 1
            else:
                self.open_detail = None

    def handle_data(self, data):
        if self.json_script:
            self.embedded.append(json.loads(data))
            return
        if self.open_detail is not None:
            self.details[self.open_detail].append(data)


class SweepHtmlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = scan_grid(load_hardware_performance_ir())
        cls.metadata = {
            'alpha': 1.0,
            'fusion_mask': '1111111',
            'hw_cfg_commit_sha': 'test-hardware-commit',
            'cache_key': 'test-cache-key',
            'calibration': {'version': None, 'cache_state': None, 'sw_revision': None,
                            'coverage_tag': 'extrapolated'},
            'result_sha256': sha256_obj(cls.rows),
        }
        cls.report = _html(cls.rows, metadata=cls.metadata, parquet=True)
        cls.parsed = _LinksAndDetails()
        cls.parsed.feed(cls.report)

    def test_phase_maps_cover_grid_points_and_effective_tc(self):
        self.assertIn('Prefill S × Tc', self.report)
        self.assertIn('Decode B × L', self.report)
        self.assertIn('1 × 128 steps', self.report)
        self.assertIn('Effective Tc = min(S, requested Tc)', self.report)
        self.assertEqual(len(self.parsed.phase_point_links), 56)
        for href in self.parsed.hrefs:
            if href.startswith('#'):
                self.assertIn(href[1:], self.parsed.ids)
        for index in range(56):
            self.assertIn(f'point-{index}', self.parsed.ids)
        # The three Tc>S requested cells remain visible while pointing out the clamped execution shape.
        for index in (1, 2, 3):
            text = ''.join(self.parsed.details[f'point-{index}'])
            self.assertIn('effective Tc=512', text)

    def test_details_preserve_critical_events_counters_and_step_data(self):
        complete_index = next(i for i, row in enumerate(self.rows) if row['verdict'] == 'COMPLETE')
        row = self.rows[complete_index]
        detail_text = ''.join(self.parsed.details[f'point-{complete_index}'])
        self.assertIn('DES critical path', detail_text)
        self.assertIn('DES timeline Gantt', detail_text)
        self.assertIn('Layer 0 (Dense) and one representative MoE layer', detail_text)
        self.assertIn('Totals include all 27 MoE layers', detail_text)
        self.assertIn(row['recommended_profiling_counters'][0], detail_text)
        critical_ids = [event['op_id'] for event in row['timeline'] if event['critical']]
        self.assertTrue(critical_ids)
        for op_id in critical_ids:
            self.assertIn(op_id, detail_text)
        self.assertIn('data-layer=', self.report)
        accumulation = next(i for i, item in enumerate(self.rows) if item['output_tokens'] == 128
                            and item['verdict'] == 'COMPLETE')
        accum_text = ''.join(self.parsed.details[f'point-{accumulation}'])
        self.assertIn('Decode accumulation', accum_text)
        self.assertIn('Cumulative cycles', accum_text)

    def test_four_level_drilldown_and_per_point_time_axes(self):
        self.assertIn('drill-system', self.parsed.ids)
        self.assertIn('Layer 0 Dense', self.report)
        self.assertIn('Layers 1–27 MoE', self.report)
        self.assertIn('Representative DES critical path', self.report)
        self.assertIn('First chunk or step only', self.report)
        self.assertIn('Full system prediction', self.report)
        self.assertEqual({level for _, _, level, _ in self.parsed.details.items()} if False else
                         {level for level in ('system', 'layer-group', 'operator', 'phase')
                          if f'data-level="{level}"' in self.report},
                         {'system', 'layer-group', 'operator', 'phase'})
        links = {}
        for index, row in enumerate(self.rows):
            point = f'point-{index}'
            if row['verdict'] == 'INVALID':
                self.assertNotIn(point, self.parsed.gantt_scopes)
                continue
            span, prediction = self.parsed.gantt_scopes[point]
            self.assertEqual(span, max(event['end'] for event in row['timeline']))
            self.assertEqual(prediction, row['prediction_cycles'])
            self.assertLess(span, prediction)
            for event_index in range(len(row['timeline'])):
                links[f'#event-{index}-{event_index}'] = ('system', 'layer-group', 'operator', 'phase')
        self.assertEqual(set(self.parsed.event_links), set(links))
        self.assertTrue(all(levels == ('system', 'layer-group', 'operator', 'phase')
                            for levels in self.parsed.event_links.values()))

    def test_full_system_axes_and_segment_controls(self):
        self.assertIn('Full system Gantt', self.report)
        self.assertIn('identical MoE routing and mapping across layers', self.report)
        self.assertIn('class="segment-selector"', self.report)
        self.assertIn('class="layer-selector"', self.report)
        expected = []
        for i, row in enumerate(self.rows):
            point = f'point-{i}'
            if row['verdict'] != 'COMPLETE':
                self.assertNotIn(point, self.parsed.system_scopes)
                continue
            self.assertEqual(self.parsed.system_scopes[point], row['prediction_cycles'])
            segments = row['system_timeline']['segments']
            self.assertEqual(self.parsed.segments[point], [(s['start'], s['end']) for s in segments])
            expected.append(row['system_timeline'])
        self.assertEqual(self.parsed.embedded, expected)

    def test_report_is_offline_self_contained_and_links_artifacts(self):
        self.assertIn('<style>', self.report)
        self.assertIn('<script>', self.report)
        self.assertIn('scan.json', self.report)
        self.assertIn('scan_metadata.json', self.report)
        self.assertIn('scan.parquet', self.report)
        self.assertIn('SCENARIO_ASSUMED', self.report)
        self.assertIn('1,024 × B × (L − 1) bytes of past KV per layer', self.report)
        self.assertIn('28,672 × B × (L − 1) bytes across all 28 layers', self.report)
        self.assertIn('vae_elem_per_cycle_per_slice', self.report)
        self.assertNotIn('https://', self.report)
        self.assertNotIn('http://', self.report)
        self.assertEqual(self.report.count('id="point-'), 56)
