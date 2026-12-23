"""Persisted M2 sweeps reuse their serialized artifacts across destinations."""
import importlib.util
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.cli import main
from perf_agent.engine.sensitivity import scan_grid
from perf_agent.ir.base import canonical_json, sha256_bytes
from perf_agent.sweep_cli import SOLVER_VERSION


class SweepCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()
        cls.rows = scan_grid(cls.hw)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / 'persistent'

    def run_sweep(self, name, *extra):
        output = self.root / name
        with redirect_stdout(io.StringIO()) as stdout:
            status = main(['sweep', '--out-dir', str(output), '--cache-root', str(self.cache), *extra])
        self.assertEqual(status, 0)
        metadata = json.loads(stdout.getvalue())
        self.assertEqual(metadata, json.loads((output / 'scan_metadata.json').read_text()))
        self.assertEqual(metadata['result_sha256'], sha256_bytes((output / 'scan.json').read_bytes()))
        return metadata, output

    def cached_path(self, cache_key):
        with sqlite3.connect(self.cache / 'sweep.sqlite3') as db:
            row = db.execute('SELECT artifact FROM sweeps WHERE cache_key=?', (cache_key,)).fetchone()
        self.assertIsNotNone(row)
        return Path(row[0])

    def test_first_miss_then_hit_has_identical_result_and_no_recompute(self):
        # The fixture is a real 56-point scan. A hard failure on the second
        # call proves this is a disk-cache hit across output destinations.
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows) as compute:
            cold, first = self.run_sweep('first')
        compute.assert_called_once_with(self.hw, alpha=1.0, fusion_mask='1111111')
        self.assertFalse(cold['cache_hit'])
        with patch('perf_agent.sweep_cli.scan_grid', side_effect=AssertionError('unexpected recomputation')):
            warm, second = self.run_sweep('second')
        self.assertTrue(warm['cache_hit'])
        self.assertEqual(cold['cache_key'], warm['cache_key'])
        self.assertEqual(cold['result_sha256'], warm['result_sha256'])
        self.assertEqual((first / 'scan.json').read_bytes(), (second / 'scan.json').read_bytes())
        self.assertEqual((first / 'analysis.html').read_bytes(), (second / 'analysis.html').read_bytes())
        self.assertEqual(json.loads((second / 'scan.json').read_text()), self.rows)
        self.assertEqual(warm['points'], 56)
        self.assertTrue((second / 'analysis.html').is_file())

    def test_missing_cached_artifact_is_a_miss_and_rebuilt(self):
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows):
            cold, _ = self.run_sweep('first')
        path = self.cached_path(cold['cache_key'])
        self.assertTrue(path.is_file())
        path.unlink()
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows) as compute:
            rebuilt, output = self.run_sweep('rebuilt')
        self.assertFalse(rebuilt['cache_hit'])
        compute.assert_called_once()
        self.assertEqual(rebuilt['result_sha256'], cold['result_sha256'])
        self.assertEqual(path.read_bytes(), (output / 'scan.json').read_bytes())

    def test_corrupted_artifact_and_missing_digest_are_cache_misses(self):
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows) as compute:
            cold, output = self.run_sweep('cold')
            path = self.cached_path(cold['cache_key'])
            for index, altered in enumerate((b'[]', b'invalid JSON', None)):
                if altered is None:
                    with sqlite3.connect(self.cache / 'sweep.sqlite3') as db:
                        db.execute('UPDATE sweeps SET result_sha256=NULL')
                else:
                    path.write_bytes(altered)
                rebuilt, _ = self.run_sweep(f'rebuilt-{index}')
                self.assertFalse(rebuilt['cache_hit'])
                self.assertEqual(path.read_bytes(), (output / 'scan.json').read_bytes())
            warm, _ = self.run_sweep('warm')
            self.assertTrue(warm['cache_hit'])
            self.assertEqual(compute.call_count, 4)

    def test_legacy_index_migrates_and_solver_version_invalidates_cache(self):
        self.cache.mkdir()
        with sqlite3.connect(self.cache / 'sweep.sqlite3') as db:
            db.execute('CREATE TABLE sweeps (cache_key TEXT PRIMARY KEY, artifact TEXT NOT NULL)')
            db.execute("INSERT INTO sweeps VALUES ('legacy', 'old.json')")
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows) as compute:
            cold, _ = self.run_sweep('cold')
            with patch('perf_agent.sweep_cli.SOLVER_VERSION', 'other-solver-version'):
                updated, _ = self.run_sweep('updated')
            self.assertEqual(compute.call_count, 2)
        self.assertEqual(cold['solver_version'], SOLVER_VERSION)
        self.assertNotEqual(cold['cache_key'], updated['cache_key'])
        self.assertFalse(updated['cache_hit'])
        with sqlite3.connect(self.cache / 'sweep.sqlite3') as db:
            legacy = db.execute("SELECT result_sha256 FROM sweeps WHERE cache_key='legacy'").fetchone()
            self.assertEqual(legacy, (None,))
            digest = db.execute('SELECT result_sha256 FROM sweeps WHERE cache_key=?',
                                (cold['cache_key'],)).fetchone()
            self.assertEqual(digest, (cold['result_sha256'],))

    def test_effective_hardware_alpha_and_fusion_are_in_cache_identity(self):
        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows):
            normal, _ = self.run_sweep('base')
            skew, _ = self.run_sweep('skew', '--alpha', '2')
            unfused, _ = self.run_sweep('unfused', '--fusion-mask', '0000000')
        self.assertEqual(len({normal['cache_key'], skew['cache_key'], unfused['cache_key']}), 3)
        slower = replace(self.hw, tier_b_assumptions=replace(self.hw.tier_b_assumptions, eta_l1_default=0.75))
        with patch('perf_agent.sweep_cli.load_hardware_performance_ir', return_value=slower), \
                patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows) as compute:
            different, _ = self.run_sweep('hardware')
        compute.assert_called_once()
        self.assertNotEqual(different['cache_key'], normal['cache_key'])
        self.assertFalse(different['cache_hit'])
        relocated = replace(self.hw, hw_cfg_source_path='/different/machine/hw_cfg')
        with patch('perf_agent.sweep_cli.load_hardware_performance_ir', return_value=relocated), \
                patch('perf_agent.sweep_cli.scan_grid', side_effect=AssertionError('unexpected recomputation')):
            same, _ = self.run_sweep('relocated')
        self.assertTrue(same['cache_hit'])
        self.assertEqual(same['cache_key'], normal['cache_key'])
        # The persistent payload itself is canonical and independent of paths.
        self.assertEqual(self.cached_path(normal['cache_key']).read_text(), canonical_json(self.rows))

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'optional pyarrow dependency unavailable')
    def test_parquet_nested_system_timeline_roundtrip_and_replay(self):
        import pyarrow.parquet as pq

        with patch('perf_agent.sweep_cli.scan_grid', return_value=self.rows):
            _, first = self.run_sweep('parquet-cold', '--parquet')
        with patch('perf_agent.sweep_cli.scan_grid', side_effect=AssertionError('unexpected recomputation')):
            warm, second = self.run_sweep('parquet-warm', '--parquet')
        self.assertTrue(warm['cache_hit'])
        self.assertEqual((first / 'scan.parquet').read_bytes(), (second / 'scan.parquet').read_bytes())
        restored = pq.read_table(second / 'scan.parquet').to_pylist()
        for row in restored:
            for key in ('diagnostics', 'timeline', 'system_timeline', 'step_cycles',
                        'recommended_profiling_counters'):
                row[key] = json.loads(row[key])
        self.assertEqual(restored, json.loads((second / 'scan.json').read_text()))
