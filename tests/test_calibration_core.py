"""Calibration units, diagnosis, approval, and Tier 1 application regressions."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.profiler_trace_adapter import Trace
from perf_agent.calibration.cli import add_tier1_options, apply_tier1_options
from perf_agent.calibration.core import (
    CalibrationStore,
    approve,
    correction_for,
    correction_summaries,
    coverage,
    diagnose,
    fit_calibration,
)
from perf_agent.cli import main as cli_main
from perf_agent.ir.base import RunMode, sha256_obj
from perf_agent.ir.workload import make_q_gate_proj_workload
from perf_agent.orchestrator.missing_params import evaluate_planning_parameters
from perf_agent.replay import audit_replays


def _checks() -> tuple[dict, ...]:
    return tuple(dict(tier=tier, before_passed=1, before_total=1, after_passed=1, after_total=1,
                      evidence=f"synthetic-test-report-tier-{tier}") for tier in (0, 1, 2))


def _trace(family: str, split: str, *, measured: float, predicted: float,
           transfer: int | None = None, outstanding: int | None = None) -> Trace:
    return Trace(trace_id=f"{family}-{split}", capture_id=f"capture-{family}-{split}",
                 source="rtl", tier=1, workload_family=family,
                 hw_profile="npu_a1_perform_4slice", sw_revision="compiler-sha",
                 split=split, cache_state="cold", clock_ghz=1.0,
                 clock_domain="device_cycles", host_launch_us=0.0,
                 predicted_cycles=predicted, size=4096, device_cycles=measured,
                 transfer_bytes=transfer, outstanding=outstanding)


class CalibrationCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    def test_bandwidth_fits_and_baseline_are_in_bytes_per_cycle(self) -> None:
        traces = (_trace("l1_bw", "train", measured=1000, predicted=900, transfer=102400),
                  _trace("l1_bw", "validation", measured=1000, predicted=900, transfer=102400))
        fit = fit_calibration(traces, self.hw).fits[0]
        self.assertEqual(fit.value, 102.4)
        self.assertEqual(fit.validation.mape_pct, 0.0)
        self.assertAlmostEqual(fit.baseline_validation.mape_pct, abs(900 - 1000) / 900 * 100)
        self.assertTrue(fit.eligible)

    def test_report_preserves_eight_diagnosis_steps_and_missing_checkpoints(self) -> None:
        trace = replace(_trace("l1_bw", "train", measured=1000, predicted=1000, transfer=102400),
                        replay_cycles=(980.0, 970.0))
        result = diagnose(trace)
        self.assertEqual(len(result), 8)
        self.assertEqual([r["status"] for r in result[:2]], ["observed_replay", "observed_replay"])
        self.assertTrue(all(r["status"] == "missing_replay" for r in result[2:7]))
        self.assertEqual(result[7]["status"], "unexplained_residual")

    def test_approved_tier1_round_trips_and_changes_active_parameters(self) -> None:
        traces = (
            _trace("l1_bw", "train", measured=1000, predicted=1000, transfer=896000),
            _trace("l1_bw", "validation", measured=1000, predicted=1000, transfer=896000),
            _trace("ddr_latency", "train", measured=850, predicted=1024),
            _trace("ddr_latency", "validation", measured=850, predicted=1024),
            _trace("tae_startup", "train", measured=48, predicted=64),
            _trace("tae_startup", "validation", measured=48, predicted=64),
        )
        record = fit_calibration(traces, self.hw)
        self.assertTrue(all(f.eligible for f in record.fits))
        published = approve(record, hw=self.hw, checks=_checks(), reviewer="reviewer")
        with tempfile.TemporaryDirectory() as tmp:
            store = CalibrationStore(Path(tmp))
            version = store.save(published)
            args = type("Args", (), {"calibration_store": Path(tmp), "calibration_version": version,
                                     "cache_state": "cold", "sw_revision": "compiler-sha",
                                     "ideal_overhead_ref": False, "solver": "physics-strict"})()
            parser = argparse.ArgumentParser()
            add_tier1_options(parser)
            loaded = apply_tier1_options(args, self.hw)
        self.assertEqual(loaded.measured_effective.calibration_version, version)
        self.assertAlmostEqual(loaded.active_eta_l1, 0.875)
        self.assertEqual(loaded.active_ddr_latency_cycles, 850)
        self.assertEqual(loaded.active_tae_startup_cycles, 48)
        self.assertEqual(sha256_obj(loaded.configured_spec), sha256_obj(self.hw.configured_spec))
        planning = evaluate_planning_parameters(workload=make_q_gate_proj_workload(), hw=loaded,
                                                run_mode=RunMode.OFFICIAL)
        self.assertNotIn("eta_l1", {row["field"] for row in planning.tier_b_assumptions})

    def test_tier1_cli_options_are_atomic(self) -> None:
        parser = argparse.ArgumentParser()
        add_tier1_options(parser)
        args = parser.parse_args([])
        self.assertIs(apply_tier1_options(args, self.hw), self.hw)
        args.calibration_version = "0" * 64
        with self.assertRaisesRegex(ValueError, "Supply.*together"):
            apply_tier1_options(args, self.hw)

    def test_tier4_does_not_publish_a_fit_equal_to_its_baseline(self) -> None:
        traces = tuple(replace(_trace("decode", split, measured=1000, predicted=1000), tier=4,
                               replay_cycles=(1000.0,) * 4, base_version="0" * 64)
                       for split in ("train", "validation"))
        record = fit_calibration(traces, self.hw)
        self.assertEqual(record.fits[0].baseline_validation.mape_pct, 0.0)
        self.assertEqual(record.fits[0].validation.mape_pct, 0.0)
        self.assertFalse(record.fits[0].eligible)
        with self.assertRaisesRegex(ValueError, "ineligible"):
            approve(record, hw=self.hw, checks=_checks(), reviewer="reviewer")

    def test_tier3_requires_approved_tier1_base_and_reports_scoped_coverage(self) -> None:
        base = fit_calibration(tuple(_trace("l1_bw", split, measured=1000, predicted=1000,
                                       transfer=896000) for split in ("train", "validation")), self.hw)
        base = approve(base, hw=self.hw, checks=_checks(), reviewer="tier1")
        with tempfile.TemporaryDirectory() as tmp:
            store = CalibrationStore(Path(tmp))
            base_version = store.save(base)
            upper_traces = tuple(
                replace(_trace("grouped_linear", split, measured=1100, predicted=1000),
                        tier=3, base_version=base_version, size=point,
                        trace_id=f"grouped-linear-{split}-{point}",
                        capture_id=f"capture-grouped-linear-{split}-{point}")
                for split, point in (("train", 128), ("validation", 256), ("validation", 512))
            )
            upper = fit_calibration(upper_traces, self.hw)
            self.assertTrue(upper.fits[0].eligible)
            published = approve(upper, hw=self.hw, checks=_checks(), reviewer="tier3", store=store)
            upper_version = store.save(published)
            self.assertNotEqual(base_version, upper_version)
            result = correction_for(published, group=published.fits[0].group, size=256,
                                    cache_state="cold", hw=self.hw, store=store)
            self.assertEqual(result.tier, 3)
            self.assertEqual(result.coverage_tag.value, "anchored")
            extrapolated = correction_for(published, group=published.fits[0].group, size=200,
                                          cache_state="cold", hw=self.hw, store=store)
            self.assertEqual(extrapolated.coverage_tag.value, "extrapolated")
            interpolated = correction_for(published, group=published.fits[0].group, size=384,
                                          cache_state="cold", hw=self.hw, store=store)
            self.assertEqual(interpolated.coverage_tag.value, "interpolated")
            self.assertEqual(coverage(published, group=published.fits[0].group, size=256,
                                      cache_state="cold").value, "extrapolated")
            self.assertEqual(coverage(upper, group=upper.fits[0].group, size=256,
                                      cache_state="cold", hw=self.hw, store=store).value, "extrapolated")
            self.assertEqual(result.base_version, base_version)

    def test_upper_tier_rejects_unknown_base_and_reused_capture(self) -> None:
        upper_traces = tuple(
            replace(_trace("grouped_linear", split, measured=1100, predicted=1000),
                    tier=3, base_version="0" * 64)
            for split in ("train", "validation")
        )
        record = fit_calibration(upper_traces, self.hw)
        with tempfile.TemporaryDirectory() as tmp:
            store = CalibrationStore(Path(tmp))
            with self.assertRaisesRegex(ValueError, "base"):
                approve(record, hw=self.hw, checks=_checks(), reviewer="tier3", store=store)

            base = fit_calibration(tuple(_trace("l1_bw", split, measured=1000, predicted=1000,
                                               transfer=896000) for split in ("train", "validation")), self.hw)
            base = approve(base, hw=self.hw, checks=_checks(), reviewer="tier1")
            base_version = store.save(base)
            reused = tuple(replace(item, base_version=base_version,
                                   capture_id=(base.traces[0].capture_id if item.split == "train"
                                               else item.capture_id))
                           for item in upper_traces)
            reused = fit_calibration(reused, self.hw)
            with self.assertRaisesRegex(ValueError, "reuse"):
                approve(reused, hw=self.hw, checks=_checks(), reviewer="tier3", store=store)

    def test_tier4_checks_entire_frozen_chain_and_keeps_raw_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CalibrationStore(Path(tmp))
            base = fit_calibration(tuple(_trace("l1_bw", split, measured=1000, predicted=1000,
                                               transfer=896000) for split in ("train", "validation")), self.hw)
            base = approve(base, hw=self.hw, checks=_checks(), reviewer="tier1")
            base_version = store.save(base)
            operator_traces = tuple(replace(_trace("q_gate_proj", split, measured=1100, predicted=1000),
                                             tier=3, base_version=base_version)
                                    for split in ("train", "validation"))
            operator = approve(fit_calibration(operator_traces, self.hw), hw=self.hw, checks=_checks(),
                               reviewer="tier3", store=store)
            operator_version = store.save(operator)
            system_traces = tuple(replace(_trace("decode", split, measured=1210, predicted=1000), tier=4,
                                           base_version=operator_version, replay_cycles=(1000.0,) * 3 + (1100.0,))
                                  for split in ("train", "validation"))
            system = approve(fit_calibration(system_traces, self.hw), hw=self.hw, checks=_checks(),
                             reviewer="tier4", store=store)
            result = correction_for(system, group=system.fits[0].group, size=4096,
                                    cache_state="cold", hw=self.hw, store=store)
            self.assertEqual(result.tier, 4)
            self.assertEqual(result.coverage_tag.value, "anchored")
            self.assertAlmostEqual(result.value, 1.1)
            summary = correction_summaries(system, hw=self.hw, store=store)[0]
            self.assertTrue(all(row["raw_solver_cycles"] == 1000 for row in summary["trace_predictions"]))
            self.assertTrue(all(row["correction_base_cycles"] == 1100 for row in summary["trace_predictions"]))
            self.assertTrue(all(abs(row["corrected_cycles"] - 1210) < 1e-9
                                for row in summary["trace_predictions"]))
            self.assertTrue(all(trace.predicted_cycles == 1000 for trace in system.traces))

            # Nonadjacent tier reuse is rejected even when the Tier 3 capture is separate.
            leaked = tuple(replace(trace, capture_id=base.traces[0].capture_id
                                   if trace.split == "train" else trace.capture_id) for trace in system_traces)
            with self.assertRaisesRegex(ValueError, "reuse"):
                approve(fit_calibration(leaked, self.hw), hw=self.hw, checks=_checks(),
                        reviewer="tier4", store=store)

            for key, value in (("sw_revision", "other-compiler"), ("cache_state", "hot")):
                changed = tuple(replace(trace, **{key: value}) for trace in system_traces)
                with self.assertRaisesRegex(ValueError, "software revision or cache"):
                    approve(fit_calibration(changed, self.hw), hw=self.hw, checks=_checks(),
                            reviewer="tier4", store=store)

            bad_base = replace(base, regression_checks=())
            bad_version = store.save(bad_base)
            stale_operator = fit_calibration(tuple(replace(trace, base_version=bad_version)
                                                    for trace in operator_traces), self.hw)
            with self.assertRaisesRegex(ValueError, "zero-regression"):
                approve(stale_operator, hw=self.hw, checks=_checks(), reviewer="tier3", store=store)

    def test_cli_tier3_publishes_correction_separately_from_raw_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checks_path = root / "checks.json"
            checks_path.write_text(json.dumps(_checks()))
            base_rows = [dict(_trace("l1_bw", split, measured=1000, predicted=1000,
                                     transfer=896000).__dict__)
                         for split in ("train", "validation")]
            for row in base_rows:
                row["source"] = "rtl"
            base_trace = root / "tier1.json"
            base_trace.write_text(json.dumps(base_rows))
            base_store = root / "base-store"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cli_main(["calibrate", "--trace", str(base_trace), "--out-store",
                                           str(base_store), "--reviewer", "reviewer", "--checks",
                                           str(checks_path)]), 0)
            base_version = json.loads(output.getvalue())["version"]

            upper_rows = []
            for split, size in (("train", 128), ("validation", 256)):
                row = dict(_trace("grouped_linear", split, measured=1100, predicted=1000).__dict__)
                row.update(source="rtl", tier=3, size=size, base_version=base_version,
                           replay_cycles=[1000.0, 1000.0, 1000.0, 1000.0])
                upper_rows.append(row)
            upper_trace = root / "tier3.json"
            upper_trace.write_text(json.dumps(upper_rows))
            upper_store = root / "upper-store"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cli_main(["calibrate", "--trace", str(upper_trace),
                                           "--out-store", str(upper_store), "--base-store",
                                           str(base_store), "--reviewer", "reviewer", "--checks",
                                           str(checks_path)]), 0)
            payload = json.loads(output.getvalue())
            self.assertTrue(payload["approved"])
            self.assertEqual(payload["corrections"][0]["coverage_by_size"], [[256, "anchored"]])
            raw = CalibrationStore(upper_store).load(payload["version"])
            self.assertEqual(raw.traces[0].cycles, 1100.0)
            self.assertAlmostEqual(raw.fits[0].baseline_validation.mape_pct, 100 / 11)

    def test_replay_uses_explicit_tier1_record_and_rechecks_scope(self) -> None:
        traces = tuple(_trace("tae_startup", split, measured=48, predicted=64)
                       for split in ("train", "validation"))
        record = approve(fit_calibration(traces, self.hw), hw=self.hw, checks=_checks(), reviewer="reviewer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "original store"
            version = CalibrationStore(store).save(record)
            bundle = root / "delivery"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main([
                    "run", "--seq-len=1", "--out-dir", str(bundle), "--store-root", str(root / "runs"),
                    "--calibration-store", str(store), f"--calibration-version={version}",
                    "--cache-state", "cold", "--sw-revision", "compiler-sha",
                ]), 0)
            moved = store.rename(root / "archived")
            capture = moved / f"{version}.json"
            manifest = bundle / "run_manifest.json"
            report = root / "audit.json"
            original = {p.name: p.read_bytes() for p in moved.iterdir()}
            with self.assertRaisesRegex(ValueError, "--calibration-record"):
                audit_replays(manifest, report)
            with self.assertRaisesRegex(ValueError, "input delivery artifact"):
                audit_replays(manifest, capture, calibration_record=capture)
            changed = root / "changed.json"
            payload = json.loads(capture.read_bytes())
            payload["record"]["approved_by"] = "changed"
            changed.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "record hash mismatch"):
                audit_replays(manifest, report, calibration_record=changed)
            audited = audit_replays(manifest, report, calibration_record=capture)
            self.assertEqual(audited["status"], "passed", audited["failures"])
            self.assertEqual(audited["scope"]["calibration_version"], version)
            self.assertEqual(len(audited["replays"]), 5)
            source = manifest.read_text()
            for old, new, reason in (("cold", "hot", "cache regime"),
                                     ("compiler-sha", "different", "software revision")):
                with self.subTest(scope=old):
                    manifest.write_text(source.replace(old, new))
                    audit = audit_replays(manifest, report, calibration_record=capture)
                    self.assertEqual(audit["status"], "failed")
                    self.assertIn(reason, audit["failures"][0])
            self.assertFalse(store.exists())
            self.assertEqual(original, {p.name: p.read_bytes() for p in moved.iterdir()})

    def test_sweep_applies_approved_parameters_before_cache_lookup(self) -> None:
        traces = tuple(_trace("tae_startup", split, measured=48, predicted=64)
                       for split in ("train", "validation"))
        record = approve(fit_calibration(traces, self.hw), hw=self.hw, checks=_checks(), reviewer="reviewer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "records"
            version = CalibrationStore(store).save(record)
            options = ["--calibration-store", str(store), "--calibration-version", version,
                       "--sw-revision", "compiler-sha", "--cache-state", "cold"]

            def sweep(name, *extra):
                out = root / name
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli_main(["sweep", "--out-dir", str(out),
                                               "--cache-root", str(root / "cache"), *extra]), 0)
                return json.loads((out / "scan_metadata.json").read_bytes())

            baseline = sweep("baseline")
            cold = sweep("first", *options)
            warm = sweep("second", *options)
            self.assertEqual(cold["points"], 56)
            self.assertNotEqual(baseline["cache_key"], cold["cache_key"])
            self.assertFalse(cold["cache_hit"])
            self.assertTrue(warm["cache_hit"])
            self.assertEqual(cold["calibration"], {"version": version, "sw_revision": "compiler-sha",
                                                   "cache_state": "cold", "coverage_tag": "extrapolated"})
            self.assertIn(version, (root / "second" / "analysis.html").read_text())
            for filename in ("scan.json", "analysis.html"):
                self.assertEqual((root / "first" / filename).read_bytes(), (root / "second" / filename).read_bytes())
            before, after = (json.loads((root / name / "scan.json").read_bytes()) for name in ("baseline", "first"))
            self.assertEqual([r["bound_cycles"] for r in before], [r["bound_cycles"] for r in after])
            self.assertNotEqual([r["prediction_cycles"] for r in before], [r["prediction_cycles"] for r in after])
            with self.assertRaisesRegex(ValueError, "cache regime"):
                sweep("mismatch", *options[:-1], "hot")
            self.assertFalse((root / "mismatch").exists())

    def test_cli_run_loads_parameters_changes_cycles_and_preserves_configured_spec(self) -> None:
        traces = tuple(_trace("tae_startup", split, measured=48, predicted=64)
                       for split in ("train", "validation"))
        record = approve(fit_calibration(traces, self.hw), hw=self.hw, checks=_checks(), reviewer="reviewer")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root / "calibration"
            version = CalibrationStore(store).save(record)
            standard = ["run", "--seq-len", "1", "--store-root", str(root / "runs")]
            options = ["--calibration-store", str(store), "--calibration-version", version,
                       "--cache-state", "cold", "--sw-revision", "compiler-sha"]
            for name, extra in (("baseline", []), ("calibrated", options)):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli_main([*standard, "--out-dir", str(root / name), *extra]), 0)
            baseline = json.loads((root / "baseline" / "result_evidence_ir.json").read_text())
            calibrated = json.loads((root / "calibrated" / "result_evidence_ir.json").read_text())
            self.assertAlmostEqual(baseline["total_cycles"] - calibrated["total_cycles"], 16.0)
            hardware = json.loads((root / "calibrated" / "hardware_performance_ir.json").read_text())
            self.assertEqual(hardware["measured_effective"]["calibration_version"], version)
            self.assertEqual(sha256_obj(hardware["configured_spec"]), sha256_obj(self.hw.configured_spec))
            manifest = json.loads((root / "calibrated" / "run_manifest.json").read_text())
            self.assertEqual(manifest["calibration_version"], version)
            self.assertIn(version, manifest["replay_command"])
            with self.assertRaisesRegex(ValueError, "software revision"):
                cli_main([*standard, *options[:-1], "wrong-compiler"])
            with self.assertRaisesRegex(ValueError, "full calibration"):
                cli_main([*standard, "--calibration-store", str(store), "--calibration-version", "bad",
                          "--cache-state", "cold", "--sw-revision", "compiler-sha"])
            missing_version_options = ["--calibration-store", str(store), "--calibration-version", "0" * 64,
                                       "--cache-state", "cold", "--sw-revision", "compiler-sha"]
            with self.assertRaises(FileNotFoundError):
                cli_main([*standard, *missing_version_options])


if __name__ == "__main__":
    unittest.main()
