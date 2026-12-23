"""Independent-data calibration with immutable versions and explicit publication review."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from perf_agent.adapters.profiler_trace_adapter import Trace
from perf_agent.ir.base import CoverageTag, canonical_json, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR, MeasuredEffectiveTrack

RESIDUAL_STEPS = (
    'shape_and_precision', 'compiler_mapping', 'physical_work', 'effective_rates',
    'overlap_and_bus', 'launch_and_sync', 'capacity_retile', 'clock_and_host_residual',
)
TIER1_PARAMETERS = ('l1_bw', 'ddr_bw', 'online_fifo_bw', 'ddr_n_outstanding',
                    'ddr_latency', 'tae_startup', 'dve_startup', 'vae_startup')


def percentile(values: tuple[float, ...], quantile: float) -> float:
    """Linear interpolation of ordered samples, including singleton datasets."""
    if not values or not 0 <= quantile <= 1:
        raise ValueError('Need nonempty values and quantile in [0, 1]')
    ordered = sorted(values)
    p = (len(ordered) - 1) * quantile
    lo = math.floor(p)
    hi = math.ceil(p)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)


@dataclass(frozen=True)
class ErrorStatistics:
    n: int
    mape_pct: float
    p50_pct: float
    p90_pct: float
    max_pct: float


def errors(predicted: tuple[float, ...], measured: tuple[float, ...]) -> ErrorStatistics:
    if not predicted or len(predicted) != len(measured) or any(
        type(x) not in (int, float) or not 0 < x < math.inf for x in (*predicted, *measured)
    ):
        raise ValueError('Need equally sized positive finite predictions and measurements')
    ape = tuple(abs(p - m) / m * 100.0 for p, m in zip(predicted, measured, strict=True))
    return ErrorStatistics(len(ape), math.fsum(ape) / len(ape), percentile(ape, .5),
                           percentile(ape, .9), max(ape))


def diagnose(trace: Trace) -> tuple[dict, ...]:
    """Only supplied counterfactual replays receive attribution. Missing steps stay unknown."""
    previous = trace.predicted_cycles
    steps = []
    for index, name in enumerate(RESIDUAL_STEPS):
        if index == 7:
            value, status = trace.cycles - previous, 'unexplained_residual'
            previous = trace.cycles
        elif index < len(trace.replay_cycles):
            current = trace.replay_cycles[index]
            value, status = current - previous, 'observed_replay'
            previous = current
        else:
            value, status = None, 'missing_replay'
        steps.append(dict(step=index + 1, name=name, delta_cycles=value, status=status))
    return tuple(steps)


@dataclass(frozen=True)
class GroupFit:
    group: tuple[str, str, str]
    tier: int
    cache_state: str
    clock_ghz: float
    base_version: str | None
    parameter: str
    value: float
    size_min: int
    size_max: int
    training_trace_ids: tuple[str, ...]
    validation_trace_ids: tuple[str, ...]
    training: ErrorStatistics
    validation: ErrorStatistics
    baseline_validation: ErrorStatistics
    eligible: bool


@dataclass(frozen=True)
class CalibrationRecord:
    schema_version: str
    configured_spec_sha256: str
    hw_cfg_commit_sha: str
    traces: tuple[Trace, ...]
    fits: tuple[GroupFit, ...]
    approved_by: str | None = None
    regression_checks: tuple[dict, ...] = ()

    @property
    def version(self) -> str:
        return sha256_obj(self)

    @property
    def approved(self) -> bool:
        return bool(self.approved_by)


@dataclass(frozen=True)
class CorrectionResult:
    """An upper-tier correction with independently observed coverage."""

    tier: int
    calibration_version: str
    group: tuple[str, str, str]
    parameter: str
    value: float
    base_version: str
    cache_state: str
    requested_size: int
    coverage_tag: CoverageTag
    validation_sizes: tuple[int, ...]
    coverage_by_size: tuple[tuple[int, CoverageTag], ...]


class RecordLoader(Protocol):
    def load(self, version: str) -> CalibrationRecord: ...


def _validate_base_chain(record: CalibrationRecord, *, hw: HardwarePerformanceIR,
                         store: RecordLoader, seen: tuple[str, ...] = (),
                         descendant_captures: frozenset[str] = frozenset(),
                         descendant_traces: frozenset[str] = frozenset()) -> None:
    """Require approved lower-tier records with matching immutable scope."""
    tiers = {fit.tier for fit in record.fits}
    if not tiers:
        raise ValueError('Calibration record has no fits')
    captures = frozenset(trace.capture_id for trace in record.traces)
    traces = frozenset(trace.trace_id for trace in record.traces)
    if captures & descendant_captures:
        raise ValueError('Calibration base and upper tier reuse a physical capture')
    if traces & descendant_traces:
        raise ValueError('Calibration base and upper tier reuse a trace')
    if tiers == {1}:
        return
    if tiers not in ({3}, {4}):
        raise ValueError('Upper-tier record must contain one tier only')
    if not hasattr(store, 'load'):
        raise ValueError('Upper-tier publication requires a calibration store for base records')
    required_tier = 1 if tiers == {3} else 3
    for version in sorted({fit.base_version for fit in record.fits}, key=str):
        if not isinstance(version, str) or not re.fullmatch(r'[0-9a-f]{64}', version):
            raise ValueError('Upper-tier fit requires a full SHA-256 base_version')
        if version in seen or version == record.version:
            raise ValueError('Calibration base-version cycle detected')
        try:
            base = store.load(version)
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError(f'Frozen base calibration {version} cannot be loaded') from exc
        if not base.approved or {item.tier for item in base.fits} != {required_tier}:
            raise ValueError(f'Tier {next(iter(tiers))} requires an approved Tier {required_tier} base calibration')
        _validate_record_content(base, hw=hw)
        _validate_review(base.approved_by)
        _validate_regression_checks(base.regression_checks)
        if (base.configured_spec_sha256 != record.configured_spec_sha256
                or base.configured_spec_sha256 != sha256_obj(hw.configured_spec)
                or base.hw_cfg_commit_sha != record.hw_cfg_commit_sha
                or base.hw_cfg_commit_sha != hw.hw_cfg_commit_sha):
            raise ValueError('Calibration base hardware specification does not match')
        current_scope = {(item.group[1], item.group[2], item.cache_state) for item in record.fits
                         if item.base_version == version}
        base_scope = {(item.group[1], item.group[2], item.cache_state) for item in base.fits}
        if not current_scope or current_scope != base_scope:
            raise ValueError('Calibration base software revision or cache regime does not match')
        _validate_base_chain(base, hw=hw, store=store, seen=(*seen, version),
                             descendant_captures=descendant_captures | captures,
                             descendant_traces=descendant_traces | traces)


def correction_for(record: CalibrationRecord, *, group: tuple[str, str, str], size: int,
                   cache_state: str, hw: HardwarePerformanceIR | None = None,
                   store: RecordLoader | None = None) -> CorrectionResult:
    """Return a separately scoped Tier 3/4 correction and coverage tag."""
    if not record.approved:
        raise ValueError('Only an approved calibration can provide a correction')
    upper = {fit.tier for fit in record.fits if fit.tier in (3, 4)}
    if upper and (hw is None or store is None):
        raise ValueError('Upper-tier correction validation requires both hw and store')
    if hw is not None and store is not None:
        _validate_record_content(record, hw=hw)
        _validate_review(record.approved_by)
        _validate_regression_checks(record.regression_checks)
        _validate_base_chain(record, hw=hw, store=store)
    matches = [fit for fit in record.fits if fit.group == group and fit.cache_state == cache_state
               and fit.tier in (3, 4)]
    if len(matches) != 1:
        raise ValueError('No unique Tier 3/4 correction matches workload, hardware, software and cache')
    fit = matches[0]
    sizes = tuple(sorted({trace.size for trace in record.traces if trace.trace_id in fit.validation_trace_ids}))
    if not sizes:
        raise ValueError('Correction has no held-out validation sizes')
    if type(size) is not int or size < 1:
        raise ValueError('Correction size must be a positive integer')
    tag = _coverage_for_fit(record, fit, size=size)
    return CorrectionResult(
        tier=fit.tier, calibration_version=record.version, group=fit.group,
        parameter=fit.parameter, value=fit.value,
        base_version=fit.base_version or '', cache_state=cache_state,
        requested_size=size, coverage_tag=tag,
        validation_sizes=sizes,
        coverage_by_size=tuple((point, _coverage_for_fit(record, fit, size=point))
                               for point in sizes),
    )


def correction_summaries(record: CalibrationRecord, *, hw: HardwarePerformanceIR | None = None,
                          store: RecordLoader | None = None) -> tuple[dict, ...]:
    """Serialize upper-tier corrections without replacing raw solver evidence."""
    rows = []
    for fit in record.fits:
        if fit.tier not in (3, 4):
            continue
        sizes = tuple(sorted({trace.size for trace in record.traces if trace.trace_id in fit.validation_trace_ids}))
        domain = tuple((size, coverage(record, group=fit.group, size=size, cache_state=fit.cache_state,
                                       hw=hw, store=store).value) for size in sizes)
        trace_predictions = tuple(dict(
            trace_id=trace.trace_id, split=trace.split, size=trace.size,
            raw_solver_cycles=trace.predicted_cycles,
            correction_base_cycles=(trace.replay_cycles[3] if trace.tier == 4 else trace.predicted_cycles),
            corrected_cycles=(trace.replay_cycles[3] if trace.tier == 4 else trace.predicted_cycles) * fit.value,
            measured_cycles=trace.cycles,
        ) for trace in record.traces if trace.group == fit.group)
        rows.append(dict(tier=fit.tier, group=fit.group, parameter=fit.parameter, value=fit.value,
                         base_version=fit.base_version, cache_state=fit.cache_state,
                         validation_sizes=sizes, coverage_by_size=domain,
                         # Summary has no queried size. Individual validation points carry coverage.
                         coverage_tag=CoverageTag.EXTRAPOLATED.value,
                         trace_predictions=trace_predictions,
                         training=fit.training, validation=fit.validation,
                         baseline_validation=fit.baseline_validation, eligible=fit.eligible))
    return tuple(rows)


def _measurement(trace: Trace, hw: HardwarePerformanceIR) -> float:
    if trace.tier != 1:
        return trace.cycles
    name = trace.workload_family
    if name not in TIER1_PARAMETERS:
        raise ValueError(f'Unsupported Tier 1 microbenchmark {name!r}')
    if name.endswith('_bw'):
        if trace.transfer_bytes is None:
            raise ValueError('Bandwidth microbenchmark needs total shared read+write transfer_bytes')
        value = trace.transfer_bytes / trace.cycles
        cap = {'l1_bw': hw.theoretical_peak.l1_bw_bytes_per_cycle,
               'ddr_bw': hw.theoretical_peak.ddr_bw_bytes_per_cycle,
               'online_fifo_bw': hw.theoretical_peak.tae_vae_link_bw_bytes_per_cycle}[name]
        if not 0 < value <= cap:
            raise ValueError('Measured bandwidth exceeds the frozen physical limit')
        return value
    if name == 'ddr_n_outstanding':
        if trace.outstanding is None:
            raise ValueError('Outstanding microbenchmark needs the observed integer counter')
        return float(trace.outstanding)
    return trace.cycles


def _baseline(trace: Trace, hw: HardwarePerformanceIR) -> float:
    if trace.tier == 1:
        # Compare both candidates in the units of the measured parameter.
        if trace.workload_family.endswith('_bw'):
            if trace.transfer_bytes is None:
                raise ValueError('Bandwidth baseline needs total transfer_bytes')
            return trace.transfer_bytes / trace.predicted_cycles
        if trace.workload_family == 'ddr_n_outstanding':
            return float(hw.tier_b_assumptions.ddr_n_outstanding_default)
    # Tier 4 corrects only system-level residual after lower-level replay.
    return trace.replay_cycles[3] if trace.tier == 4 else trace.predicted_cycles


def fit_calibration(traces: tuple[Trace, ...], hw: HardwarePerformanceIR) -> CalibrationRecord:
    if not traces or not all(isinstance(t, Trace) for t in traces):
        raise ValueError('Provide validated measurements')
    traces = tuple(sorted(traces, key=lambda t: (t.group, t.trace_id)))
    if len({t.trace_id for t in traces}) != len(traces):
        raise ValueError('Duplicate trace_id')
    # A capture cannot be split between fitting and held-out validation.
    capture_splits: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    groups: dict[tuple[str, str, str], list[Trace]] = defaultdict(list)
    for trace in traces:
        if trace.hw_profile != hw.profile_id or trace.clock_ghz != hw.configured_spec.clock_ghz:
            raise ValueError('Hardware profile or device clock differs from frozen specification')
        if capture_splits.setdefault(trace.capture_id, trace.split) != trace.split:
            raise ValueError('A capture leaks across training and validation')
        # Identical measurements can be separate repeats. A physical capture must
        # retain its capture_id so it is never reused across the split.
        fp = sha256_obj((trace.capture_id, trace.workload_family, trace.size, trace.cycles))
        if fingerprints.setdefault(fp, trace.split) != trace.split:
            raise ValueError('Repeated measurement leaks across the split')
        groups[trace.group].append(trace)
    fits = []
    for key, group in sorted(groups.items()):
        if len({(t.tier, t.cache_state, t.clock_ghz, t.base_version) for t in group}) != 1:
            raise ValueError('Each workload/hardware/software group needs one tier, cache state and frozen base')
        tier = group[0].tier
        train = tuple(t for t in group if t.split == 'train')
        val = tuple(t for t in group if t.split == 'validation')
        if not train or not val:
            raise ValueError(f'Group {key!r} needs disjoint training and held-out validation captures')
        y_train = tuple(_measurement(t, hw) for t in train)
        y_val = tuple(_measurement(t, hw) for t in val)
        if tier == 1:
            value = percentile(y_train, .5)
            if key[0] == 'ddr_n_outstanding':
                value = float(round(value))
            p_train = (value,) * len(train)
            p_val = (value,) * len(val)
            parameter = key[0]
        else:
            ratios = tuple(t.cycles / _baseline(t, hw) for t in train)
            value = percentile(ratios, .5)
            p_train = tuple(_baseline(t, hw) * value for t in train)
            p_val = tuple(_baseline(t, hw) * value for t in val)
            parameter = 'latency_multiplier' if tier == 3 else 'system_latency_multiplier'
        stats_train = errors(p_train, y_train)
        stats_val = errors(p_val, y_val)
        baseline = errors(tuple(_baseline(t, hw) for t in val), y_val)
        target = {1: 2.0, 3: 10.0, 4: 15.0}[tier]
        metric = stats_val.max_pct if tier == 1 else stats_val.mape_pct
        improvement = (stats_val.mape_pct < baseline.mape_pct if tier == 4
                       else stats_val.mape_pct <= baseline.mape_pct)
        eligible = all(t.source in ('rtl', 'silicon') for t in group) and metric <= target and improvement
        fits.append(GroupFit(key, tier, group[0].cache_state, group[0].clock_ghz, group[0].base_version,
                             parameter, value, min(t.size for t in train), max(t.size for t in train),
                             tuple(t.trace_id for t in train), tuple(t.trace_id for t in val),
                             stats_train, stats_val, baseline, eligible))
    return CalibrationRecord('1.0', sha256_obj(hw.configured_spec), hw.hw_cfg_commit_sha,
                             traces, tuple(fits))


def _validate_review(reviewer: object) -> None:
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('Publication requires a named human reviewer')


def _validate_record_content(record: CalibrationRecord, *, hw: HardwarePerformanceIR) -> None:
    if record.schema_version != '1.0':
        raise ValueError('Unsupported calibration record schema')
    if record.configured_spec_sha256 != sha256_obj(hw.configured_spec) or record.hw_cfg_commit_sha != hw.hw_cfg_commit_sha:
        raise ValueError('Configured specification changed')
    expected = fit_calibration(record.traces, hw)
    if canonical_json(record.fits) != canonical_json(expected.fits) or not all(f.eligible for f in record.fits):
        raise ValueError('Calibration has ineligible independent validation groups')


def _validate_regression_checks(checks: tuple[dict, ...]) -> None:
    if (len(checks) != 3 or any(not isinstance(c, dict) or type(c.get('tier')) is not int for c in checks)
            or {c['tier'] for c in checks} != {0, 1, 2}):
        raise ValueError('Need exactly Tier 0, 1 and 2 zero-regression evidence')
    for check in checks:
        if set(check) != {'tier', 'before_passed', 'before_total', 'after_passed', 'after_total', 'evidence'} or (
            any(type(check[k]) is not int or check[k] < 1 for k in
                ('before_passed', 'before_total', 'after_passed', 'after_total'))
            or check['before_total'] != check['before_passed']
            or check['after_total'] != check['after_passed']
            or check['after_total'] < check['before_total']
            or not isinstance(check['evidence'], str) or not check['evidence'].strip()
        ):
            raise ValueError('Tier 0..2 regressions failed, lost coverage or lack evidence')


def approve(record: CalibrationRecord, *, hw: HardwarePerformanceIR, checks: tuple[dict, ...],
            reviewer: str, store: RecordLoader | None = None) -> CalibrationRecord:
    """Publish independently validated records after explicit Tier 0..2 evidence review."""
    _validate_review(reviewer)
    _validate_record_content(record, hw=hw)
    if {fit.tier for fit in record.fits} != {1}:
        if store is None:
            raise ValueError('Upper-tier publication requires a calibration store for base records')
        _validate_base_chain(record, hw=hw, store=store)
    _validate_regression_checks(checks)
    return replace(record, approved_by=reviewer.strip(), regression_checks=tuple(sorted(checks, key=lambda c: c['tier'])))


class CalibrationStore:
    """Append-only content-addressed records with a rebuildable SQLite index.

    Versions are explicit. Loading an earlier version provides rollback without
    modifying any existing record or the frozen specification.
    """
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / 'calibration.sqlite3'
        with sqlite3.connect(self.db_path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS records (version TEXT PRIMARY KEY, approved INTEGER NOT NULL)')

    def save(self, record: CalibrationRecord) -> str:
        payload = dict(version=record.version, record=record)
        content = canonical_json(payload)
        path = self.root / (record.version + '.json')
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write(content)
        except FileExistsError:
            if path.read_text(encoding='utf-8') != content:
                raise ValueError('Existing calibration version has been modified') from None
        with sqlite3.connect(self.db_path) as db:
            db.execute('INSERT OR IGNORE INTO records VALUES (?, ?)', (record.version, int(record.approved)))
        return record.version

    def load(self, version: str) -> CalibrationRecord:
        if not isinstance(version, str) or not re.fullmatch('[0-9a-f]{64}', version):
            raise ValueError('Expected a full calibration SHA-256 version')
        data = json.loads((self.root / (version + '.json')).read_text(encoding='utf-8'))
        if set(data) != {'version', 'record'} or data['version'] != version or sha256_obj(data['record']) != version:
            raise ValueError('Calibration record hash mismatch')
        raw = data['record']
        traces = tuple(Trace(**{**t, 'replay_cycles': tuple(t['replay_cycles'])}) for t in raw['traces'])
        fits = []
        for row in raw['fits']:
            row = dict(row)
            for key in ('group', 'training_trace_ids', 'validation_trace_ids'):
                row[key] = tuple(row[key])
            for key in ('training', 'validation', 'baseline_validation'):
                row[key] = ErrorStatistics(**row[key])
            fits.append(GroupFit(**row))
        return CalibrationRecord(**{**raw, 'traces': traces, 'fits': tuple(fits),
                                     'regression_checks': tuple(raw['regression_checks'])})


def load_tier1(hw: HardwarePerformanceIR, *, store: Path, version: str, cache_state: str,
               sw_revision: str | None = None) -> HardwarePerformanceIR:
    record = CalibrationStore(store).load(version)
    if not record.approved or not all(f.tier == 1 for f in record.fits):
        raise ValueError('Only an approved independent Tier 1 record may populate measured_effective')
    # Re-execute all data-admission and approval checks against the current spec.
    # Canonical comparison accommodates the IR serializer rounding at 12 decimals.
    checked = fit_calibration(record.traces, hw)
    if canonical_json(checked.fits) != canonical_json(record.fits):
        raise ValueError('Record no longer reproduces its fitting results')
    approve(replace(record, fits=checked.fits), hw=hw, checks=record.regression_checks,
            reviewer=record.approved_by or '', store=CalibrationStore(store))
    if cache_state not in ('cold', 'hot') or any(f.cache_state != cache_state for f in record.fits):
        raise ValueError('Calibration cache regime mismatch')
    revisions = {f.group[2] for f in record.fits}
    if len(revisions) != 1 or (sw_revision is not None and sw_revision not in revisions):
        raise ValueError('Calibration software revision mismatch')
    selected: dict[str, float] = {}
    for fit in record.fits:
        if fit.group[1] != hw.profile_id or fit.clock_ghz != hw.configured_spec.clock_ghz:
            raise ValueError('Calibration hardware or clock mismatch')
        if fit.parameter in selected:
            raise ValueError('Multiple software revisions produce an ambiguous parameter')
        selected[fit.parameter] = fit.value
    # Loading a version replaces its effective track in full, avoiding a mixture
    # of stale values from unrelated calibration versions.
    track = MeasuredEffectiveTrack(
        calibration_version=version,
        applicable_scope=canonical_json(dict(tier=1, cache_state=cache_state, groups=[f.group for f in record.fits]), indent=None),
        # Timing predictions require their own Tier 3/4 validation.
        coverage_tag=CoverageTag.EXTRAPOLATED,
        eta_l1=selected['l1_bw'] / hw.configured_spec.l1_bw_bytes if 'l1_bw' in selected else None,
        ddr_bw_eff_bytes=selected.get('ddr_bw'),
        ddr_n_outstanding=int(selected['ddr_n_outstanding']) if 'ddr_n_outstanding' in selected else None,
        tae_vae_online_fifo_eff_bw=selected.get('online_fifo_bw'),
        ddr_latency_cycles=selected.get('ddr_latency'),
        tae_startup_cycles=selected.get('tae_startup'),
        dve_startup_cycles=selected.get('dve_startup'),
        vae_startup_cycles=selected.get('vae_startup'),
        source_trace_id=sha256_obj(record.traces),
    )
    updated = replace(hw, measured_effective=track)
    if sha256_obj(updated.configured_spec) != record.configured_spec_sha256:
        raise ValueError('Configured specification was modified')
    return updated


def _coverage_for_fit(record: CalibrationRecord, fit: GroupFit, *, size: int) -> CoverageTag:
    observed = {trace.size for trace in record.traces if trace.trace_id in fit.validation_trace_ids
                and trace.split == 'validation' and trace.source in ('rtl', 'silicon')
                and trace.group == fit.group and trace.cache_state == fit.cache_state}
    if size in observed:
        return CoverageTag.ANCHORED
    if observed and min(observed) < size < max(observed):
        return CoverageTag.INTERPOLATED
    return CoverageTag.EXTRAPOLATED


def coverage(record: CalibrationRecord, *, group: tuple[str, str, str], size: int,
             cache_state: str, hw: HardwarePerformanceIR | None = None,
             store: RecordLoader | None = None) -> CoverageTag:
    """Upper-tier coverage requires the same verified version chain as correction loading."""
    if not record.approved or type(size) is not int or size < 1:
        return CoverageTag.EXTRAPOLATED
    matches = [fit for fit in record.fits if fit.group == group and fit.cache_state == cache_state
               and fit.eligible]
    if len(matches) != 1:
        return CoverageTag.EXTRAPOLATED
    fit = matches[0]
    if fit.tier in (3, 4):
        if hw is None or store is None:
            return CoverageTag.EXTRAPOLATED
        try:
            return correction_for(record, group=group, size=size, cache_state=cache_state,
                                  hw=hw, store=store).coverage_tag
        except (ValueError, FileNotFoundError, TypeError):
            return CoverageTag.EXTRAPOLATED
    return _coverage_for_fit(record, fit, size=size)
