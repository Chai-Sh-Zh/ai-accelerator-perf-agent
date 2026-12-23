"""Read independent accelerator measurements without equating host time with device time."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path

from perf_agent.ir.base import sha256_obj


@dataclass(frozen=True)
class Trace:
    trace_id: str
    capture_id: str
    source: str
    tier: int
    workload_family: str
    hw_profile: str
    sw_revision: str
    split: str
    cache_state: str
    clock_ghz: float
    clock_domain: str
    host_launch_us: float
    predicted_cycles: float
    size: int
    device_cycles: float | None = None
    wall_us: float | None = None
    transfer_bytes: int | None = None
    outstanding: int | None = None
    # Cumulative cycle predictions after each successive counterfactual replay.
    replay_cycles: tuple[float, ...] = ()
    # The approved parameter set used to generate the incoming predictions.
    base_version: str | None = None

    def __post_init__(self) -> None:
        for key in ("trace_id", "capture_id", "workload_family", "hw_profile", "sw_revision"):
            v = getattr(self, key)
            if not isinstance(v, str) or not v.strip() or v != v.strip():
                raise ValueError(f"Invalid {key}")
        if self.source not in ("rtl", "silicon", "synthetic"):
            raise ValueError("Expected independent rtl/silicon or an explicit synthetic fixture")
        if type(self.tier) is not int or self.tier not in (1, 3, 4):
            raise ValueError("Only tiers 1, 3 and 4 accept trace input")
        if self.cache_state not in ("cold", "hot") or self.split not in ("train", "validation"):
            raise ValueError("Declare cold/hot cache and train/validation split")
        if self.clock_domain not in ("device_cycles", "wall_us") or (
            self.clock_domain == "device_cycles") != (self.device_cycles is not None
        ) or (self.device_cycles is None) == (self.wall_us is None):
            raise ValueError("Provide exactly the declared device_cycles or wall_us clock domain")
        if not isinstance(self.replay_cycles, tuple) or len(self.replay_cycles) > 7:
            raise ValueError("Provide up to seven ordered cycle replays")
        for value in (self.clock_ghz, self.host_launch_us, self.predicted_cycles,
                      getattr(self, self.clock_domain), *self.replay_cycles):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Finite non-negative numerical times and frequency required")
        if not self.clock_ghz or not self.predicted_cycles or 0 in self.replay_cycles:
            raise ValueError("Frequency and predictions must be positive")
        if not 0 < self.cycles < math.inf:
            raise ValueError("Non-positive or invalid device interval after host queue removal")
        if type(self.size) is not int or self.size < 1:
            raise ValueError("A positive integer problem size is required for coverage")
        for counter in (self.transfer_bytes, self.outstanding):
            if counter is not None and (type(counter) is not int or counter < 1):
                raise ValueError("Expected a positive integer counter")
        if self.tier == 1 and self.base_version is not None:
            raise ValueError("Tier 1 cannot inherit a fitted timing correction")
        if self.tier != 1 and (not isinstance(self.base_version, str)
                               or not re.fullmatch(r"[0-9a-f]{64}", self.base_version)):
            raise ValueError("Upper tiers must identify their frozen base with a full SHA-256 base_version")
        if self.tier == 4 and len(self.replay_cycles) < 4:
            raise ValueError("Tier 4 needs replay through step 4 to exclude lower-level errors")

    @property
    def group(self) -> tuple[str, str, str]:
        return self.workload_family, self.hw_profile, self.sw_revision

    @property
    def cycles(self) -> float:
        if self.device_cycles is not None:
            return float(self.device_cycles)
        assert self.wall_us is not None
        return (self.wall_us - self.host_launch_us) * self.clock_ghz * 1000.0

    @property
    def evidence_id(self) -> str:
        return 'ev_trace_' + sha256_obj(self)


def read_rows(path: Path, *, integer: tuple[str, ...], numeric: tuple[str, ...] = (),
              arrays: tuple[str, ...] = (), snapshot: bytes | None = None) -> list[dict]:
    """Read the file or a caller's hashed byte snapshot, using its suffix for the encoding."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == '.csv':
        with (path.open(encoding='utf-8-sig', newline='') if snapshot is None
              else io.StringIO(snapshot.decode('utf-8-sig'), newline='')) as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError('Missing or duplicate CSV columns')
            rows = []
            for raw in reader:
                if None in raw or None in raw.values():
                    raise ValueError(f'Bad CSV width at line {reader.line_num}')
                row = {k: v for k, v in raw.items() if v != ''}
                for key in row:
                    if key in integer:
                        row[key] = int(row[key])
                    elif key in numeric:
                        row[key] = float(row[key])
                    elif key in arrays:
                        row[key] = json.loads(row[key])
                rows.append(row)
    elif suffix == '.json':
        rows = json.loads(path.read_text(encoding='utf-8') if snapshot is None else snapshot.decode('utf-8'))
    elif suffix == '.parquet':
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError('Reading Parquet requires pyarrow') from exc
        rows = pq.read_table(path if snapshot is None else io.BytesIO(snapshot), use_threads=False).to_pylist()
    else:
        raise ValueError('Expected a .json, .csv or .parquet file')
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Expected a nonempty list of records')
    return rows


def load_traces(path: Path, *, snapshot: bytes | None = None) -> tuple[Trace, ...]:
    rows = read_rows(path, integer=('size', 'tier', 'transfer_bytes', 'outstanding'),
                     numeric=('clock_ghz', 'predicted_cycles', 'device_cycles', 'wall_us', 'host_launch_us'),
                     arrays=('replay_cycles',), snapshot=snapshot)
    traces = []
    allowed = {f.name for f in fields(Trace)}
    for index, row in enumerate(rows, 1):
        try:
            if set(row) - allowed:
                raise ValueError(f'Unexpected fields {sorted(set(row) - allowed)}')
            if 'replay_cycles' in row:
                if not isinstance(row['replay_cycles'], list):
                    raise ValueError('replay_cycles must be an array')
                row['replay_cycles'] = tuple(row['replay_cycles'])
            traces.append(Trace(**row))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid trace at row {index}: {exc}') from exc
    return tuple(traces)
