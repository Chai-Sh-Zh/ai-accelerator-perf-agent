"""Validated per-layer MiniCPM5 captures. Routing evidence alone cannot anchor device timing."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from perf_agent.adapters.model_topology_adapter import MINICPM5_SOURCE, load_minicpm5_topology
from perf_agent.adapters.profiler_trace_adapter import read_rows
from perf_agent.ir.base import CoverageTag, sha256_obj


@dataclass(frozen=True)
class LayerRoute:
    model_id: str
    config_hash: str
    dataset_id: str
    sample_id: str
    source: str
    split: str
    batch: int
    sequence: int
    past: int
    layer: int
    layer_type: str
    top_k: int
    histogram: tuple[int, ...]
    e_score_correction_bias: tuple[float, ...]

    def __post_init__(self) -> None:
        t = load_minicpm5_topology()
        if self.model_id != MINICPM5_SOURCE.split(':')[0] or self.config_hash != t.config_hash:
            raise ValueError('Routing belongs to another model or topology')
        if any(not isinstance(key, str) or not key.strip() for key in (self.dataset_id, self.sample_id)):
            raise ValueError('Routing requires dataset_id and sample_id')
        if self.source not in ('inference', 'synthetic') or self.split not in ('train', 'validation', 'test'):
            raise ValueError('Declare inference/synthetic and train/validation/test split')
        if any(type(n) is not int for n in (self.batch, self.sequence, self.past, self.layer, self.top_k)):
            raise ValueError('Expected integer dimensions and indices')
        if min(self.batch, self.sequence) < 1 or self.past < 0 or self.sequence + self.past > 524288 or (
            self.past and self.sequence != 1
        ):
            raise ValueError('Expected full prefill or a single decode step')
        if not 1 <= self.layer < t.layers or self.layer_type != 'moe' or self.top_k != t.top_k:
            raise ValueError('Expected MiniCPM5 MoE layers 1..27 with top_k=16')
        tokens = self.batch * self.sequence
        if (not isinstance(self.histogram, tuple) or len(self.histogram) != t.experts
                or any(type(count) is not int or not 0 <= count <= tokens for count in self.histogram)
                or sum(self.histogram) != tokens * t.top_k):
            raise ValueError('Expert histogram violates distinct top-k or token conservation')
        bias = self.e_score_correction_bias
        if (not isinstance(bias, tuple) or len(bias) != t.experts or any(
            type(v) not in (int, float) or not -3.4028234663852886e38 <= v <= 3.4028234663852886e38
            for v in bias
        )):
            raise ValueError('Expected 160 finite, FP32-range e_score_correction_bias values')

    @property
    def alpha(self) -> float:
        return max(self.histogram) * len(self.histogram) / sum(self.histogram)

    @property
    def active_experts(self) -> int:
        return sum(x > 0 for x in self.histogram)


def validate_sample(routes: tuple[LayerRoute, ...], *, batch: int, sequence: int, past: int) -> None:
    """Reject partial captures and mixtures of captures, even through the direct Python API."""
    if not routes or not all(isinstance(r, LayerRoute) for r in routes):
        raise ValueError('Expected validated routing rows')
    if tuple(r.layer for r in routes) != tuple(range(1, load_minicpm5_topology().layers)):
        raise ValueError('Each sample needs exactly one row per MoE layer in layer order')
    if len({(r.dataset_id, r.sample_id, r.split, r.source) for r in routes}) != 1 or any(
        (r.batch, r.sequence, r.past) != (batch, sequence, past) for r in routes
    ):
        raise ValueError('Inconsistent routing provenance or workload dimensions')


@dataclass(frozen=True)
class RoutingDataset:
    rows: tuple[LayerRoute, ...]

    def __post_init__(self) -> None:
        if not self.rows or len({(r.dataset_id, r.source) for r in self.rows}) != 1:
            raise ValueError('Provide one nonempty dataset with one provenance')
        by_sample: dict[str, list[LayerRoute]] = defaultdict(list)
        bias = {}
        for row in self.rows:
            by_sample[row.sample_id].append(row)
            if row.e_score_correction_bias != bias.setdefault(row.layer, row.e_score_correction_bias):
                raise ValueError('Layer correction bias changed within a dataset')
        for sample in by_sample.values():
            r = sample[0]
            validate_sample(tuple(sample), batch=r.batch, sequence=r.sequence, past=r.past)

    def sample(self, sample_id: str, *, split: str, batch: int, sequence: int, past: int) -> tuple[LayerRoute, ...]:
        rows = tuple(r for r in self.rows if r.sample_id == sample_id and r.split == split)
        validate_sample(rows, batch=batch, sequence=sequence, past=past)
        return rows

    def summary(self) -> dict:
        groups: dict[tuple, list[LayerRoute]] = defaultdict(list)
        for row in self.rows:
            groups[row.split, row.batch, row.sequence, row.past, row.layer].append(row)
        stats = []
        for (split, batch, sequence, past, layer), group in sorted(groups.items()):
            bias = group[0].e_score_correction_bias
            stats.append(dict(
                split=split, batch=batch, sequence=sequence, past=past, layer=layer, n=len(group),
                mean_alpha=math.fsum(r.alpha for r in group) / len(group),
                peak_alpha=max(r.alpha for r in group),
                mean_active_experts=math.fsum(r.active_experts for r in group) / len(group),
                bias_min=min(bias), bias_max=max(bias), bias_mean=math.fsum(bias) / len(bias),
            ))
        first = self.rows[0]
        return dict(dataset_id=first.dataset_id, source=first.source, config_hash=first.config_hash,
                    model_id=first.model_id, dataset_sha256=sha256_obj(self.rows), groups=stats,
                    coverage_tag=CoverageTag.EXTRAPOLATED)


def load_routing_dataset(path: Path) -> RoutingDataset:
    rows = read_rows(path, integer=('batch', 'sequence', 'past', 'layer', 'top_k'),
                     arrays=('histogram', 'e_score_correction_bias'))
    routes = []
    for index, row in enumerate(rows, 1):
        try:
            for key in ('histogram', 'e_score_correction_bias'):
                if not isinstance(row.get(key), list):
                    raise ValueError(f'Expected an array for {key}')
                row[key] = tuple(row[key])
            routes.append(LayerRoute(**row))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid routing row {index}: {exc}') from exc
    return RoutingDataset(tuple(sorted(routes, key=lambda r: (r.sample_id, r.layer))))
