"""Validated per-layer MiniCPM5 captures. Routing evidence alone cannot anchor device timing."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from perf_agent.adapters.model_topology_adapter import MINICPM5_SOURCE, load_minicpm5_topology
from perf_agent.adapters.profiler_trace_adapter import read_rows
from perf_agent.ir.base import CoverageTag, QuantFormat, sha256_bytes, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR


def _token_histogram(choices: tuple[tuple[int, ...], ...], tokens: int) -> tuple[int, ...]:
    topology = load_minicpm5_topology()
    if not isinstance(choices, tuple) or len(choices) != tokens:
        raise ValueError("token_experts needs one row per batch/sequence token")
    counts = [0] * topology.experts
    for row in choices:
        if (not isinstance(row, tuple) or len(row) != topology.top_k
                or any(type(expert) is not int or not 0 <= expert < topology.experts for expert in row)
                or len(set(row)) != topology.top_k):
            raise ValueError("Each token_experts row requires 16 distinct integer expert IDs in [0,159]")
        for expert in row:
            counts[expert] += 1
    return tuple(counts)


def validate_sample_metadata(*, dataset_id: str, sample_id: str, source: str, split: str,
                             batch: int, sequence: int, past: int) -> None:
    """Validate common capture and file-import fields before collecting any routing data."""
    if any(not isinstance(key, str) or not key.strip() for key in (dataset_id, sample_id)):
        raise ValueError('Routing requires dataset_id and sample_id')
    if source not in ('inference', 'synthetic') or split not in ('train', 'validation', 'test'):
        raise ValueError('Declare inference/synthetic and train/validation/test split')
    if any(type(n) is not int for n in (batch, sequence, past)):
        raise ValueError('Expected integer dimensions and indices')
    if min(batch, sequence) < 1 or past < 0 or sequence + past > 524288 or (past and sequence != 1):
        raise ValueError('Expected full prefill or a single decode step')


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
    token_experts: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        t = load_minicpm5_topology()
        if self.model_id != MINICPM5_SOURCE.split(':')[0] or self.config_hash != t.config_hash:
            raise ValueError('Routing belongs to another model or topology')
        validate_sample_metadata(dataset_id=self.dataset_id, sample_id=self.sample_id, source=self.source,
                                 split=self.split, batch=self.batch, sequence=self.sequence, past=self.past)
        if any(type(n) is not int for n in (self.layer, self.top_k)):
            raise ValueError('Expected integer dimensions and indices')
        if not 1 <= self.layer < t.layers or self.layer_type != 'moe' or self.top_k != t.top_k:
            raise ValueError('Expected MiniCPM5 MoE layers 1..27 with top_k=16')
        tokens = self.batch * self.sequence
        if not isinstance(self.token_experts, tuple):
            raise ValueError("token_experts must be a tuple of top-k tuples")
        if self.token_experts and _token_histogram(self.token_experts, tokens) != self.histogram:
            raise ValueError("token_experts do not match the declared expert histogram")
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
    input_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.input_sha256 is not None and re.fullmatch(r"[0-9a-f]{64}", self.input_sha256) is None:
            raise ValueError("input_sha256 must be a full SHA-256 digest")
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
                    model_id=first.model_id, dataset_sha256=sha256_obj(self.rows),
                    input_sha256=self.input_sha256,
                    token_capture_rows=sum(bool(row.token_experts) for row in self.rows), groups=stats,
                    coverage_tag=CoverageTag.EXTRAPOLATED)

    def shape_metrics(self, hw: HardwarePerformanceIR) -> dict:
        """Compare each complete capture with the uniform routing assumption at its own shape."""
        from perf_agent.engine.moe_attention import routing_summary

        topology = load_minicpm5_topology()
        alignment = hw.configured_spec.num_slices * hw.tae_efficiency.m_align_slice
        expert_bytes = (3 * topology.hidden * topology.expert_intermediate
                        * QuantFormat.W4A16_G128_SCALE.weight_bytes_per_param)
        groups: dict[str, list[LayerRoute]] = defaultdict(list)
        for route in self.rows:
            groups[route.sample_id].append(route)
        samples = []
        for sample_id, routes in sorted(groups.items()):
            first = routes[0]
            tokens = first.batch * first.sequence
            theory = routing_summary(tokens, hw=hw)
            expected_active = theory["expected_unique_experts"]
            expected_bytes = expected_active * expert_bytes
            layers = []
            for route in routes:
                padded = sum(math.ceil(count / alignment) * alignment for count in route.histogram if count)
                assignments = sum(route.histogram)
                active_bytes = route.active_experts * expert_bytes
                layers.append({"layer": route.layer, "active_experts": route.active_experts,
                               "expected_uniform_active_experts": expected_active,
                               "active_routed_weight_bytes": active_bytes,
                               "expected_uniform_routed_weight_bytes": expected_bytes,
                               "captured_to_uniform_weight_ratio": active_bytes / expected_bytes,
                               "logical_assignments": assignments, "hardware_padded_rows": padded,
                               "padding_waste_rows": padded - assignments,
                               "padding_waste_fraction": (padded - assignments) / padded,
                               "uniform_representative_padded_rows": theory["hardware_padded_tokens"]})
            samples.append({"sample_id": sample_id, "split": first.split, "batch": first.batch,
                            "sequence": first.sequence, "past": first.past, "layers": layers,
                            "active_routed_weight_bytes": math.fsum(row["active_routed_weight_bytes"] for row in layers),
                            "expected_uniform_routed_weight_bytes": len(layers) * expected_bytes})
        return {"dataset_id": self.rows[0].dataset_id, "source": self.rows[0].source,
                "input_sha256": self.input_sha256, "dataset_sha256": sha256_obj(self.rows),
                "coverage_tag": "extrapolated", "hardware_measurement": False,
                "hw_cfg_commit_sha": hw.hw_cfg_commit_sha, "core_row_alignment": alignment,
                "expert_weight_bytes": expert_bytes, "quant_format": "W4A16_G128_SCALE",
                "weight_scope": "routed expert weights only, with one read per active expert per layer",
                "padding_scope": "independent expert M-row alignment across all configured slices",
                "uniform_weight_model": "coupon-collector expected distinct experts, alpha=1",
                "uniform_padding_model": "balanced representative histogram, separate from expected distinct experts",
                "samples": samples}


def load_routing_dataset(path: Path, *, expected_input_sha256: str | None = None) -> RoutingDataset:
    path = Path(path)
    snapshot = path.read_bytes()
    digest = sha256_bytes(snapshot)
    if expected_input_sha256 is not None and expected_input_sha256 != digest:
        raise ValueError("Routing input SHA-256 differs from --expected-input-sha256")
    rows = read_rows(path, integer=('batch', 'sequence', 'past', 'layer', 'top_k'),
                     arrays=('histogram', 'e_score_correction_bias', 'token_experts'), snapshot=snapshot)
    routes = []
    for index, row in enumerate(rows, 1):
        try:
            if 'token_experts' in row:
                choices = row['token_experts']
                if not isinstance(choices, list) or not choices or any(not isinstance(v, list) for v in choices):
                    raise ValueError("token_experts must be a nonempty array of top-k arrays")
                if any(type(row.get(key)) is not int or row[key] < 1 for key in ('batch', 'sequence')):
                    raise ValueError("token_experts requires positive integer batch and sequence")
                row['token_experts'] = tuple(tuple(v) for v in choices)
                derived = _token_histogram(row['token_experts'], row['batch'] * row['sequence'])
                if 'histogram' not in row:
                    row['histogram'] = list(derived)
            for key in ('histogram', 'e_score_correction_bias'):
                if not isinstance(row.get(key), list):
                    raise ValueError(f'Expected an array for {key}')
                row[key] = tuple(row[key])
            routes.append(LayerRoute(**row))
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid routing row {index}: {exc}') from exc
    return RoutingDataset(tuple(sorted(routes, key=lambda r: (r.sample_id, r.layer))), input_sha256=digest)
