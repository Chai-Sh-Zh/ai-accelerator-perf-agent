"""Explicit inference-gate hooks for the frozen MiniCPM5 routing input contract."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from perf_agent.adapters.model_topology_adapter import MINICPM5_SOURCE, load_minicpm5_topology
from perf_agent.adapters.routing_trace_adapter import (
    LayerRoute,
    RoutingDataset,
    _token_histogram,
    validate_sample_metadata,
)
from perf_agent.ir.base import sha256_bytes


def _as_list(value: Any) -> list:
    # Torch stays in the caller's inference environment. No model code is imported here.
    for method in ("detach", "cpu", "tolist"):
        if callable(getattr(value, method, None)):
            value = getattr(value, method)()
    if not isinstance(value, list):
        raise ValueError("Captured experts and bias must be lists or tensors convertible to lists")
    return value


class RoutingCapture:
    """Collect one complete 27-layer sample per explicit model forward boundary.

    Gate selection and output semantics are supplied by the inference integration.
    This collector cannot establish that a supplied module belongs to MiniCPM5.
    Use from one inference thread, without checkpoint recomputation or padding.
    """

    def __init__(self, *, dataset_id: str, source: str):
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError("A nonempty dataset_id is required")
        if source not in ("inference", "synthetic"):
            raise ValueError("Declare inference or synthetic capture provenance")
        self.dataset_id = dataset_id
        self.source = source
        self._samples: dict[str, tuple[LayerRoute, ...]] = {}
        self._active: dict[str, Any] | None = None
        self._pending: dict[int, LayerRoute] = {}
        self._hooks_active = False

    @contextmanager
    def sample(self, *, sample_id: str, split: str, batch: int, sequence: int,
               past: int = 0) -> Iterator[RoutingCapture]:
        """Commit complete samples only. Failed or incomplete forwards are discarded."""
        if self._active is not None:
            raise ValueError("Nested or concurrent capture samples are unsupported")
        topology = load_minicpm5_topology()
        metadata = dict(dataset_id=self.dataset_id, source=self.source, sample_id=sample_id,
                        split=split, batch=batch, sequence=sequence, past=past)
        validate_sample_metadata(**metadata)
        if sample_id in self._samples:
            raise ValueError("sample_id already exists in this dataset")
        self._active = dict(**metadata, model_id=MINICPM5_SOURCE.split(":")[0], config_hash=topology.config_hash)
        self._pending = {}
        try:
            yield self
            if set(self._pending) != set(range(1, topology.layers)):
                raise ValueError("Each forward must capture all 27 MoE layers exactly once")
            rows = tuple(self._pending[layer] for layer in range(1, topology.layers))
            # Comparing with the first sample suffices and keeps collection linear in sample count.
            first = next(iter(self._samples.values()), ())
            RoutingDataset(first + rows)
            self._samples[sample_id] = rows
        finally:
            self._active = None
            self._pending = {}

    def record_layer(self, layer: int, token_experts: Any, e_score_correction_bias: Any) -> None:
        """Record selected integer expert IDs, never scores or recomputed top-k choices."""
        if self._active is None:
            raise ValueError("Open a sample before recording routing")
        if type(layer) is not int or not 1 <= layer <= 27 or layer in self._pending:
            raise ValueError("Each MoE layer 1..27 must be captured exactly once")
        choices = _as_list(token_experts)
        batch, sequence = self._active["batch"], self._active["sequence"]
        if choices and isinstance(choices[0], list) and choices[0] and isinstance(choices[0][0], list):
            if len(choices) != batch or any(not isinstance(row, list) or len(row) != sequence for row in choices):
                raise ValueError("Rank-3 selected experts must have shape [batch, sequence, 16]")
            choices = [token for row in choices for token in row]
        if any(not isinstance(row, list) for row in choices):
            raise ValueError("Selected experts must have shape [batch*sequence, 16]")
        selected = tuple(tuple(row) for row in choices)
        histogram = _token_histogram(selected, batch * sequence)
        row = LayerRoute(**self._active, layer=layer, layer_type="moe", top_k=16,
                         histogram=histogram, token_experts=selected,
                         e_score_correction_bias=tuple(_as_list(e_score_correction_bias)))
        self._pending[layer] = row

    @contextmanager
    def hooks(self, gates: Mapping[int, Any], *, selected_experts: Callable[[Any], Any],
              correction_bias: Callable[[Any], Any]) -> Iterator[None]:
        """Attach explicit forward hooks and remove all handles even after inference fails.

        selected_experts extracts actual selected IDs from a gate output. correction_bias
        extracts the gate's unmodified bias tensor. No output-tuple layout is assumed.
        """
        if self._hooks_active:
            raise ValueError("Capture hooks are already installed")
        if (set(gates) != set(range(1, 28)) or any(type(layer) is not int for layer in gates)
                or len({id(gate) for gate in gates.values()}) != 27
                or not callable(selected_experts) or not callable(correction_bias)
                or any(not callable(getattr(gate, "register_forward_hook", None)) for gate in gates.values())):
            raise ValueError("Provide 27 distinct gate modules keyed by MoE layer 1..27 and explicit selectors")
        self._hooks_active = True
        try:
            with ExitStack() as cleanup:
                for layer, gate in sorted(gates.items()):
                    def capture(module, args, output, *, layer=layer):
                        self.record_layer(layer, selected_experts(output), correction_bias(module))

                    cleanup.callback(gate.register_forward_hook(capture).remove)
                yield
        finally:
            self._hooks_active = False

    def dataset(self) -> RoutingDataset:
        if self._active is not None:
            raise ValueError("Finish the active sample before exporting")
        return RoutingDataset(tuple(row for name in sorted(self._samples) for row in self._samples[name]))

    def export(self, path: Path) -> dict:
        """Write a new importable routing dataset and return its provenance summary."""
        dataset = self.dataset()
        # Raw collection evidence uses lossless JSON float encoding.
        # The IR serializer rounds floats to twelve decimal places.
        payload = (json.dumps([asdict(row) for row in dataset.rows], sort_keys=True,
                              ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
        return RoutingDataset(dataset.rows, input_sha256=sha256_bytes(payload)).summary()
