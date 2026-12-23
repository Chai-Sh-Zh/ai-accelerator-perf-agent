"""Audit the pinned MiniCPM5 router bias tensors and optionally compare a routing capture."""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from statistics import median

from perf_agent.adapters.model_ingest import _parse_object
from perf_agent.adapters.model_topology_adapter import MINICPM5_SOURCE, load_minicpm5_topology
from perf_agent.adapters.routing_trace_adapter import load_routing_dataset
from perf_agent.ir.base import sha256_bytes

REVISION = "060a32668a2363f99451509bac436c103e7c5268"
SHARD = "model-00005-of-00006.safetensors"
CONFIG_SHA256 = "01f8b06b0f6aef54783a07995f9b9fede3234504096541910ac16d23ad42f5f0"
INDEX_SHA256 = "58f851f966b52ef4553fa6b129175e287674829e8b4c0c9643931d3bde15e645"
PREFIX_SHA256 = "5d9312928de3d4ec2f9446c97e5103d87c03c8976e500663c2f31e2782adb4d9"
PREFIX_SIZE = 69280
VECTOR = struct.Struct("<160f")


def _decode(prefix: bytes, weight_map: dict) -> dict[int, tuple[float, ...]]:
    offset = 8 + int.from_bytes(prefix[:8], "little")
    if not 8 < offset < len(prefix):
        raise ValueError("Missing or truncated Safetensors header")
    header = _parse_object(prefix[8:offset])
    names = {i: f"model.layers.{i}.mlp.gate.e_score_correction_bias" for i in range(1, 28)}
    for table in (header, weight_map):
        if {key for key in table if key.endswith(".e_score_correction_bias")} != set(names.values()):
            raise ValueError("Expected exactly one router bias for each of layers 1 through 27")
    values = {}
    starts = set()
    for layer, name in names.items():
        info = header[name]
        if weight_map[name] != SHARD or not isinstance(info, dict):
            raise ValueError(f"Invalid shard or metadata for {name}")
        if info.get("dtype") != "F32" or info.get("shape") != [160]:
            raise ValueError(f"Expected F32[160] for {name}")
        span = info.get("data_offsets")
        if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int for v in span):
            raise ValueError(f"Invalid offsets for {name}")
        start, end = span
        if (start < 0 or start % VECTOR.size or start in starts or end - start != VECTOR.size
                or end > len(names) * VECTOR.size or offset + end > len(prefix)):
            raise ValueError(f"Overlapping, misaligned or truncated data for {name}")
        starts.add(start)
        values[layer] = VECTOR.unpack_from(prefix, offset + start)
        if not all(map(math.isfinite, values[layer])):
            raise ValueError(f"Non-finite bias for {name}")
    return values


def _stats(values: tuple[float, ...]) -> dict:
    return {"count": len(values), "min": min(values), "max": max(values), "median": median(values),
            "mean": math.fsum(values) / len(values), "zeros": values.count(0.0)}


def audit_bias(snapshot: Path, *, shard: Path | None = None, routing_input: Path | None = None) -> dict:
    """Read a full snapshot or a local prefix, with byte pins scoped to the selected inputs."""
    config = (snapshot / "config.json").read_bytes()
    index = (snapshot / "model.safetensors.index.json").read_bytes()
    with (shard or snapshot / SHARD).open("rb") as stream:
        prefix = stream.read(PREFIX_SIZE)
    if len(prefix) != PREFIX_SIZE:
        raise ValueError(f"Truncated shard, need at least {PREFIX_SIZE} bytes")
    for label, data, digest in (("config", config, CONFIG_SHA256), ("index", index, INDEX_SHA256),
                                ("shard prefix", prefix, PREFIX_SHA256)):
        if sha256_bytes(data) != digest:
            raise ValueError(f"{label} SHA-256 mismatch for revision {REVISION}")
    topology = load_minicpm5_topology()
    metadata = _parse_object(config)
    expected = {"model_type": "minicpm5_moe", "num_hidden_layers": topology.layers,
                "n_routed_experts": topology.experts, "num_experts_per_tok": topology.top_k,
                "first_k_dense_replace": 1, "hidden_size": topology.hidden}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Incompatible MiniCPM5 configuration")
    weights = _parse_object(index).get("weight_map")
    if not isinstance(weights, dict):
        raise ValueError("Missing weight_map")
    vectors = _decode(prefix, weights)
    comparison = None
    if routing_input is not None:
        dataset = load_routing_dataset(routing_input)
        for row in dataset.rows:
            if row.e_score_correction_bias != vectors[row.layer]:
                raise ValueError(f"Bias mismatch for sample {row.sample_id}, layer {row.layer}")
        comparison = {"input_sha256": dataset.input_sha256, "source": dataset.rows[0].source,
                      "matched_rows": len(dataset.rows), "dataset_id": dataset.rows[0].dataset_id}
    return {"status": "passed", "model_id": MINICPM5_SOURCE.split(":")[0], "revision": REVISION,
            "config_sha256": CONFIG_SHA256, "index_sha256": INDEX_SHA256, "shard": SHARD,
            "prefix_bytes": PREFIX_SIZE, "prefix_sha256": PREFIX_SHA256,
            "hardware_measurement": False, "routing_comparison": comparison,
            "distribution": _stats(tuple(value for row in vectors.values() for value in row)),
            "layers": [{"layer": layer, "sha256": sha256_bytes(VECTOR.pack(*row)), **_stats(row)}
                       for layer, row in vectors.items()]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Local config and index directory")
    parser.add_argument("--shard", type=Path, help="Local shard or first 69,280 bytes of the pinned shard")
    parser.add_argument("--routing-input", type=Path, help="Compare every captured layer with the checkpoint")
    try:
        report = audit_bias(**vars(parser.parse_args(argv)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
