"""Local HF/Safetensors and ONNX inventories with explicit lowering to supported IRs."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from perf_agent.ir.base import (
    ColdFetchReason,
    EngineType,
    ExecutionPhase,
    QuantFormat,
    ResidencyState,
    sha256_bytes,
    sha256_obj,
)
from perf_agent.ir.workload import OperatorNode, TensorEdge, WorkloadIR

_DTYPE_BITS = {
    "BOOL": 8, "U8": 8, "I8": 8, "F8_E4M3": 8, "F8_E5M2": 8,
    "F16": 16, "BF16": 16, "I16": 16, "U16": 16,
    "F32": 32, "I32": 32, "U32": 32, "F64": 64, "I64": 64, "U64": 64,
}


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate JSON field in model metadata")
    return obj


def _parse_object(data: bytes) -> dict[str, Any]:
    payload = json.loads(data, object_pairs_hook=_unique_fields)
    if not isinstance(payload, dict):
        raise ValueError("Expected a model metadata JSON object")
    return payload


def _safetensors(path: Path) -> tuple[str, dict[str, Any]]:
    """Read only the header and verify the declared tensor spans against file length."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        size = int.from_bytes(prefix, "little")
        data_size = path.stat().st_size - 8 - size
        if len(prefix) != 8 or data_size < 0 or not 0 < size <= 100_000_000:
            raise ValueError(f"Invalid Safetensors header length for {path.name}")
        header = stream.read(size)
    tensors, ranges = {}, []
    for name, info in _parse_object(header).items():
        if name == "__metadata__":
            continue
        if not name or not isinstance(info, dict):
            raise ValueError("Malformed tensor metadata")
        dtype, shape, span = (info.get(key) for key in ("dtype", "shape", "data_offsets"))
        if not isinstance(dtype, str) or dtype not in _DTYPE_BITS:
            raise ValueError(f"Unsupported Safetensors dtype for {name}")
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape for {name}")
        if not isinstance(span, list) or len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError(f"Invalid data offsets for {name}")
        count = math.prod(shape)
        if (span[1] - span[0]) * 8 != count * _DTYPE_BITS[dtype]:
            raise ValueError(f"Shape and byte span disagree for {name}")
        ranges.append(tuple(span))
        tensors[name] = dict(dtype=dtype, shape=shape, elements=count, shard=path.name, data_offsets=span)
    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise ValueError(f"Gap or overlap in Safetensors data for {path.name}")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"Safetensors payload size mismatch for {path.name}")
    return sha256_bytes(header), tensors


def _cross_check(snapshot: Path, script: Path, inventory: dict[str, Any]) -> dict[str, Any]:
    """Call the user-supplied trusted hf_inspect.py in its offline mode."""
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "inspection.json"
        try:
            subprocess.run([sys.executable, "-I", str(script.resolve()), "--local-dir", str(snapshot.resolve()),
                            "--out", str(output)], stdout=subprocess.DEVNULL, check=True, timeout=120)
        except subprocess.SubprocessError as exc:
            raise ValueError("hf_inspect.py failed for this snapshot") from exc
        summary = _parse_object(output.read_bytes())
    if (summary.get("config") != inventory["config"] or summary.get("total_params") != inventory["elements"]
            or summary.get("dtype_params") != inventory["dtype_elements"]):
        raise ValueError("hf_inspect.py disagrees with config or Safetensors inventory")
    return dict(script_sha256=sha256_bytes(script.read_bytes()), layer_groups=summary.get("layer_groups"),
                flags=summary.get("flags"))


def inspect_hf_snapshot(snapshot: Path, *, hf_inspect: Path | None = None,
                        expected_config_hash: str | None = None,
                        expected_metadata_hash: str | None = None) -> dict[str, Any]:
    """Read a local HF snapshot. Metadata hashes exclude weight payloads."""
    raw = (snapshot / "config.json").read_bytes()
    config_hash = sha256_bytes(raw)
    if expected_config_hash is not None and config_hash != expected_config_hash:
        raise ValueError("HF config_hash mismatch")
    config = _parse_object(raw)
    index = snapshot / "model.safetensors.index.json"
    weight_map = None
    if index.is_file():
        weight_map = _parse_object(index.read_bytes()).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Missing or empty weight_map")
        for shard in weight_map.values():
            if (not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors")):
                raise ValueError("Expected local .safetensors shard filenames")
        shards = sorted(set(weight_map.values()))
    else:
        shards = sorted(path.name for path in snapshot.glob("*.safetensors"))
    weights: dict[str, Any] = {}
    headers: dict[str, str] = {}
    counts: dict[str, int] = {}
    for shard in shards:
        headers[shard], tensors = _safetensors(snapshot / shard)
        if tensors.keys() & weights.keys():
            raise ValueError("Tensor names must be unique across shards")
        weights.update(tensors)
        for info in tensors.values():
            dtype = info["dtype"]
            counts[dtype] = counts.get(dtype, 0) + info["elements"]
    if not weights:
        raise ValueError("No Safetensors weights found")
    if weight_map is not None and {name: info["shard"] for name, info in weights.items()} != weight_map:
        raise ValueError("Index weight_map differs from actual tensor shards")
    metadata_hash = sha256_obj(headers)
    if expected_metadata_hash is not None and metadata_hash != expected_metadata_hash:
        raise ValueError("HF metadata_hash mismatch")
    inventory = dict(format="hf", config=config, config_hash=config_hash, weights=weights,
                     header_sha256=headers, metadata_hash=metadata_hash, elements=sum(counts.values()),
                     dtype_elements=counts)
    if hf_inspect is not None:
        inventory["hf_inspect"] = _cross_check(snapshot, hf_inspect, inventory)
    return inventory


def inspect_onnx(path: Path, *, expected_config_hash: str | None = None) -> dict[str, Any]:
    """Validate a self-contained ONNX DAG and retain symbolic dimensions and graph connectivity."""
    try:
        import onnx
    except ImportError as exc:
        raise ValueError("ONNX import requires the optional onnx dependency") from exc
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if expected_config_hash is not None and digest != expected_config_hash:
        raise ValueError("ONNX config_hash mismatch")
    try:
        model = onnx.load_model_from_string(data)
        graph = model.graph
        if model.functions or graph.sparse_initializer or any(
            attr.type in {onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS}
            for node in graph.node for attr in node.attribute
        ):
            raise ValueError("Nested graphs, functions and sparse initializers are unsupported")
        if any(w.data_location == onnx.TensorProto.EXTERNAL for w in graph.initializer):
            raise ValueError("Import a self-contained ONNX file without external weights")
        onnx.checker.check_model(model)
        graph = onnx.shape_inference.infer_shapes(model, strict_mode=True, check_type=True).graph
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"ONNX validation failed ({exc})") from exc
    weights = {w.name: dict(dtype=onnx.TensorProto.DataType.Name(w.data_type), shape=list(w.dims),
                            elements=math.prod(w.dims), sha256=sha256_bytes(w.SerializeToString(deterministic=True)))
               for w in graph.initializer}
    tensors = {}
    for value in (*graph.input, *graph.value_info, *graph.output):
        if not value.type.HasField("tensor_type"):
            raise ValueError(f"Unsupported non-tensor input or output {value.name}")
        tensor = value.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in tensor.shape.dim]
        tensors[value.name] = dict(dtype=onnx.TensorProto.DataType.Name(tensor.elem_type),
                                   shape=dims if tensor.HasField("shape") else None)
    nodes = [dict(node_id=f"onnx_{idx}", name=n.name, domain=n.domain, op_type=n.op_type,
                  inputs=list(n.input), outputs=list(n.output),
                  attributes_sha256=sha256_obj({attr.name: sha256_bytes(attr.SerializeToString(deterministic=True))
                                                for attr in n.attribute}))
             for idx, n in enumerate(graph.node)]
    return dict(format="onnx", config_hash=digest, graph_name=graph.name, nodes=nodes, tensors=tensors,
                inputs=[t.name for t in graph.input], outputs=[t.name for t in graph.output],
                weights=weights, elements=sum(w["elements"] for w in weights.values()),
                opsets={item.domain: item.version for item in model.opset_import})


def _linear(op_id: str, m: int, k: int, n: int) -> OperatorNode:
    if any(type(x) is not int or x <= 0 for x in (m, k, n)):
        raise ValueError("Expected positive static M, K, N")
    return OperatorNode(op_id=op_id, op_type="linear", engine_hint=EngineType.TAE,
                        quant_format=QuantFormat.W16A16, m_tokens=m, k_dim=k, n_dim=n, param_count=k * n)


def hf_linear_workload(inventory: dict[str, Any], weight: str, tokens: int) -> WorkloadIR:
    """Lower one explicitly selected [out, in] linear weight for an A16 prefill diagnostic."""
    w = inventory["weights"].get(weight)
    if (inventory["format"] != "hf" or not w or len(w["shape"]) != 2 or w["dtype"] not in {"F16", "BF16"}):
        raise ValueError("Expected one named 2D F16/BF16 linear weight from an HF inventory")
    n, k = w["shape"]
    op = _linear("hf_linear", tokens, k, n)
    return WorkloadIR(workload_id="hf_linear", source_id=f"hf:{inventory['metadata_hash']}:{weight}",
                      config_hash=inventory["config_hash"], execution_phase=ExecutionPhase.PREFILL,
                      batch_size=1, seq_len=tokens, kv_len=0, chunk_size=None, expected_total_params=w["elements"],
                      operators=(op,), notes="Single selected projection with A16 input, excluding bias")


def hf_mlp_workload(inventory: dict[str, Any], prefix: str, tokens: int) -> WorkloadIR:
    """Lower an explicitly selected HF SwiGLU MLP block with DDR materialization."""
    if inventory["format"] != "hf" or not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Expected an HF inventory and a nonempty MLP prefix")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    base = prefix.rstrip(".")
    weights = inventory["weights"]
    names = {part: f"{base}.{part}_proj.weight" for part in ("gate", "up", "down")}
    scope = {name for name in weights if name.startswith(base + ".")}
    selected = {name for name in scope if name.endswith(".weight") or name.endswith(".bias")}
    expected = set(names.values())
    if selected != expected:
        missing, extra = sorted(expected - selected), sorted(selected - expected)
        raise ValueError(f"Selected HF MLP prefix must contain exactly gate/up/down weights; missing={missing}, extra={extra}")
    tensors = [weights[names[part]] for part in ("gate", "up", "down")]
    if any(t["dtype"] not in {"F16", "BF16"} or len(t["shape"]) != 2 for t in tensors):
        raise ValueError("HF SwiGLU projections require 2D F16/BF16 weights")
    gate, up, down = tensors
    intermediate, hidden = gate["shape"]
    if (up["shape"] != [intermediate, hidden] or down["shape"] != [hidden, intermediate]
            or len({t["dtype"] for t in tensors}) != 1):
        raise ValueError("Inconsistent gate/up/down HF MLP dimensions or dtypes")
    config = inventory["config"]
    configured_hidden = config.get("hidden_size", config.get("n_embd"))
    configured_intermediate = config.get("intermediate_size")
    if ((configured_hidden is not None and configured_hidden != hidden)
            or (configured_intermediate is not None and configured_intermediate != intermediate)):
        raise ValueError("Selected HF MLP dimensions disagree with config.json")
    operators = (
        _linear("hf_mlp_gate", tokens, hidden, intermediate),
        _linear("hf_mlp_up", tokens, hidden, intermediate),
        OperatorNode(op_id="hf_mlp_swiglu", op_type="swiglu", engine_hint=EngineType.VAE,
                     quant_format=QuantFormat.W16A16, is_mac_op=False, m_tokens=tokens, k_dim=0,
                     n_dim=intermediate, vector_elements=tokens * intermediate, param_count=0,
                     cold_fetch_reason=ColdFetchReason.PROLOGUE_COLD_FETCH),
        _linear("hf_mlp_down", tokens, intermediate, hidden),
    )
    tensor_bytes = tokens * intermediate * 2
    edges = (
        TensorEdge("hf_mlp_gate_to_swiglu", "hf_mlp_gate", "hf_mlp_swiglu", "gate_out", tensor_bytes,
                   ResidencyState.MATERIALIZED_DDR),
        TensorEdge("hf_mlp_up_to_swiglu", "hf_mlp_up", "hf_mlp_swiglu", "up_out", tensor_bytes,
                   ResidencyState.MATERIALIZED_DDR),
        TensorEdge("hf_mlp_swiglu_to_down", "hf_mlp_swiglu", "hf_mlp_down", "hidden_out", tensor_bytes,
                   ResidencyState.MATERIALIZED_DDR),
    )
    return WorkloadIR(workload_id="hf_swiglu_mlp", source_id=f"hf:{inventory['metadata_hash']}:{base}",
                      config_hash=inventory["config_hash"], execution_phase=ExecutionPhase.PREFILL,
                      batch_size=1, seq_len=tokens, kv_len=0, chunk_size=None,
                      expected_total_params=sum(t["elements"] for t in tensors),
                      operators=operators, edges=edges,
                      notes="Explicit HF gate/up/SwiGLU/down block with materialized BF16/F16 activations")


def onnx_linear_workload(inventory: dict[str, Any], dimension_bindings: dict[str, int] | None = None) -> WorkloadIR:
    """Lower a static W16A16 MatMul and supported pointwise DAG to Workload IR."""
    if inventory["format"] != "onnx" or not inventory["nodes"]:
        raise ValueError("Expected a nonempty ONNX DAG")
    tensors, weights = inventory["tensors"], inventory["weights"]
    dimension_bindings = dimension_bindings or {}

    def concrete(shape: list[Any] | None) -> list[int] | None:
        if shape is None:
            return None
        result = []
        for dim in shape:
            if type(dim) is int:
                result.append(dim)
            elif isinstance(dim, str) and dim in dimension_bindings:
                value = dimension_bindings[dim]
                if type(value) is not int or value <= 0:
                    raise ValueError(f"Symbolic dimension {dim} must bind to a positive integer")
                result.append(value)
            else:
                raise ValueError("Only explicitly bound static tensor dimensions can be lowered")
        return result

    operators, edges = [], []
    producers: dict[str, str] = {}
    used = set()
    prefix = None
    rank = None
    graph_inputs = set(inventory["inputs"])
    for node in inventory["nodes"]:
        op_type = node["op_type"]
        inputs, outputs = node["inputs"], node["outputs"]
        if node["domain"] or op_type not in {"MatMul", "Sigmoid", "Mul", "Add"} or len(outputs) != 1:
            raise ValueError("Only standard ONNX MatMul, Sigmoid, Mul and Add nodes can be lowered")
        out = node["outputs"][0]
        if out not in tensors:
            raise ValueError("Missing inferred output tensor metadata")
        out_shape = concrete(tensors[out]["shape"])
        if not out_shape or len(out_shape) not in (2, 3):
            raise ValueError("Only static 2D/3D activation tensors are supported")
        if op_type == "MatMul":
            if len(inputs) != 2:
                raise ValueError("MatMul must have two inputs")
            x, w = inputs
            if (w not in weights or w in used or w in inventory["inputs"] or x in weights
                    or x not in tensors or (x not in producers and x not in graph_inputs)):
                raise ValueError("Expected static unique initializer and inferred activation for MatMul")
            used.add(w)
            shape, weight_shape = concrete(tensors[x]["shape"]), concrete(weights[w]["shape"])
            if (not shape or len(shape) not in (2, 3) or len(weight_shape) != 2):
                raise ValueError("Only static [M,K] or [B,M,K] activations with [K,N] weights are supported")
            k, n = weight_shape
            dims = (1, shape[0]) if len(shape) == 2 else tuple(shape[:-1])
            if (shape[-1] != k or out_shape != [*shape[:-1], n]
                    or (prefix is not None and prefix != dims)):
                raise ValueError("Inconsistent MatMul dimensions")
            prefix = dims
            rank = len(shape)
            dtypes = {tensors[x]["dtype"], tensors[out]["dtype"], weights[w]["dtype"]}
            if len(dtypes) != 1 or not dtypes <= {"FLOAT16", "BFLOAT16"}:
                raise ValueError("Only W16A16 MatMul is supported")
            m = math.prod(dims)
            op = _linear(node["node_id"], m, k, n)
        else:
            arity = 1 if op_type == "Sigmoid" else 2
            if len(inputs) != arity or any(
                name not in tensors and not (op_type == "Add" and name in weights) for name in inputs
            ):
                raise ValueError(f"ONNX {op_type} needs {arity} inferred tensor inputs")
            if rank is None or len(out_shape) != rank:
                raise ValueError("Pointwise nodes must follow a supported MatMul at the same tensor rank")
            input_shapes = [concrete(tensors[name]["shape"]) if name in tensors else None for name in inputs]
            bias_name = None
            if op_type == "Add" and len(inputs) == 2:
                initializer_inputs = [name for name in inputs if name in weights]
                activation_inputs = [name for name in inputs if name in producers]
                if len(initializer_inputs) == 1 and len(activation_inputs) == 1:
                    bias_name = initializer_inputs[0]
                    activation_name = activation_inputs[0]
                    if bias_name in graph_inputs:
                        raise ValueError("Bias initializer cannot also be a runtime graph input")
                    activation_shape = concrete(tensors[activation_name]["shape"])
                    bias_shape = concrete(weights[bias_name]["shape"])
                    if rank != 3 or activation_shape != out_shape or len(bias_shape) not in (1, 2, 3):
                        raise ValueError("Initializer bias Add is supported only for rank-3 activations")
                    padded_bias = [1] * (3 - len(bias_shape)) + bias_shape
                    if padded_bias != [1, 1, out_shape[-1]]:
                        raise ValueError("Bias Add supports only channel-wise [N], [1,N] or [1,1,N] broadcast")
                    if (weights[bias_name]["dtype"] != tensors[activation_name]["dtype"]
                            or tensors[out]["dtype"] != tensors[activation_name]["dtype"]):
                        raise ValueError("Bias Add requires matching W16A16 dtypes")
                    if bias_name in used:
                        raise ValueError("An ONNX initializer may be consumed only once")
                    used.add(bias_name)
                elif initializer_inputs:
                    raise ValueError("Bias Add requires exactly one initializer and one supported activation input")
            if bias_name is None and any(shape != out_shape for shape in input_shapes):
                raise ValueError("Pointwise ONNX nodes require exact same-shaped inputs without broadcasting")
            activation_inputs = [name for name in inputs if name != bias_name]
            if any(name not in producers for name in activation_inputs):
                raise ValueError("Pointwise ONNX nodes must consume outputs from supported graph operators")
            if bias_name is None and any(tensors[name]["dtype"] != tensors[out]["dtype"] for name in inputs):
                raise ValueError("Only same-dtype W16A16 pointwise nodes are supported")
            if tensors[out]["dtype"] not in {"FLOAT16", "BFLOAT16"}:
                raise ValueError("Only same-dtype W16A16 pointwise nodes are supported")
            m = math.prod(out_shape[:-1])
            n = out_shape[-1]
            op = OperatorNode(op_id=node["node_id"], op_type={"Sigmoid": "sigmoid", "Mul": "mul", "Add": "add"}[op_type],
                              engine_hint=EngineType.VAE, quant_format=QuantFormat.W16A16,
                              is_mac_op=False, m_tokens=m, k_dim=0, n_dim=n,
                              vector_elements=math.prod(out_shape),
                              param_count=weights[bias_name]["elements"] if bias_name is not None else 0)
            dims = tuple(out_shape[:-1]) if len(out_shape) == 3 else (1, out_shape[0])
            if prefix is not None and prefix != dims:
                raise ValueError("Inconsistent pointwise batch and token dimensions")
            prefix = dims
        operators.append(op)
        for name in inputs:
            if name in producers:
                size = math.prod(concrete(tensors[name]["shape"])) * 2
                edges.append(TensorEdge(f"e{len(edges)}", producers[name], op.op_id, name, size,
                                        ResidencyState.MATERIALIZED_DDR))
        producers[out] = op.op_id
    consumed_inputs = {name for node in inventory["nodes"] for name in node["inputs"] if name in graph_inputs}
    graph_outputs = set(inventory["outputs"])
    consumed_values = {name for node in inventory["nodes"] for name in node["inputs"]}
    terminal_values = {name for name in producers if name not in consumed_values}
    if (used != weights.keys() or prefix is None or not set(inventory["outputs"]) <= producers.keys()
            or consumed_inputs != graph_inputs or not terminal_values <= graph_outputs):
        raise ValueError("Cannot lower a graph with unaccounted weights or outputs")
    return WorkloadIR(workload_id="onnx_matmul", source_id=f"onnx:{inventory['config_hash']}",
                      config_hash=inventory["config_hash"], execution_phase=ExecutionPhase.PREFILL,
                      batch_size=prefix[0], seq_len=prefix[1], kv_len=0, chunk_size=None,
                      expected_total_params=inventory["elements"], operators=tuple(operators), edges=tuple(edges),
                      notes="Static shared-weight MatMul and supported pointwise DAG with DDR-materialized edges")
