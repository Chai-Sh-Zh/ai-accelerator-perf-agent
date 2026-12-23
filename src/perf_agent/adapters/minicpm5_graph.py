"""MiniCPM5 logical operator graph with explicit tensor dependencies."""
import re
from dataclasses import replace

from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.moe_attention import routing_summary
from perf_agent.ir.base import EngineType, ExecutionPhase, QuantFormat, ResidencyState, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.workload import MoESpec, OperatorNode, TensorEdge, WorkloadIR


def build_minicpm5_graph(hw: HardwarePerformanceIR, *, batch: int = 1, sequence: int = 4096,
                         past: int = 0, alpha: float = 1.0,
                         chunk_size: int | None = None,
                         fusion_mask_7bit: tuple[bool, ...] = (False,) * 7,
                         routing_histograms: tuple[tuple[int, ...], ...] | None = None,
                         routing_dataset_id: str | None = None,
                         routing_dataset_sha256: str | None = None,
                         routing_source: str | None = None,
                         routing_split: str | None = None) -> WorkloadIR:
    """Describe a prefill or one decode step. Grouped weights count all static experts."""
    if type(batch) is not int or batch < 1 or type(sequence) is not int or sequence < 1:
        raise ValueError('positive integer batch and sequence required')
    if type(past) is not int or past < 0 or past + sequence > 524288 or (past and sequence != 1):
        raise ValueError('expected full prefill or single decode step within the context window')
    chunk_size = sequence if chunk_size is None else chunk_size
    if type(chunk_size) is not int or chunk_size != sequence:
        raise ValueError('M1b full-graph prediction requires chunk_size equal to sequence')
    if (not isinstance(fusion_mask_7bit, tuple) or len(fusion_mask_7bit) != 7
            or any(type(bit) is not bool for bit in fusion_mask_7bit)):
        raise ValueError('fusion_mask_7bit requires seven boolean bits')
    fuse_residual_norm, fuse_qkv, fuse_rope_append, fuse_attention_gate, fuse_router, fuse_swiglu, fuse_scatter = fusion_mask_7bit
    t = load_minicpm5_topology()
    rows = batch * sequence
    if routing_histograms is None:
        route = routing_summary(rows, alpha, hw=hw)
        histogram = route['representative_execution_histogram']
        layer_histograms = ()
    else:
        if (not isinstance(routing_histograms, tuple) or len(routing_histograms) != t.layers - 1
                or any(not isinstance(histogram, tuple) or len(histogram) != t.experts
                       or any(type(count) is not int or count < 0 for count in histogram)
                       or sum(histogram) != rows * t.top_k
                       or any(count > rows for count in histogram)
                       for histogram in routing_histograms)):
            raise ValueError('Expected one conserved expert histogram for each of the 27 MoE layers')
        if not all(isinstance(value, str) and value.strip() for value in
                   (routing_dataset_id, routing_dataset_sha256, routing_source, routing_split)):
            raise ValueError('Captured routing requires complete dataset provenance')
        if (re.fullmatch(r'[0-9a-f]{64}', routing_dataset_sha256) is None
                or routing_source not in {'inference', 'synthetic'}
                or routing_split not in {'train', 'validation', 'test'}):
            raise ValueError('Captured routing requires valid SHA-256, source and split provenance')
        layer_histograms = routing_histograms
        # MoESpec retains representative fields for compatibility with the
        # analytical solver. Grouped GEMM itself consumes each layer's histogram.
        histogram = layer_histograms[0]
        alpha = max(max(counts) * t.experts / sum(counts) for counts in routing_histograms)
    representative_histogram = (layer_histograms[0] if layer_histograms else histogram)
    moe = MoESpec(batch_seq_lens=(sequence,) * batch, expert_tokens_logical=representative_histogram,
                  expert_tokens_exec=representative_histogram, shared_tokens_logical=rows, shared_tokens_exec=rows,
                  m_align_slice=hw.tae_efficiency.m_align_slice, skew_alpha=alpha,
                  layer_histograms=layer_histograms, routing_dataset_id=routing_dataset_id,
                  routing_dataset_sha256=routing_dataset_sha256, routing_source=routing_source,
                  routing_split=routing_split)
    ops, edges = [], []
    sizes = {}
    prefix = ''

    def node(name, kind, width, inputs=(), *, count=rows, output_count=None, output_width=None,
             k=0, copies=1, params=0, engine=EngineType.VAE,
             quant=QuantFormat.W16A16, elem=2, mode=0):
        oid = prefix + name
        ops.append(OperatorNode(op_id=oid, op_type=kind, engine_hint=engine, quant_format=quant,
                                is_mac_op=k > 0, m_tokens=count, k_dim=k, n_dim=width,
                                vector_elements=0 if k else count * width, param_count=k * width * copies or params,
                                out_bytes_per_elem=elem, vae_operator_mode=mode))
        sizes[oid] = (output_count if output_count is not None else count) * (output_width if output_width is not None else width) * elem
        for source in inputs:
            size = sizes[source]
            residency = (ResidencyState.RESIDENT_L1 if size <= hw.configured_spec.l1_size_bytes
                         else ResidencyState.MATERIALIZED_DDR)
            edges.append(TensorEdge(f'{source}->{oid}', source, oid, source, size, residency))
        return oid

    def linear(name, k, n, source, *, count=rows, copies=1, quant=QuantFormat.W4A16_G128_SCALE):
        return node(name, 'grouped_linear' if copies > 1 else 'linear', n, (source,), k=k,
                    count=count, copies=copies, engine=EngineType.TAE, quant=quant)

    h = t.hidden
    q = t.query_heads * t.head_dim
    kv = t.kv_heads * t.head_dim
    residual = node('embedding', 'embedding', h, params=t.vocab * h, engine=EngineType.LDMA0,
                    quant=QuantFormat.W4A16_G128_SCALE)
    normalized = None

    def residual_add(name, skip, branch):
        if not fuse_residual_norm:
            return node(name, 'add', h, (skip, branch)), None
        combined = node(name, 'residual_add_rmsnorm', h, (skip, branch),
                        params=h, output_width=2 * h)
        skip_output = node(name + '_skip', 'split_view', h, (combined,))
        norm_output = node(name + '_normalized', 'split_view', h, (combined,))
        return skip_output, norm_output

    for layer in range(t.layers):
        prefix = f'layer_{layer:02d}.'
        if layer == 0 or not fuse_residual_norm:
            x = node('input_norm', 'rmsnorm', h, (residual,), params=h)
        else:
            x = normalized
        qgate = linear('qkv_gate_proj' if fuse_qkv else 'q_gate_proj',
                       h, 2 * q + 2 * kv if fuse_qkv else 2 * q, x)
        query = node('q_view', 'split_view', q, (qgate,))
        gate = node('gate_view', 'split_view', q, (qgate,))
        key = (node('k_view', 'split_view', kv, (qgate,)) if fuse_qkv
               else linear('k_proj', h, kv, x))
        value = (node('v_view', 'split_view', kv, (qgate,)) if fuse_qkv
                 else linear('v_proj', h, kv, x))
        if fuse_rope_append:
            fused_state = node('rope_kv_append', 'rope_kv_append', q + 2 * kv, (query, key, value),
                            engine=EngineType.VAE, mode=6)
            qr = node('rope_q_view', 'split_view', q, (fused_state,))
            kv_state = node('kv_state_view', 'split_view', 2 * kv, (fused_state,))
        else:
            qr = node('rope_q', 'rope', q, (query,), mode=6)
            kr = node('rope_k', 'rope', kv, (key,), mode=6)
            kv_state = node('kv_append', 'kv_append', 2 * kv, (kr, value), engine=EngineType.LDMA0)
        attention_inputs = (qr, kv_state, gate) if fuse_attention_gate else (qr, kv_state)
        attention = node('attention', ('attention_sigmoid_gate' if fuse_attention_gate else
                                      ('split_kv_attention' if past else 'causal_flash_attention')),
                         q, attention_inputs, mode=5)
        gated = attention if fuse_attention_gate else node('gated_attention', 'sigmoid_mul', q, (gate, attention))
        out = linear('o_proj', q, h, gated)
        residual, normalized = residual_add('attention_residual', residual, out)
        x = (normalized if fuse_residual_norm
             else node('ffn_norm', 'rmsnorm', h, (residual,), params=h))
        intermediate = t.expert_intermediate if layer else t.dense_intermediate
        branch = 'shared_' if layer else 'dense_'
        gate = linear(branch + 'gate', h, intermediate, x)
        up = linear(branch + 'up', h, intermediate, x)
        hidden = node(branch + 'swiglu', 'swiglu', intermediate, (gate, up))
        out = linear(branch + 'down', intermediate, h, hidden)
        if layer:
            logits = linear('router', h, t.experts, x, quant=QuantFormat.W16A16)
            scores = node('router_sigmoid', 'sigmoid', t.experts, (logits,), elem=4)
            biased = node('router_bias', 'bias_add', t.experts, (scores,), elem=4)
            if fuse_router:
                indices = node('router_topk', 'topk_unsorted', t.top_k, (biased,),
                               engine=EngineType.RVV, elem=4)
                scales = node('fused_router_weights', 'gather_normalize_scale', t.top_k,
                              (scores, indices), elem=4)
            else:
                indices = node('router_topk', 'topk_unsorted', t.top_k, (biased,), engine=EngineType.RVV, elem=4)
                weights = node('router_gather', 'gather_unbiased', t.top_k, (scores, indices), elem=4)
                norm = node('router_norm', 'normalize', t.top_k, (weights,), elem=4)
                scales = node('router_scale', 'scale', t.top_k, (norm,), elem=4)
            assignments = rows * t.top_k
            dispatched = node('dispatch', 'dispatch', h, (x, indices), count=assignments, engine=EngineType.TRANS)
            gu = linear('experts_gate_up', h, 2 * intermediate, dispatched, count=assignments, copies=t.experts)
            if fuse_swiglu:
                gu = node('experts_swiglu', 'packed_swiglu', intermediate, (gu,), count=assignments)
            else:
                gu_split = node('experts_gate_up_split', 'split_view', 2 * intermediate, (gu,), count=assignments)
                gu = node('experts_silu_mul', 'swiglu', intermediate, (gu_split,), count=assignments)
            down = linear('experts_down', intermediate, h, gu, count=assignments, copies=t.experts)
            if fuse_scatter:
                out = node('fused_moe_scatter_merge', 'weighted_scatter_add', h,
                           (down, scales, indices, out))
            else:
                gathered = node('scatter_add', 'weighted_scatter_add', h, (down, scales, indices))
                out = node('moe_merge', 'add', h, (out, gathered))
        residual, normalized = residual_add('ffn_residual', residual, out)
    prefix = ''
    norm = normalized if fuse_residual_norm else node('final_norm', 'rmsnorm', h, (residual,), params=h)
    selected = node('last_token', 'last_token_view', h, (norm,), count=batch)
    linear('lm_head', h, t.vocab, selected, count=batch)
    # A tensor remains live through its last consumer. Reserve the combined live
    # footprint, including each new output, before choosing resident L1 storage.
    # Fan-out edges share one allocation and one residency decision.
    order = {op.op_id: index for index, op in enumerate(ops)}
    # A view aliases its producer's allocation and extends its lifetime through
    # the view's consumers. It does not allocate a second copy of the tensor.
    aliases = {}
    incoming = {edge.dst_op: edge.src_op for edge in edges}
    for op in ops:
        source = incoming.get(op.op_id)
        aliases[op.op_id] = (aliases[source] if op.op_type in {'split_view', 'last_token_view'}
                             else op.op_id)
    last_use = {}
    for edge in edges:
        root = aliases[edge.src_op]
        last_use[root] = max(last_use.get(root, 0), order[edge.dst_op])
    live = {}
    residency = {}
    for index, op in enumerate(ops):
        live = {source: size for source, size in live.items() if last_use[source] >= index}
        root = aliases[op.op_id]
        if root != op.op_id:
            residency[op.op_id] = residency[root]
            continue
        fits = sum(live.values()) + sizes[op.op_id] <= hw.configured_spec.l1_size_bytes
        residency[op.op_id] = ResidencyState.RESIDENT_L1 if fits else ResidencyState.MATERIALIZED_DDR
        if fits and op.op_id in last_use:
            live[op.op_id] = sizes[op.op_id]
    op_by_id = {op.op_id: op for op in ops}
    edges = [replace(edge, residency_state=residency[edge.src_op]) for edge in edges]
    # TRANS has no DDR interface. Materialized tensors are streamed through
    # explicit LDMA staging buffers. Preserve full bytes for traffic accounting.
    staged_edges = []
    for edge in edges:
        source = op_by_id[edge.src_op]
        destination = op_by_id[edge.dst_op]
        if destination.op_type == "packed_swiglu" and source.engine_hint == EngineType.TAE:
            staged_edges.append(replace(edge, residency_state=ResidencyState.FUSED_ONLINE_FIFO))
            continue
        if EngineType.TRANS not in {source.engine_hint, destination.engine_hint}:
            staged_edges.append(edge)
            continue
        if edge.residency_state == ResidencyState.RESIDENT_L1:
            staged_edges.append(edge)
            continue
        # Four ping-pong input/output staging slots share at most half of L1,
        # leaving room for routing indices and the operator's working buffers.
        staged_edges.append(replace(edge, ldma_staging_tile_bytes=min(
            int(edge.logical_bytes), hw.configured_spec.l1_size_bytes // 8)))
    edges = staged_edges
    return WorkloadIR(workload_id='minicpm5', source_id='openbmb/MiniCPM5-15B-A2.5B:official-sample',
                      config_hash=sha256_obj(t), execution_phase=ExecutionPhase.DECODE if past else ExecutionPhase.PREFILL,
                      batch_size=batch, seq_len=sequence, kv_len=past, chunk_size=chunk_size,
                      expected_total_params=sum(t.parameter_groups().values()), operators=tuple(ops),
                      extra_ddr_footprint_bytes=batch * (past + sequence) * t.layers * 2 * kv * 2,
                      edges=tuple(edges), moe_spec=moe, t_out_tokens=batch,
                      notes='Logical graph. n_group=1 eliminated. Grouped weights include the full expert library.')
