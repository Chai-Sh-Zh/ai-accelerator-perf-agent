"""MiniCPM5 logical operator graph with explicit tensor dependencies."""
from dataclasses import replace

from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.moe_attention import routing_summary
from perf_agent.ir.base import EngineType, ExecutionPhase, QuantFormat, ResidencyState, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.workload import MoESpec, OperatorNode, TensorEdge, WorkloadIR


def build_minicpm5_graph(hw: HardwarePerformanceIR, *, batch: int = 1, sequence: int = 4096,
                         past: int = 0, alpha: float = 1.0) -> WorkloadIR:
    """Describe a prefill or one decode step. Grouped weights count all static experts."""
    if type(batch) is not int or batch < 1 or type(sequence) is not int or sequence < 1:
        raise ValueError('positive integer batch and sequence required')
    if type(past) is not int or past < 0 or past + sequence > 524288 or (past and sequence != 1):
        raise ValueError('expected full prefill or single decode step within the context window')
    t = load_minicpm5_topology()
    rows = batch * sequence
    route = routing_summary(rows, alpha, hw=hw)
    histogram = route['representative_execution_histogram']
    moe = MoESpec(batch_seq_lens=(sequence,) * batch, expert_tokens_logical=histogram,
                  expert_tokens_exec=histogram, shared_tokens_logical=rows, shared_tokens_exec=rows,
                  m_align_slice=hw.tae_efficiency.m_align_slice, skew_alpha=alpha)
    ops, edges = [], []
    sizes = {}
    prefix = ''

    def node(name, kind, width, inputs=(), *, count=rows, k=0, copies=1, params=0,
             engine=EngineType.VAE, quant=QuantFormat.W16A16, elem=2, mode=0):
        oid = prefix + name
        ops.append(OperatorNode(op_id=oid, op_type=kind, engine_hint=engine, quant_format=quant,
                                is_mac_op=k > 0, m_tokens=count, k_dim=k, n_dim=width,
                                vector_elements=0 if k else count * width, param_count=k * width * copies or params,
                                out_bytes_per_elem=elem, vae_operator_mode=mode))
        sizes[oid] = count * width * elem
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
    for layer in range(t.layers):
        prefix = f'layer_{layer:02d}.'
        x = node('input_norm', 'rmsnorm', h, (residual,), params=h)
        qgate = linear('q_gate_proj', h, 2 * q, x)
        query = node('q_view', 'split_view', q, (qgate,))
        gate = node('gate_view', 'split_view', q, (qgate,))
        qr = node('rope_q', 'rope', q, (query,), mode=6)
        kr = node('rope_k', 'rope', kv, (linear('k_proj', h, kv, x),), mode=6)
        value = linear('v_proj', h, kv, x)
        append = node('kv_append', 'kv_append', 2 * kv, (kr, value), engine=EngineType.LDMA0)
        attn = node('attention', 'split_kv_attention' if past else 'causal_flash_attention', q,
                    (qr, append), mode=5)
        gated = node('gated_attention', 'sigmoid_mul', q, (gate, attn))
        out = linear('o_proj', q, h, gated)
        residual = node('attention_residual', 'add', h, (residual, out))
        x = node('ffn_norm', 'rmsnorm', h, (residual,), params=h)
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
            indices = node('router_topk', 'topk_unsorted', t.top_k, (biased,), engine=EngineType.RVV, elem=4)
            weights = node('router_gather', 'gather_unbiased', t.top_k, (scores, indices), elem=4)
            norm = node('router_norm', 'normalize', t.top_k, (weights,), elem=4)
            scales = node('router_scale', 'scale', t.top_k, (norm,), elem=4)
            assignments = rows * t.top_k
            dispatched = node('dispatch', 'dispatch', h, (x, indices), count=assignments, engine=EngineType.TRANS)
            gu = linear('experts_gate_up', h, 2 * intermediate, dispatched, count=assignments, copies=t.experts)
            hidden = node('experts_swiglu', 'packed_swiglu', intermediate, (gu,), count=assignments)
            down = linear('experts_down', intermediate, h, hidden, count=assignments, copies=t.experts)
            gathered = node('scatter_add', 'weighted_scatter_add', h, (down, scales, indices))
            out = node('moe_merge', 'add', h, (out, gathered))
        residual = node('ffn_residual', 'add', h, (residual, out))
    prefix = ''
    norm = node('final_norm', 'rmsnorm', h, (residual,), params=h)
    selected = node('last_token', 'last_token_view', h, (norm,), count=batch)
    linear('lm_head', h, t.vocab, selected, count=batch)
    # A tensor remains live through its last consumer. Reserve the combined live
    # footprint, including each new output, before choosing resident L1 storage.
    # Fan-out edges share one allocation and one residency decision.
    order = {op.op_id: index for index, op in enumerate(ops)}
    last_use = {}
    for edge in edges:
        last_use[edge.src_op] = max(last_use.get(edge.src_op, 0), order[edge.dst_op])
    live = {}
    residency = {}
    for index, op in enumerate(ops):
        live = {source: size for source, size in live.items() if last_use[source] >= index}
        fits = sum(live.values()) + sizes[op.op_id] <= hw.configured_spec.l1_size_bytes
        residency[op.op_id] = ResidencyState.RESIDENT_L1 if fits else ResidencyState.MATERIALIZED_DDR
        if fits and op.op_id in last_use:
            live[op.op_id] = sizes[op.op_id]
    edges = [replace(edge, residency_state=residency[edge.src_op]) for edge in edges]
    return WorkloadIR(workload_id='minicpm5', source_id='openbmb/MiniCPM5-15B-A2.5B:official-sample',
                      config_hash=sha256_obj(t), execution_phase=ExecutionPhase.DECODE if past else ExecutionPhase.PREFILL,
                      batch_size=batch, seq_len=sequence, kv_len=past, chunk_size=sequence,
                      expected_total_params=sum(t.parameter_groups().values()), operators=tuple(ops),
                      edges=tuple(edges), moe_spec=moe, t_out_tokens=batch,
                      notes='Logical graph. n_group=1 eliminated. Grouped weights include the full expert library.')
