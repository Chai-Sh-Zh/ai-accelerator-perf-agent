"""Frozen MiniCPM5 official sample parameter inventory."""
from dataclasses import dataclass

from perf_agent.ir.base import sha256_obj

MINICPM5_SOURCE = "openbmb/MiniCPM5-15B-A2.5B:official-sample"


@dataclass(frozen=True)
class MiniCPM5Topology:
    hidden: int = 2048
    vocab: int = 130560
    layers: int = 28
    experts: int = 160
    top_k: int = 16
    expert_intermediate: int = 512
    dense_intermediate: int = 8192
    query_heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128

    def parameter_groups(self, *, active: bool = False) -> dict[str, int]:
        h = self.hidden
        return {
            "embedding": 0 if active else self.vocab * h,
            "lm_head": self.vocab * h,
            "attention": self.layers * h * self.head_dim * (3 * self.query_heads + 2 * self.kv_heads),
            "dense": 3 * h * self.dense_intermediate,
            "shared": (self.layers - 1) * 3 * h * self.expert_intermediate,
            "routed": (self.layers - 1) * (self.top_k if active else self.experts) * 3 * h * self.expert_intermediate,
            "router": (self.layers - 1) * h * self.experts,
            "norm": (2 * self.layers + 1) * h,
        }

    def weight_bytes(self, *, active: bool = False) -> float:
        return sum(count * (2 if name in {"router", "norm"} else 0.515625)
                   for name, count in self.parameter_groups(active=active).items())

    @property
    def config_hash(self) -> str:
        return sha256_obj(self)


def load_minicpm5_topology() -> MiniCPM5Topology:
    topology = MiniCPM5Topology()
    if sum(topology.parameter_groups().values()) != 15002552320:
        raise ValueError("Total parameter conservation failed")
    if sum(topology.parameter_groups(active=True).values()) != 2504574976:
        raise ValueError("Active parameter conservation failed")
    return topology


def build_linear_workload(*, batch=1, sequence=4096, fusion=False, m_align_slice=None):
    """Construct the executable linear subset with its own parameter scope."""
    from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
    from perf_agent.ir.base import EngineType, ExecutionPhase, QuantFormat
    from perf_agent.ir.workload import MoESpec, OperatorNode, WorkloadIR

    if type(batch) is not int or batch < 1 or type(sequence) is not int or not 1 <= sequence <= 524288:
        raise ValueError("Positive integer batch and sequence within the context window required")
    topology = load_minicpm5_topology()
    if m_align_slice is None:
        m_align_slice = load_hardware_performance_ir().tae_efficiency.m_align_slice
    ops = []
    rows = batch * sequence
    base, remainder = divmod(topology.top_k * rows, topology.experts)
    histogram = tuple(base + (expert < remainder) for expert in range(topology.experts))

    def linear(name, k, n, *, count=rows, quant=QuantFormat.W4A16_G128_SCALE):
        ops.append(OperatorNode(op_id=name, op_type="linear", engine_hint=EngineType.TAE,
                                quant_format=quant, m_tokens=count, k_dim=k, n_dim=n,
                                param_count=k * n))

    for layer in range(28):
        prefix = f"layer_{layer:02d}"
        if fusion:
            linear(f"{prefix}.qkv_gate", 2048, 8704)
        else:
            for name, n in (("q_gate", 8192), ("k", 256), ("v", 256)):
                linear(f"{prefix}.{name}", 2048, n)
        linear(f"{prefix}.o", 4096, 2048)
        if layer == 0:
            linear(f"{prefix}.gate_proj", 2048, 8192)
            linear(f"{prefix}.up_proj", 2048, 8192)
            linear(f"{prefix}.down", 8192, 2048)
        else:
            linear(f"{prefix}.router", 2048, 160, quant=QuantFormat.W16A16)
            # Uniform packed route, with exact total token-expert assignments.
            for expert, count in enumerate(histogram):
                if count:
                    linear(f"{prefix}.expert_{expert}.gate_up", 2048, 1024, count=count)
                    linear(f"{prefix}.expert_{expert}.down", 512, 2048, count=count)
            linear(f"{prefix}.shared_gate_proj", 2048, 512)
            linear(f"{prefix}.shared_up_proj", 2048, 512)
            linear(f"{prefix}.shared_down", 512, 2048)
    linear("lm_head", 2048, 130560, count=batch)
    return WorkloadIR(
        workload_id="minicpm5_linear_backbone", source_id=MINICPM5_SOURCE,
        config_hash=sha256_obj({"topology": topology, "batch": batch, "sequence": sequence, "fusion": fusion}),
        execution_phase=ExecutionPhase.PREFILL, batch_size=batch, seq_len=sequence, kv_len=0,
        chunk_size=sequence, expected_total_params=sum(op.effective_param_count for op in ops),
        operators=tuple(ops), edges=(),
        moe_spec=MoESpec(batch_seq_lens=(sequence,) * batch, expert_tokens_logical=histogram,
                         expert_tokens_exec=histogram, shared_tokens_logical=rows,
                         shared_tokens_exec=rows, m_align_slice=m_align_slice),
        notes="Linear backbone diagnostic scope. Attention and non-linear execution excluded.")
