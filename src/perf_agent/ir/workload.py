"""Workload IR schema (Section 4.1)."""

from __future__ import annotations

from dataclasses import dataclass

from perf_agent.ir.base import (
    ColdFetchReason,
    EngineType,
    ExecutionPhase,
    QuantFormat,
    ResidencyState,
)


@dataclass(frozen=True)
class TensorSpec:
    tensor_id: str
    role: str  # "Act" | "Wgt" | "Out" | "KV" | "Scale"
    shape: tuple[int, ...]
    bytes_per_elem: float
    base_address: int = 0  # 64 B aligned by default
    inner_dim_bytes: int | None = None  # defaults to shape[-1] * bytes_per_elem

    @property
    def num_elements(self) -> int:
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    @property
    def logical_bytes(self) -> float:
        return float(self.num_elements) * self.bytes_per_elem

    @property
    def effective_inner_dim_bytes(self) -> float:
        if self.inner_dim_bytes is not None:
            return float(self.inner_dim_bytes)
        if not self.shape:
            return self.bytes_per_elem
        return float(self.shape[-1]) * self.bytes_per_elem


@dataclass(frozen=True)
class TensorEdge:
    edge_id: str
    src_op: str
    dst_op: str
    tensor_id: str
    logical_bytes: float
    residency_state: ResidencyState
    requires_multi_pass_reduction: bool = False
    reduction_row_bytes: int = 0
    ldma_staging_tile_bytes: int = 0


@dataclass(frozen=True)
class MoESpec:
    num_experts: int = 160
    top_k: int = 16
    shared_experts: int = 1
    batch_seq_lens: tuple[int, ...] = (1,)
    expert_tokens_logical: tuple[int, ...] = ()
    expert_tokens_exec: tuple[int, ...] = ()
    dropped_tokens: int = 0
    rerouted_tokens: int = 0
    shared_tokens_logical: int = 0
    shared_tokens_exec: int = 0
    m_align_slice: int = 16
    skew_alpha: float = 1.0
    capacity_factor: float | None = None  # None = infinity
    # Optional capture for MoE layers 1..27. Index 0 contains layer 1.
    layer_histograms: tuple[tuple[int, ...], ...] = ()
    routing_dataset_id: str | None = None
    routing_dataset_sha256: str | None = None
    routing_source: str | None = None
    routing_split: str | None = None

    def execution_histogram(self, op_id: str) -> tuple[int, ...]:
        """Select captured routing for a layer or the representative histogram."""
        prefix = op_id.split(".", 1)[0]
        if self.layer_histograms and prefix.startswith("layer_"):
            try:
                layer = int(prefix.split("_", 1)[1])
            except ValueError:
                layer = 0
            if 1 <= layer <= len(self.layer_histograms):
                return self.layer_histograms[layer - 1]
        return self.expert_tokens_exec


@dataclass(frozen=True)
class OperatorNode:
    op_id: str
    op_type: str  # "linear" | "rmsnorm" | "add" | "silu" | "rope" | "attention" | "transpose" | "router" | "rvv_custom"
    engine_hint: EngineType
    quant_format: QuantFormat = QuantFormat.W4A16_RAW
    is_mac_op: bool = True
    # GEMM / Linear dimensions: [M (=S), K] x [K, N] -> [M, N]
    m_tokens: int = 256
    k_dim: int = 2048
    n_dim: int = 8192
    # Vector / non-MAC elements (for RMSNorm / Add / SiLU / TRANS)
    vector_elements: int = 0
    act_bytes_per_elem: float = 2.0
    out_bytes_per_elem: float = 2.0
    param_count: int | None = None
    cold_fetch_reason: ColdFetchReason = ColdFetchReason.PROLOGUE_COLD_FETCH
    vae_operator_mode: int = 0  # mode=5 is FlashAttention (bypasses ESU)
    base_addr_act: int = 0x0080_0000
    base_addr_wgt: int = 0x0090_0000
    base_addr_out: int = 0x00A0_0000
    inner_dim_bytes_override: int | None = None
    uses_tbd_engine: bool = False
    tbd_item_ids: tuple[str, ...] = ()

    @property
    def effective_param_count(self) -> int:
        if self.param_count is not None:
            return self.param_count
        if self.is_mac_op:
            return self.k_dim * self.n_dim
        return 0

    @property
    def useful_macs(self) -> int:
        if not self.is_mac_op:
            return 0
        return self.m_tokens * self.k_dim * self.n_dim


@dataclass(frozen=True)
class WorkloadIR:
    workload_id: str
    source_id: str
    config_hash: str
    execution_phase: ExecutionPhase
    batch_size: int
    seq_len: int
    kv_len: int
    chunk_size: int | None
    expected_total_params: int
    operators: tuple[OperatorNode, ...]
    edges: tuple[TensorEdge, ...] = ()
    moe_spec: MoESpec | None = None
    ragged_batching_mode: str = "packed"
    t_out_tokens: int | None = None  # B (last token LM head) vs B*S
    extra_ddr_footprint_bytes: int = 0
    notes: str = ""

    def parsed_total_params(self) -> int:
        return sum(op.effective_param_count for op in self.operators)

    def operator_map(self) -> dict[str, OperatorNode]:
        return {op.op_id: op for op in self.operators}


def make_q_gate_proj_workload(
    *,
    seq_len: int = 256,
    k_dim: int = 2048,
    n_dim: int = 8192,
    quant_format: QuantFormat = QuantFormat.W4A16_RAW,
    execution_phase: ExecutionPhase = ExecutionPhase.PREFILL,
    workload_id: str = "minicpm5_q_gate_proj",
) -> WorkloadIR:
    """Create the canonical Phase 1A single-operator q_gate_proj W4A16 linear workload."""
    op = OperatorNode(
        op_id="op_q_gate_proj",
        op_type="linear",
        engine_hint=EngineType.TAE,
        quant_format=quant_format,
        is_mac_op=True,
        m_tokens=seq_len,
        k_dim=k_dim,
        n_dim=n_dim,
        act_bytes_per_elem=quant_format.act_bytes_per_elem,
        out_bytes_per_elem=2.0,
        param_count=k_dim * n_dim,
        cold_fetch_reason=ColdFetchReason.PROLOGUE_COLD_FETCH,
    )
    return WorkloadIR(
        workload_id=workload_id,
        source_id="minicpm5_official_sample_v1",
        config_hash=f"q_gate_proj_S{seq_len}_K{k_dim}_N{n_dim}_{quant_format.value}",
        execution_phase=execution_phase,
        batch_size=1,
        seq_len=seq_len,
        kv_len=0,
        chunk_size=seq_len,
        expected_total_params=k_dim * n_dim,
        operators=(op,),
        edges=(),
        notes="Phase 1A canonical W4A16 Linear (MiniCPM5 q_gate_proj 2048->8192)",
    )


def make_two_op_subgraph_workload(
    *,
    seq_len: int = 256,
    quant_format: QuantFormat = QuantFormat.W4A16_G128_SCALE,
    residency_state: ResidencyState = ResidencyState.RESIDENT_L1,
    include_tbd_vae: bool = False,
) -> WorkloadIR:
    """Create the canonical Phase 1A minimal 2-operator subgraph (q_gate_proj -> o_proj or q_gate_proj -> vae_silu)."""
    op1 = OperatorNode(
        op_id="op_01_q_gate_proj",
        op_type="linear",
        engine_hint=EngineType.TAE,
        quant_format=quant_format,
        is_mac_op=True,
        m_tokens=seq_len,
        k_dim=2048,
        n_dim=4096,
        act_bytes_per_elem=2.0,
        out_bytes_per_elem=2.0,
        param_count=2048 * 4096,
    )
    if include_tbd_vae:
        op2 = OperatorNode(
            op_id="op_02_gate_sigmoid_mul",
            op_type="silu",
            engine_hint=EngineType.VAE,
            quant_format=QuantFormat.W16A16,
            is_mac_op=False,
            m_tokens=seq_len,
            k_dim=4096,
            n_dim=4096,
            vector_elements=seq_len * 4096,
            act_bytes_per_elem=2.0,
            out_bytes_per_elem=2.0,
            param_count=0,
            uses_tbd_engine=True,
            tbd_item_ids=("TBD-VAE-SPEC",),
        )
        expected_params = 2048 * 4096
    else:
        op2 = OperatorNode(
            op_id="op_02_o_proj",
            op_type="linear",
            engine_hint=EngineType.TAE,
            quant_format=quant_format,
            is_mac_op=True,
            m_tokens=seq_len,
            k_dim=4096,
            n_dim=2048,
            act_bytes_per_elem=2.0,
            out_bytes_per_elem=2.0,
            param_count=4096 * 2048,
        )
        expected_params = 2048 * 4096 + 4096 * 2048

    edge = TensorEdge(
        edge_id="edge_01_to_02",
        src_op=op1.op_id,
        dst_op=op2.op_id,
        tensor_id="t_q_out",
        logical_bytes=float(seq_len * 4096 * 2),
        residency_state=residency_state,
    )
    return WorkloadIR(
        workload_id="minicpm5_two_op_subgraph",
        source_id="minicpm5_official_sample_v1",
        config_hash=f"two_op_S{seq_len}_{quant_format.value}_{residency_state.value}_vae{int(include_tbd_vae)}",
        execution_phase=ExecutionPhase.PREFILL,
        batch_size=1,
        seq_len=seq_len,
        kv_len=0,
        chunk_size=seq_len,
        expected_total_params=expected_params,
        operators=(op1, op2),
        edges=(edge,),
        notes="Phase 1A minimal 2-operator subgraph with explicit tensor edge residency_state",
    )
