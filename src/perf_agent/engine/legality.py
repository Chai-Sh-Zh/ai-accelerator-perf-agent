"""Gate 4 hardware legality engine (Delta_legal) and deterministic auto-retiler (Section 4.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from perf_agent.ir.base import (
    ConstraintDiagnostic,
    EngineType,
    MemorySpace,
    QuantFormat,
    ResidencyState,
    RunMode,
)
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.workload import OperatorNode, WorkloadIR


@dataclass(frozen=True)
class BufferFootprint:
    l1_act_bytes: int
    l1_wgt_bytes: int
    l1_scale_bytes: int
    l1_out_bytes: int
    l1_total_bytes: int
    l0_act_bytes: int
    l0_wgt_bytes: int
    l0_total_bytes: int
    scale_sram_wgt_bytes: int
    scale_sram_act_bytes: int
    scale_sram_total_bytes: int
    ddr_total_footprint_bytes: int


@dataclass(frozen=True)
class LegalityResult:
    is_legal: bool
    diagnostics: tuple[ConstraintDiagnostic, ...]
    auto_fixable: bool


def compute_op_buffer_footprint(
    op: OperatorNode,
    om: OperatorMapping,
    hw: HardwarePerformanceIR,
) -> BufferFootprint:
    """Compute exact L1, L0, Scale SRAM, and DDR footprints for a single operator mapping."""
    cfg = hw.configured_spec
    slices = cfg.num_slices
    s_eff = min(op.m_tokens, om.s_tile) if om.s_tile is not None else op.m_tokens
    k_eff = min(op.k_dim, om.k_tile) if om.k_tile is not None else op.k_dim
    n1_eff = min(op.n_dim, om.l1_tile_n)
    n0_eff = min(n1_eff, om.l0_tile_n)

    b_a = op.act_bytes_per_elem
    b_o = op.out_bytes_per_elem

    if not op.is_mac_op:
        # Pure non-MAC operators (VAE / TRANS / RVV) have no GEMM weights and do not allocate L0 / Scale SRAM
        elems = op.vector_elements or (op.m_tokens * op.n_dim)
        tile_elems = elems if om.s_tile is None and om.l1_tile_n >= op.n_dim else min(elems, s_eff * n1_eff)
        l1_act = int(math.ceil(tile_elems * b_a))
        l1_out = int(math.ceil(tile_elems * b_o))
        ddr_act = int(math.ceil(elems * b_a))
        ddr_out = int(math.ceil(elems * b_o))
        return BufferFootprint(
            l1_act_bytes=l1_act,
            l1_wgt_bytes=0,
            l1_scale_bytes=0,
            l1_out_bytes=l1_out,
            l1_total_bytes=l1_act + l1_out,
            l0_act_bytes=0,
            l0_wgt_bytes=0,
            l0_total_bytes=0,
            scale_sram_wgt_bytes=0,
            scale_sram_act_bytes=0,
            scale_sram_total_bytes=0,
            ddr_total_footprint_bytes=ddr_act + ddr_out,
        )

    b_w_raw = op.quant_format.raw_weight_bytes_per_param
    b_scale = op.quant_format.scale_bytes_per_param

    # L1 buffers: Activation single buffer, Weight ping-pong, Output ping-pong, optional Scale ping-pong
    l1_act = int(math.ceil(s_eff * k_eff * b_a))
    l1_wgt = int(math.ceil(2 * k_eff * n1_eff * b_w_raw))
    l1_scale = int(math.ceil(2 * k_eff * n1_eff * b_scale)) if (om.scale_in_l1 and b_scale > 0) else 0
    l1_out = int(math.ceil(2 * s_eff * n1_eff * b_o))
    l1_total = l1_act + l1_wgt + l1_scale + l1_out

    # L0 per-slice buffers: Activation single buffer (per-slice tokens), Weight ping-pong
    per_slice_tokens = math.ceil(s_eff / slices)
    l0_act = int(math.ceil(per_slice_tokens * k_eff * b_a))
    l0_wgt = int(math.ceil(2 * k_eff * n0_eff * b_w_raw))
    l0_total = l0_act + l0_wgt

    # Scale SRAM per slice (32 KiB total = 16 KiB ACT + 16 KiB WGT)
    grp = op.quant_format.scale_group_size
    if grp is not None and b_scale > 0:
        bytes_per_group = round(b_scale * grp)
        num_groups = math.ceil(k_eff / grp)
        scale_wgt_pp = int(2 * num_groups * n0_eff * bytes_per_group)
    else:
        scale_wgt_pp = int(math.ceil(2 * k_eff * n0_eff * b_scale)) if b_scale > 0 else 0
    if op.quant_format.is_hw_block_quant:
        # Hardware native block quant (MX-32 / NV-16) also occupies ACT Scale slot (1 byte per group of 32 or 16)
        act_grp = grp or 32
        scale_act = int(per_slice_tokens * math.ceil(k_eff / act_grp))
    else:
        scale_act = 0
    scale_total = scale_wgt_pp + scale_act

    ddr_act = int(math.ceil(op.m_tokens * op.k_dim * b_a))
    ddr_wgt = int(math.ceil(op.k_dim * op.n_dim * op.quant_format.weight_bytes_per_param))
    ddr_out = int(math.ceil(op.m_tokens * op.n_dim * b_o))
    ddr_total = ddr_act + ddr_wgt + ddr_out

    return BufferFootprint(
        l1_act_bytes=l1_act,
        l1_wgt_bytes=l1_wgt,
        l1_scale_bytes=l1_scale,
        l1_out_bytes=l1_out,
        l1_total_bytes=l1_total,
        l0_act_bytes=l0_act,
        l0_wgt_bytes=l0_wgt,
        l0_total_bytes=l0_total,
        scale_sram_wgt_bytes=scale_wgt_pp,
        scale_sram_act_bytes=scale_act,
        scale_sram_total_bytes=scale_total,
        ddr_total_footprint_bytes=ddr_total,
    )


def is_minicpm5_full_graph(workload: WorkloadIR) -> bool:
    """Recognize full model scope independently of its user-selected name."""
    has_matrix = any(op.is_mac_op for op in workload.operators)
    has_model_structure = any(
        op.op_id.startswith("layer_") and not op.is_mac_op
        and op.op_type not in {"split_view", "last_token_view"}
        for op in workload.operators)
    return len(workload.operators) > 1 and has_matrix and has_model_structure


def minicpm5_graph_errors(workload: WorkloadIR, hw: HardwarePerformanceIR,
                          mask: tuple[bool, ...]) -> list[str]:
    if not is_minicpm5_full_graph(workload):
        return []
    from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph

    try:
        expected = build_minicpm5_graph(
            hw, batch=workload.batch_size, sequence=workload.seq_len, past=workload.kv_len,
            alpha=workload.moe_spec.skew_alpha if workload.moe_spec else 1.0,
            fusion_mask_7bit=mask,
            routing_histograms=workload.moe_spec.layer_histograms or None if workload.moe_spec else None,
            routing_dataset_id=workload.moe_spec.routing_dataset_id if workload.moe_spec else None,
            routing_dataset_sha256=workload.moe_spec.routing_dataset_sha256 if workload.moe_spec else None,
            routing_source=workload.moe_spec.routing_source if workload.moe_spec else None,
            routing_split=workload.moe_spec.routing_split if workload.moe_spec else None)
    except (TypeError, ValueError) as exc:
        return [f"Captured routing violates the MiniCPM5 graph contract: {exc}"]
    errors = []
    for field in ("source_id", "config_hash", "expected_total_params", "operators", "edges", "moe_spec"):
        if getattr(workload, field) != getattr(expected, field):
            errors.append(f"Frozen MiniCPM5 {field} differs from the topology contract")
    return errors


def graph_ddr_footprint_bytes(workload: WorkloadIR) -> float:
    """Peak graph footprint including KV, static weights, scratch and live spills."""
    # A graph's operators reuse the same static weight library and
    # materialize intermediate tensors according to their lifetimes.
    # Summing each operator's hypothetical DDR scratch allocation
    # counts both repeatedly loaded weights and nonconcurrent buffers.
    static_weights = sum(
        math.ceil(op.effective_param_count * op.quant_format.weight_bytes_per_param)
        for op in workload.operators
    )
    peak_operator_scratch = max(
        (math.ceil(op.m_tokens * op.k_dim * op.act_bytes_per_elem)
         + math.ceil(op.m_tokens * op.n_dim * op.out_bytes_per_elem)
         for op in workload.operators),
        default=0,
    )
    # Retain every materialized allocation until its last consumer.
    order = {op.op_id: index for index, op in enumerate(workload.operators)}
    allocations = {}
    for edge in workload.edges:
        if edge.residency_state == ResidencyState.MATERIALIZED_DDR:
            # Subgraph analyses may retain edges from external producers
            # and consumers. Treat their allocation as live at the
            # corresponding subgraph boundary.
            source_index = order.get(edge.src_op, 0)
            destination_index = order.get(edge.dst_op, len(order))
            start, end, size = allocations.get(
                edge.tensor_id, (source_index, destination_index, 0))
            allocations[edge.tensor_id] = (
                min(start, source_index), max(end, destination_index),
                max(size, edge.logical_bytes))
    events = {}
    for start, end, size in allocations.values():
        events[start] = events.get(start, 0) + size
        events[end + 1] = events.get(end + 1, 0) - size
    live_bytes = peak_materialized = 0
    for index in sorted(events):
        live_bytes += events[index]
        peak_materialized = max(peak_materialized, live_bytes)
    return workload.extra_ddr_footprint_bytes + static_weights + peak_operator_scratch + peak_materialized


class LegalityChecker:
    """Mechanically enforces all Gate 4 Delta_legal hardware invariants (Section 4.2)."""

    _DDR_ALLOWED_ENGINES = frozenset({EngineType.LDMA0, EngineType.LDMA1, EngineType.VAE, EngineType.HSU})
    _L1_ONLY_ENGINES = frozenset({EngineType.DVE, EngineType.TRANS})
    _MDMA_ENGINES = frozenset({EngineType.MDMA0, EngineType.MDMA1, EngineType.MDMA2, EngineType.MDMA3})

    def check(
        self,
        workload: WorkloadIR,
        hw: HardwarePerformanceIR,
        mapping: MappingIR,
        *,
        run_mode: RunMode = RunMode.OFFICIAL,
        assumption_overrides: dict[str, object] | None = None,
    ) -> LegalityResult:
        cfg = hw.configured_spec
        diags: list[ConstraintDiagnostic] = []
        for message in minicpm5_graph_errors(workload, hw, mapping.fusion_mask_7bit):
            diags.append(ConstraintDiagnostic(code="MINICPM5_GRAPH_CONTRACT", subsystem="Graph", observed="mismatch", limit="frozen topology",
                                             message=message))
        from perf_agent.engine.conservation import _check_moe_three_stage

        has_moe = any(op.op_type == "grouped_linear" for op in workload.operators)
        if has_moe:
            ok, detail = (_check_moe_three_stage(workload.moe_spec, cfg.num_slices)
                          if workload.moe_spec else (False, "Missing MoE specification"))
            if workload.moe_spec and workload.moe_spec.m_align_slice != hw.tae_efficiency.m_align_slice:
                ok, detail = False, "MoE alignment differs from hardware"
            if not ok:
                diags.append(ConstraintDiagnostic(code="MOE_CONTRACT", subsystem="MoE", observed="invalid", limit="conserved", message=detail))
        for edge in workload.edges:
            if edge.residency_state != ResidencyState.FUSED_ONLINE_FIFO:
                continue
            producer = mapping.mapping_for(edge.src_op)
            consumer = mapping.mapping_for(edge.dst_op)
            if (not producer.online_fifo_fusion.enabled
                    or producer.assigned_engine != EngineType.TAE
                    or consumer.assigned_engine != EngineType.VAE):
                diags.append(ConstraintDiagnostic(code="ONLINE_FIFO_MAPPING", subsystem="Online_FIFO", observed="mismatch", limit="matching endpoints",
                                                 message=f"FIFO mapping disagrees with {edge.edge_id}"))
        for op in workload.operators:
            om = mapping.mapping_for(op.op_id)
            if om.online_fifo_fusion.enabled and not any(
                    e.src_op == op.op_id and e.residency_state == ResidencyState.FUSED_ONLINE_FIFO
                    for e in workload.edges):
                diags.append(ConstraintDiagnostic(code="ONLINE_FIFO_MAPPING", subsystem="Online_FIFO", observed="mismatch", limit="matching endpoints",
                                                 message=f"FIFO output edge missing for {op.op_id}"))
            if op.op_type == "grouped_linear" or op.op_id.endswith((".shared_gate", ".shared_up", ".shared_down")):
                alignment = cfg.num_slices * hw.tae_efficiency.m_align_slice
                if om.s_tile and om.s_tile < op.m_tokens and om.s_tile % alignment:
                    diags.append(ConstraintDiagnostic(code="EXPERT_TILE_ALIGNMENT", subsystem="Tiling", observed=om.s_tile, limit=alignment,
                                                     message="Expert S tile splits hardware rows", op_id=op.op_id))
        total_ddr_bytes = workload.extra_ddr_footprint_bytes
        enforce_w4a16_g128_block_quant = (
            run_mode == RunMode.SCENARIO
            and (assumption_overrides or {}).get("w4a16_g128_block_quant_restriction") is True
        )

        for op in workload.operators:
            om = mapping.mapping_for(op.op_id)

            # 0. Positive tile dimension guards (prevent ZeroDivisionError / negative tile bugs)
            if om.s_tile is not None and om.s_tile <= 0:
                diags.append(
                    ConstraintDiagnostic(
                        code="INVALID_TILE_DIM",
                        subsystem="Tiling",
                        message=f"s_tile ({om.s_tile}) must be strictly positive (> 0).",
                        observed=om.s_tile,
                        limit=">= 1",
                        unit="tokens",
                        op_id=op.op_id,
                        auto_fixable=False,
                        remediation="Set s_tile >= 1 or None.",
                    )
                )
            if om.k_tile is not None and om.k_tile <= 0:
                diags.append(
                    ConstraintDiagnostic(
                        code="INVALID_TILE_DIM",
                        subsystem="Tiling",
                        message=f"k_tile ({om.k_tile}) must be strictly positive (> 0).",
                        observed=om.k_tile,
                        limit=">= 1",
                        unit="channels",
                        op_id=op.op_id,
                        auto_fixable=False,
                        remediation="Set k_tile >= 1 or None.",
                    )
                )

            # 1. N0 <= N1 (and both positive)
            if om.l0_tile_n <= 0 or om.l1_tile_n <= 0 or om.l0_tile_n > om.l1_tile_n:
                diags.append(
                    ConstraintDiagnostic(
                        code="N0_GT_N1",
                        subsystem="Tiling",
                        message=f"L0 tile N0 ({om.l0_tile_n}) must be positive and <= L1 tile N1 ({om.l1_tile_n}).",
                        observed=om.l0_tile_n,
                        limit=om.l1_tile_n,
                        unit="channels",
                        op_id=op.op_id,
                        auto_fixable=False,
                        remediation="Set 1 <= l0_tile_n <= l1_tile_n.",
                    )
                )

            # Compute buffer footprint safely (clamping non-positive tile dims only for footprint inspection)
            safe_om = replace(
                om,
                s_tile=om.s_tile if (om.s_tile is None or om.s_tile > 0) else 1,
                k_tile=om.k_tile if (om.k_tile is None or om.k_tile > 0) else 1,
                l1_tile_n=max(1, om.l1_tile_n),
                l0_tile_n=max(1, min(om.l0_tile_n, max(1, om.l1_tile_n))),
            )
            fp = compute_op_buffer_footprint(op, safe_om, hw)
            total_ddr_bytes += fp.ddr_total_footprint_bytes

            # 2. L1 capacity <= 4 MiB (applies to BOTH MAC and non-MAC operators!)
            if fp.l1_total_bytes > cfg.l1_size_bytes:
                diags.append(
                    ConstraintDiagnostic(
                        code="L1_CAPACITY_OVERFLOW",
                        subsystem="L1_SRAM",
                        message=(
                            f"L1 peak buffer ({fp.l1_total_bytes} B) exceeds capacity ({cfg.l1_size_bytes} B)."
                        ),
                        observed=fp.l1_total_bytes,
                        limit=cfg.l1_size_bytes,
                        unit="bytes",
                        op_id=op.op_id,
                        auto_fixable=True,
                        remediation="Trigger S-tiling, K-tiling, or shrink l1_tile_n.",
                    )
                )

            # 3. L0 per-slice capacity <= 512 KiB
            if op.is_mac_op and fp.l0_total_bytes > cfg.l0_size_bytes:
                diags.append(
                    ConstraintDiagnostic(
                        code="L0_CAPACITY_OVERFLOW",
                        subsystem="L0_SRAM",
                        message=(
                            f"L0 per-slice peak buffer ({fp.l0_total_bytes} B) exceeds capacity ({cfg.l0_size_bytes} B)."
                        ),
                        observed=fp.l0_total_bytes,
                        limit=cfg.l0_size_bytes,
                        unit="bytes",
                        op_id=op.op_id,
                        auto_fixable=True,
                        remediation="Shrink s_tile, k_tile, or l0_tile_n.",
                    )
                )

            # 4 & 5. Scale SRAM per slice (16 KiB WGT slot, 32 KiB total)
            if fp.scale_sram_wgt_bytes > cfg.l0_scale_wgt_slot_bytes:
                diags.append(
                    ConstraintDiagnostic(
                        code="L0_SCALE_SRAM_WGT_OVERFLOW",
                        subsystem="Scale_SRAM",
                        message=(
                            f"Weight Scale SRAM Ping-Pong ({fp.scale_sram_wgt_bytes} B) exceeds per-slice "
                            f"WGT slot limit ({cfg.l0_scale_wgt_slot_bytes} B)."
                        ),
                        observed=fp.scale_sram_wgt_bytes,
                        limit=cfg.l0_scale_wgt_slot_bytes,
                        unit="bytes",
                        op_id=op.op_id,
                        auto_fixable=True,
                        remediation="Enable K-tiling or shrink l0_tile_n (e.g., N0=64).",
                    )
                )
            if fp.scale_sram_total_bytes > cfg.l0_scale_buffer_size_bytes:
                diags.append(
                    ConstraintDiagnostic(
                        code="L0_SCALE_SRAM_TOTAL_OVERFLOW",
                        subsystem="Scale_SRAM",
                        message=(
                            f"Total Scale SRAM ({fp.scale_sram_total_bytes} B) exceeds per-slice "
                            f"capacity ({cfg.l0_scale_buffer_size_bytes} B)."
                        ),
                        observed=fp.scale_sram_total_bytes,
                        limit=cfg.l0_scale_buffer_size_bytes,
                        unit="bytes",
                        op_id=op.op_id,
                        auto_fixable=True,
                        remediation="Shrink k_tile, s_tile, or l0_tile_n to fit 32 KiB Scale SRAM.",
                    )
                )

            # 6. Base address 64 B alignment
            align_64 = cfg.l1_alignment_size_bytes
            for label, addr in (
                ("Act", op.base_addr_act),
                ("Wgt", op.base_addr_wgt),
                ("Out", op.base_addr_out),
            ):
                if addr % align_64 != 0:
                    diags.append(
                        ConstraintDiagnostic(
                            code="TENSOR_BASE_ALIGN_64B",
                            subsystem="Alignment",
                            message=f"{label} base address {hex(addr)} is not {align_64} B aligned.",
                            observed=addr,
                            limit=align_64,
                            unit="bytes",
                            op_id=op.op_id,
                        )
                    )

            # 7. Innermost dimension 64 B alignment (input K*b_a and MAC output N*b_o)
            inner_bytes = (
                op.inner_dim_bytes_override
                if op.inner_dim_bytes_override is not None
                else int(round(op.k_dim * op.act_bytes_per_elem))
            )
            if inner_bytes % align_64 != 0:
                diags.append(
                    ConstraintDiagnostic(
                        code="TENSOR_INNER_DIM_ALIGN_64B",
                        subsystem="Alignment",
                        message=f"Tensor inner dimension ({inner_bytes} B) is not {align_64} B aligned.",
                        observed=inner_bytes,
                        limit=align_64,
                        unit="bytes",
                        op_id=op.op_id,
                    )
                )
            elif op.is_mac_op and op.inner_dim_bytes_override is None:
                out_inner_bytes = int(round(op.n_dim * op.out_bytes_per_elem))
                if out_inner_bytes % align_64 != 0:
                    diags.append(
                        ConstraintDiagnostic(
                            code="TENSOR_INNER_DIM_ALIGN_64B",
                            subsystem="Alignment",
                            message=f"Output tensor inner dimension ({out_inner_bytes} B) is not {align_64} B aligned.",
                            observed=out_inner_bytes,
                            limit=align_64,
                            unit="bytes",
                            op_id=op.op_id,
                        )
                    )

            # Check implicit workload edge DDR residency for L1-only engines (DVE / TRANS)
            if op.engine_hint in self._L1_ONLY_ENGINES:
                staged_edges = [edge for edge in workload.edges
                                if (edge.src_op == op.op_id or edge.dst_op == op.op_id)
                                and edge.residency_state == ResidencyState.MATERIALIZED_DDR]
                staging_bytes = 2 * sum(edge.ldma_staging_tile_bytes for edge in staged_edges)
                if staging_bytes + fp.l1_total_bytes > cfg.l1_size_bytes:
                    diags.append(ConstraintDiagnostic(
                        code='LDMA_STAGING_L1_OVERFLOW', subsystem='L1_SRAM',
                        message='LDMA ping-pong staging and operator buffers exceed L1 capacity.',
                        observed=staging_bytes + fp.l1_total_bytes, limit=cfg.l1_size_bytes,
                        unit='bytes', op_id=op.op_id))
                for edge in workload.edges:
                    if (edge.src_op == op.op_id or edge.dst_op == op.op_id) and edge.residency_state.value == "materialized_ddr":
                        if (op.engine_hint == EngineType.TRANS
                                and 0 < edge.ldma_staging_tile_bytes <= edge.logical_bytes
                                and edge.ldma_staging_tile_bytes % cfg.l1_alignment_size_bytes == 0):
                            continue
                        diags.append(
                            ConstraintDiagnostic(
                                code="DVE_TRANS_ILLEGAL_MEM_SPACE",
                                subsystem="PortMatrix",
                                message=(
                                    f"{op.engine_hint.value} only supports L1<->L1 access; edge {edge.edge_id} "
                                    "declares materialized_ddr residency."
                                ),
                                observed="materialized_ddr",
                                limit="L1",
                                op_id=op.op_id,
                            )
                        )

            # 8. L0 allocation 64 KiB alignment
            l0_align = cfg.l0_alignment_size_bytes
            if om.l0_alloc_offset_bytes % l0_align != 0 or om.l0_alloc_size_bytes % l0_align != 0:
                diags.append(
                    ConstraintDiagnostic(
                        code="L0_ALLOC_ALIGN_64K",
                        subsystem="Alignment",
                        message=(
                            f"L0 allocation (offset={om.l0_alloc_offset_bytes}, size={om.l0_alloc_size_bytes}) "
                            f"is not {l0_align} B (64 KiB) aligned."
                        ),
                        observed=f"offset={om.l0_alloc_offset_bytes},size={om.l0_alloc_size_bytes}",
                        limit=l0_align,
                        unit="bytes",
                        op_id=op.op_id,
                    )
                )

            # 9-12. Explicit port access matrix & MDMA / Scale broadcast rules
            if om.mdma_broadcast and om.mdma_engine != EngineType.MDMA0:
                diags.append(
                    ConstraintDiagnostic(
                        code="MDMA_NON_ZERO_BROADCAST",
                        subsystem="MDMA",
                        message=f"{om.mdma_engine.value} cannot multicast/broadcast; only MDMA0 supports broadcast.",
                        observed=om.mdma_engine.value,
                        limit="MDMA0",
                        op_id=op.op_id,
                    )
                )
            if om.mdma_broadcast and om.mdma_bwp_en:
                diags.append(
                    ConstraintDiagnostic(
                        code="MDMA0_BROADCAST_WITH_BWP",
                        subsystem="MDMA",
                        message="MDMA0 broadcast mode forbids simultaneous bwp_en=True.",
                        observed="broadcast=True,bwp_en=True",
                        limit="mutually exclusive",
                        op_id=op.op_id,
                    )
                )
            treat_as_block_quant = op.quant_format.is_hw_block_quant or (
                op.quant_format == QuantFormat.W4A16_G128_SCALE and enforce_w4a16_g128_block_quant
            )
            if treat_as_block_quant and (
                om.tiny_mode_enabled or om.mdma_bwp_en or om.mdma_broadcast
            ):
                diags.append(
                    ConstraintDiagnostic(
                        code="BLOCK_QUANT_RESTRICTED_FEATURE",
                        subsystem="Quantization",
                        message=(
                            f"Block quantization restriction active for {op.quant_format.value}: forbids "
                            "tinyC/K/PQ and MDMA BWP/broadcast."
                        ),
                        observed=f"tiny={om.tiny_mode_enabled},bwp={om.mdma_bwp_en},bcast={om.mdma_broadcast}",
                        limit="all False",
                        op_id=op.op_id,
                    )
                )

            for acc in om.explicit_accesses:
                if acc.memory_space == MemorySpace.L0:
                    if acc.direction in {"read", "rw"} and acc.engine != EngineType.TAE:
                        diags.append(
                            ConstraintDiagnostic(
                                code="L0_ILLEGAL_PORT_ACCESS",
                                subsystem="PortMatrix",
                                message=f"Illegal L0 read by {acc.engine.value}; only TAE may read L0.",
                                observed=f"{acc.engine.value}:{acc.direction}",
                                limit="TAE:read, MDMA:write",
                                op_id=op.op_id,
                            )
                        )
                    if acc.direction in {"write", "rw"} and acc.engine not in self._MDMA_ENGINES:
                        diags.append(
                            ConstraintDiagnostic(
                                code="L0_ILLEGAL_PORT_ACCESS",
                                subsystem="PortMatrix",
                                message=f"Illegal L0 write by {acc.engine.value}; only MDMA may write L0.",
                                observed=f"{acc.engine.value}:{acc.direction}",
                                limit="TAE:read, MDMA:write",
                                op_id=op.op_id,
                            )
                        )
                if acc.engine in self._L1_ONLY_ENGINES and acc.memory_space != MemorySpace.L1:
                    diags.append(
                        ConstraintDiagnostic(
                            code="DVE_TRANS_ILLEGAL_MEM_SPACE",
                            subsystem="PortMatrix",
                            message=f"{acc.engine.value} only supports L1<->L1 access; illegal access to {acc.memory_space.value}.",
                            observed=acc.memory_space.value,
                            limit="L1",
                            op_id=op.op_id,
                        )
                    )
                if acc.memory_space == MemorySpace.DDR and acc.engine not in self._DDR_ALLOWED_ENGINES:
                    diags.append(
                        ConstraintDiagnostic(
                            code="DDR_ILLEGAL_ENGINE_ACCESS",
                            subsystem="PortMatrix",
                            message=f"{acc.engine.value} cannot access DDR directly; only LDMA0/1, VAE, HSU may access DDR.",
                            observed=acc.engine.value,
                            limit="LDMA0,LDMA1,VAE,HSU",
                            op_id=op.op_id,
                        )
                    )
                if acc.tensor_role in {"Scale", "PPU"} and (acc.broadcast or acc.fanout > 1):
                    diags.append(
                        ConstraintDiagnostic(
                            code="SCALE_OR_PPU_BROADCAST",
                            subsystem="MDMA",
                            message=f"{acc.tensor_role} tensor must never broadcast (fanout must be 1).",
                            observed=f"broadcast={acc.broadcast},fanout={acc.fanout}",
                            limit="broadcast=False,fanout=1",
                            op_id=op.op_id,
                        )
                    )
                if acc.engine in {EngineType.MDMA1, EngineType.MDMA2, EngineType.MDMA3} and acc.broadcast:
                    diags.append(
                        ConstraintDiagnostic(
                            code="MDMA_NON_ZERO_BROADCAST",
                            subsystem="MDMA",
                            message=f"{acc.engine.value} cannot broadcast; only MDMA0 supports broadcast.",
                            observed=acc.engine.value,
                            limit="MDMA0",
                            op_id=op.op_id,
                        )
                    )
                if acc.engine == EngineType.MDMA0 and acc.broadcast and acc.bwp_en:
                    diags.append(
                        ConstraintDiagnostic(
                            code="MDMA0_BROADCAST_WITH_BWP",
                            subsystem="MDMA",
                            message="MDMA0 broadcast forbids bwp_en=True.",
                            observed="broadcast=True,bwp_en=True",
                            limit="mutually exclusive",
                            op_id=op.op_id,
                        )
                    )

            # 13-15. Online FIFO fusion rules
            fifo_cfg = om.online_fifo_fusion
            if fifo_cfg.enabled:
                if not fifo_cfg.upstream_engines or any(e != EngineType.TAE for e in fifo_cfg.upstream_engines):
                    diags.append(
                        ConstraintDiagnostic(
                            code="ONLINE_FIFO_NON_TAE_UPSTREAM",
                            subsystem="Online_FIFO",
                            message=(
                                "TAE->Online FIFO->VAEC fusion only allows same-slice TAE upstream "
                                f"(forbidden: {[e.value for e in fifo_cfg.upstream_engines]})."
                            ),
                            observed=",".join(e.value for e in fifo_cfg.upstream_engines),
                            limit="TAE_ONLY",
                            op_id=op.op_id,
                        )
                    )
                if fifo_cfg.microblock_bytes > cfg.online_fifo.total_size_bytes:
                    diags.append(
                        ConstraintDiagnostic(
                            code="ONLINE_FIFO_CAPACITY_EXCEEDED",
                            subsystem="Online_FIFO",
                            message=(
                                f"Online FIFO microblock ({fifo_cfg.microblock_bytes} B) exceeds "
                                f"total FIFO capacity ({cfg.online_fifo.total_size_bytes} B)."
                            ),
                            observed=fifo_cfg.microblock_bytes,
                            limit=cfg.online_fifo.total_size_bytes,
                            unit="bytes",
                            op_id=op.op_id,
                        )
                    )
                if fifo_cfg.multi_pass_row_bytes > cfg.vae_m1_cache_bytes:
                    diags.append(
                        ConstraintDiagnostic(
                            code="ONLINE_FIFO_M1_ROW_OVERFLOW",
                            subsystem="Online_FIFO",
                            message=(
                                f"Multi-pass row reduction size ({fifo_cfg.multi_pass_row_bytes} B) exceeds "
                                f"VAEC M1 cache ({cfg.vae_m1_cache_bytes} B)."
                            ),
                            observed=fifo_cfg.multi_pass_row_bytes,
                            limit=cfg.vae_m1_cache_bytes,
                            unit="bytes",
                            op_id=op.op_id,
                        )
                    )

            # 16-19. HSU / ESU / Same-core slice scheduling rules
            sched = om.scheduling
            if sched.hsu_broadcast_mask is not None:
                legal_masks = set(hw.hsu_spec.broadcast_masks.values())
                if sched.hsu_broadcast_mask == hw.hsu_spec.dve_single_mask or sched.hsu_broadcast_mask not in legal_masks:
                    diags.append(
                        ConstraintDiagnostic(
                            code="HSU_INVALID_BROADCAST_MASK",
                            subsystem="HSU",
                            message=(
                                f"HSU broadcast mask {hex(sched.hsu_broadcast_mask)} is illegal "
                                f"(legal groups: {[hex(m) for m in sorted(legal_masks)]}; DVE 0x800 cannot broadcast)."
                            ),
                            observed=hex(sched.hsu_broadcast_mask),
                            limit="0x0007,0x0078,0x0780,0xF000",
                            op_id=op.op_id,
                        )
                    )
            if sched.concurrent_g2_tae_and_dve:
                diags.append(
                    ConstraintDiagnostic(
                        code="HSU_G2_CONCURRENT_TAE_DVE_VIOLATION",
                        subsystem="HSU",
                        message="HSU dispatch group G2={TAE0..3, DVE} enforces strict FIFO head-of-line serialization; concurrent TAE+DVE dispatch is illegal.",
                        observed="concurrent_g2_tae_and_dve=True",
                        limit="False",
                        op_id=op.op_id,
                    )
                )
            esu_bypassed = (
                op.engine_hint == EngineType.VAE
                and op.vae_operator_mode in hw.esu_spec.vae_bypass_operator_modes
            )
            if not esu_bypassed and sched.esu_counters_used > hw.esu_spec.num_counters:
                diags.append(
                    ConstraintDiagnostic(
                        code="ESU_COUNTER_OVERFLOW",
                        subsystem="ESU",
                        message=(
                            f"ESU counters used ({sched.esu_counters_used}) exceeds hardware limit "
                            f"({hw.esu_spec.num_counters})."
                        ),
                        observed=sched.esu_counters_used,
                        limit=hw.esu_spec.num_counters,
                        op_id=op.op_id,
                    )
                )
            if sched.same_core_slice_ops and len(set(sched.same_core_slice_ops)) > 1:
                diags.append(
                    ConstraintDiagnostic(
                        code="SAME_CORE_HETEROGENEOUS_SLICE_OP",
                        subsystem="CoreTopology",
                        message=(
                            f"All {cfg.num_slices} slices in a Core must execute the same operator; "
                            f"got heterogeneous slice ops {sched.same_core_slice_ops}."
                        ),
                        observed=",".join(sched.same_core_slice_ops),
                        limit="uniform op across 4 slices",
                        op_id=op.op_id,
                    )
                )

        if workload.edges:
            total_ddr_bytes = graph_ddr_footprint_bytes(workload)

        # 20. Global DDR capacity OOM check (64 GB)
        if total_ddr_bytes > cfg.ddr_capacity_bytes:
            diags.append(
                ConstraintDiagnostic(
                    code="DDR_CAPACITY_OOM",
                    subsystem="DDR",
                    message=(
                        f"Total DDR footprint ({total_ddr_bytes} B) exceeds hardware DDR capacity "
                        f"({cfg.ddr_capacity_bytes} B = {cfg.ddr_capacity_gb} GiB)."
                    ),
                    observed=total_ddr_bytes,
                    limit=cfg.ddr_capacity_bytes,
                    unit="bytes",
                )
            )

        auto_fixable = bool(diags) and all(d.auto_fixable for d in diags)
        return LegalityResult(
            is_legal=len(diags) == 0,
            diagnostics=tuple(diags),
            auto_fixable=auto_fixable,
        )


def auto_retile_mapping(
    workload: WorkloadIR,
    hw: HardwarePerformanceIR,
    mapping: MappingIR,
) -> tuple[MappingIR, list[str]]:
    """Deterministically shrink S-tile, K-tile, or N1/N0 to resolve L1/L0/Scale SRAM overflow."""
    cfg = hw.configured_spec
    new_op_mappings: list[OperatorMapping] = []
    actions: list[str] = []

    for op in workload.operators:
        om = mapping.mapping_for(op.op_id)
        if not op.is_mac_op:
            # Non-MAC L1 overflow auto-retiling via s_tile / l1_tile_n shrink
            s_tile = om.s_tile if om.s_tile is not None else op.m_tokens
            n1 = om.l1_tile_n
            staging_bytes = 2 * sum(
                edge.ldma_staging_tile_bytes for edge in workload.edges
                if edge.src_op == op.op_id or edge.dst_op == op.op_id
            )
            for _ in range(16):
                cand = replace(om, s_tile=s_tile, l1_tile_n=n1)
                fp = compute_op_buffer_footprint(op, cand, hw)
                if fp.l1_total_bytes + staging_bytes <= cfg.l1_size_bytes:
                    break
                if s_tile > cfg.num_slices:
                    s_tile = max(cfg.num_slices, s_tile // 2)
                    actions.append(f"{op.op_id}: s_tile -> {s_tile} (non-MAC L1 fit)")
                elif n1 > 64:
                    n1 = max(64, n1 // 2)
                    actions.append(f"{op.op_id}: l1_tile_n -> {n1} (non-MAC L1 fit)")
                else:
                    break
            new_op_mappings.append(replace(om, s_tile=s_tile, l1_tile_n=n1))
            continue

        s_tile = om.s_tile if om.s_tile is not None else op.m_tokens
        k_tile = om.k_tile if om.k_tile is not None else op.k_dim
        n1 = om.l1_tile_n
        n0 = om.l0_tile_n

        # Step 1: Fix Scale SRAM WGT overflow via K-tiling or shrinking N0
        for _ in range(16):
            cand = replace(om, s_tile=s_tile, k_tile=k_tile, l1_tile_n=n1, l0_tile_n=n0)
            fp = compute_op_buffer_footprint(op, cand, hw)
            if (
                fp.scale_sram_wgt_bytes <= cfg.l0_scale_wgt_slot_bytes
                and fp.scale_sram_total_bytes <= cfg.l0_scale_buffer_size_bytes
            ):
                break
            if k_tile > 512 and k_tile % 2 == 0:
                k_tile //= 2
                actions.append(f"{op.op_id}: k_tile -> {k_tile} (Scale SRAM fit)")
            elif n0 > 32 and n0 % 2 == 0:
                n0 //= 2
                actions.append(f"{op.op_id}: l0_tile_n -> {n0} (Scale SRAM fit)")
            elif s_tile > cfg.num_slices:
                s_tile = max(cfg.num_slices, s_tile // 2)
                actions.append(f"{op.op_id}: s_tile -> {s_tile} (Scale SRAM ACT fit)")
            else:
                break

        # Step 2: Fix L0 overflow via s_tile / n0 / k_tile shrink
        for _ in range(16):
            cand = replace(om, s_tile=s_tile, k_tile=k_tile, l1_tile_n=n1, l0_tile_n=n0)
            fp = compute_op_buffer_footprint(op, cand, hw)
            if fp.l0_total_bytes <= cfg.l0_size_bytes:
                break
            if s_tile > 64:
                s_tile = max(cfg.num_slices, (s_tile // 2 // cfg.num_slices) * cfg.num_slices)
                actions.append(f"{op.op_id}: s_tile -> {s_tile} (L0 fit)")
            elif n0 > 32 and n0 % 2 == 0:
                n0 //= 2
                actions.append(f"{op.op_id}: l0_tile_n -> {n0} (L0 fit)")
            elif k_tile > 512 and k_tile % 2 == 0:
                k_tile //= 2
                actions.append(f"{op.op_id}: k_tile -> {k_tile} (L0 fit)")
            else:
                break

        # Step 3: Fix L1 overflow via s_tile / n1 / k_tile shrink
        for _ in range(16):
            cand = replace(om, s_tile=s_tile, k_tile=k_tile, l1_tile_n=n1, l0_tile_n=n0)
            fp = compute_op_buffer_footprint(op, cand, hw)
            if fp.l1_total_bytes <= cfg.l1_size_bytes:
                break
            if s_tile > 64:
                new_s = max(cfg.num_slices, (s_tile - cfg.num_slices))
                if fp.l1_total_bytes > cfg.l1_size_bytes * 1.2:
                    new_s = max(cfg.num_slices, (s_tile // 2 // cfg.num_slices) * cfg.num_slices)
                s_tile = new_s
                actions.append(f"{op.op_id}: s_tile -> {s_tile} (L1 fit)")
            elif n1 > n0 and n1 % 2 == 0:
                n1 = max(n0, n1 // 2)
                actions.append(f"{op.op_id}: l1_tile_n -> {n1} (L1 fit)")
            elif k_tile > 512 and k_tile % 2 == 0:
                k_tile //= 2
                actions.append(f"{op.op_id}: k_tile -> {k_tile} (L1 fit)")
            else:
                break

        new_op_mappings.append(replace(om, s_tile=s_tile, k_tile=k_tile, l1_tile_n=n1, l0_tile_n=n0))

    return replace(mapping, operator_mappings=tuple(new_op_mappings)), actions
