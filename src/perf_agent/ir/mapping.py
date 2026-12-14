"""Mapping / Tiling IR schema (Section 4.3)."""

from __future__ import annotations

from dataclasses import dataclass

from perf_agent.ir.base import (
    EngineType,
    MemorySpace,
    OptimalityLevel,
    SolverMode,
)


@dataclass(frozen=True)
class MemoryAccessDescriptor:
    """Explicit engine-to-memory access declaration validated by Gate 4 LegalityChecker."""

    engine: EngineType
    memory_space: MemorySpace
    direction: str  # "read" | "write" | "rw"
    tensor_role: str = "Wgt"  # "Act" | "Wgt" | "Out" | "Scale" | "PPU"
    broadcast: bool = False
    bwp_en: bool = False
    fanout: int = 1


@dataclass(frozen=True)
class OnlineFifoFusionConfig:
    enabled: bool = False
    upstream_engines: tuple[EngineType, ...] = (EngineType.TAE,)
    microblock_bytes: int = 256
    multi_pass_row_bytes: int = 0


@dataclass(frozen=True)
class SchedulingConfig:
    hsu_broadcast_mask: int | None = None  # e.g. 0x0780 for TAE0..3
    esu_counters_used: int = 4
    concurrent_g2_tae_and_dve: bool = False
    same_core_slice_ops: tuple[str, ...] = ()  # if non-empty, all 4 slices must run identical op


@dataclass(frozen=True)
class OperatorMapping:
    op_id: str
    assigned_engine: EngineType = EngineType.TAE
    l1_tile_n: int = 1024
    l0_tile_n: int = 128
    s_tile: int | None = None  # None -> full S single pass
    k_tile: int | None = None  # None -> full K single pass
    scale_in_l1: bool = False
    l0_alloc_offset_bytes: int = 0
    l0_alloc_size_bytes: int = 512 * 1024  # 64 KiB aligned
    mdma_engine: EngineType = EngineType.MDMA0
    mdma_broadcast: bool = True
    mdma_bwp_en: bool = False
    tiny_mode_enabled: bool = False
    ddr_req_bytes: int | None = None
    ddr_n_outstanding: int | None = None
    overlap_pro_act_wgt: bool = False
    online_fifo_fusion: OnlineFifoFusionConfig = OnlineFifoFusionConfig()
    scheduling: SchedulingConfig = SchedulingConfig()
    explicit_accesses: tuple[MemoryAccessDescriptor, ...] = ()


@dataclass(frozen=True)
class MappingIR:
    mapping_id: str
    solver_mode: SolverMode = SolverMode.PHYSICS_STRICT
    optimality_level: OptimalityLevel = OptimalityLevel.SINGLE_POLICY
    search_space_size: int = 1
    evaluated_candidates: int = 1
    enable_auto_retile: bool = False
    # Diagnostic/reference toggles (production defaults = all physics enabled)
    ideal_overhead_ref: bool = False
    mdma_bw_override: float | None = None  # e.g. 256.0 for v6 ideal-overhead ref comparison
    enable_ddr_latency: bool = True
    enable_l1_efficiency: bool = True
    enable_descriptor_overhead: bool = True
    enable_op_startup_teardown: bool = True
    operator_mappings: tuple[OperatorMapping, ...] = ()
    fusion_mask_7bit: tuple[bool, ...] = (False, False, False, False, False, False, False)

    def mapping_for(self, op_id: str) -> OperatorMapping:
        for om in self.operator_mappings:
            if om.op_id == op_id:
                return om
        return OperatorMapping(op_id=op_id)
