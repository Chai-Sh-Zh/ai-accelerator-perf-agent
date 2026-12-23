"""Hardware Performance IR schema with 3-track parameter isolation (Section 4.2)."""

from __future__ import annotations

from dataclasses import dataclass, field

from perf_agent.ir.base import (
    CoverageTag,
    DeploymentStatus,
    EvidenceType,
    QuantFormat,
)


@dataclass(frozen=True)
class OnlineFifoSpec:
    """Strictly decouples Online FIFO buffer capacity (512 B = 2x256 B) from direct link BW (128 B/c)."""

    total_size_bytes: int  # 512
    slot_bytes: int  # 256
    slot_num: int  # 2
    slot_elements: int  # 64
    element_bits: int  # 32
    link_bw_bytes_per_cycle: int  # 128

    def __post_init__(self) -> None:
        if self.slot_bytes != self.slot_elements * self.element_bits // 8:
            raise ValueError("Online FIFO slot_bytes inconsistent with slot_elements * element_bits / 8")
        if self.total_size_bytes != self.slot_num * self.slot_bytes:
            raise ValueError("Online FIFO total_size_bytes inconsistent with slot_num * slot_bytes")


@dataclass(frozen=True)
class TaeEfficiencyModel:
    mac_rows: int = 64
    mac_cols: int = 64
    small_dim_threshold: int = 32
    k_align_8bit: int = 64
    m_align_slice: int = 16
    k_split_drain_cycles: int = 49

    def small_dim_efficiency(self, m_per_slice: int, n_tile: int) -> float:
        eff = 1.0
        if 0 < m_per_slice < self.small_dim_threshold:
            eff *= m_per_slice / float(self.small_dim_threshold)
        if 0 < n_tile < self.small_dim_threshold:
            eff *= n_tile / float(self.small_dim_threshold)
        return max(min(eff, 1.0), 1e-6)


@dataclass(frozen=True)
class HsuSpec:
    dispatch_groups: dict[str, tuple[str, ...]]
    broadcast_masks: dict[str, int]  # A=0x0007, B=0x0078, C=0x0780, D=0xF000
    dve_single_mask: int = 0x0800
    engine_id_masks: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class EsuSpec:
    num_counters: int = 16
    counter_bits: int = 16
    vae_bypass_operator_modes: tuple[int, ...] = (5,)


@dataclass(frozen=True)
class TheoreticalPeakTrack:
    """Track 1: Theoretical physical limits exclusively used by strict Lower Bounds."""

    num_slices: int
    clock_ghz: float
    tae_peak_macs_per_slice: dict[str, int]  # keys: w4a4, w4a8, w4a16, w8a8, w8a16, w16a16
    dve_peak_macs_per_cycle: int
    ddr_bw_bytes_per_cycle: float
    l1_bw_bytes_per_cycle: float
    l0_read_bw_bytes_per_slice: float
    l0_write_bw_bytes_per_slice: float
    slice_link_bw_bytes_per_cycle: float
    tae_vae_link_bw_bytes_per_cycle: float

    def core_tae_peak_macs(self, quant: QuantFormat) -> int:
        return self.num_slices * self.tae_peak_macs_per_slice[quant.tae_peak_key]

    def slice_tae_peak_macs(self, quant: QuantFormat) -> int:
        return self.tae_peak_macs_per_slice[quant.tae_peak_key]


@dataclass(frozen=True)
class ConfiguredSpecTrack:
    """Track 2: Read-only hw_cfg SPEC + documented single-engine path caps. Never mutated by calibration."""

    hardware_id: int
    hardware_name: str
    version: tuple[int, int, int]
    num_slices: int
    clock_ghz: float
    # Memory geometry from hw_cfg
    l0_size_bytes: int
    l0_read_bw_bytes: int
    l0_write_bw_bytes: int
    l0_bank_size_bytes: int
    l0_bank_num: int
    l0_alignment_size_bytes: int
    l0_base_addr: tuple[int, ...]
    l0_scale_buffer_size_bytes: int
    l0_scale_buffer_address: int
    l0_scale_act_slot_bytes: int
    l0_scale_wgt_slot_bytes: int
    l1_size_bytes: int
    l1_bw_bytes: int
    l1_bank_size_bytes: int
    l1_bank_num: int
    l1_alignment_size_bytes: int
    l1_base_addr: int
    ddr_capacity_gb: int
    ddr_bw_bytes: int
    ddr_latency_cycles: int
    slice_link_bw_bytes: int
    online_fifo: OnlineFifoSpec
    # TAE spec from hw_cfg
    tae_description_size_bytes: int
    tae_mac_rows: int
    tae_mac_cols: int
    tae_lut_depth: int
    tae_peak_macs_per_slice: dict[str, int]
    # Single-engine path caps (effective = min(path_cap, mem_port_cap))
    tae_l0_read_path_bw_bytes: int
    mdma_l0_write_path_bw_bytes: int
    # Empty placeholders detected in hw_cfg header
    dve_spec_is_placeholder: bool
    vae_spec_is_placeholder: bool
    # Overlay constants from hardware/*.md
    vae_lanes_per_slice: int = 64
    vae_m1_cache_bytes: int = 8192
    dve_peak_macs_per_cycle: int = 512
    mdma_broadcast_engines: tuple[str, ...] = ("MDMA0",)

    @property
    def effective_tae_l0_read_bw(self) -> int:
        return min(self.tae_l0_read_path_bw_bytes, self.l0_read_bw_bytes)

    @property
    def effective_mdma_l0_write_bw(self) -> int:
        return min(self.mdma_l0_write_path_bw_bytes, self.l0_write_bw_bytes)

    @property
    def ddr_capacity_bytes(self) -> int:
        return self.ddr_capacity_gb * (1024**3)


@dataclass(frozen=True)
class MeasuredEffectiveTrack:
    """Track 3: Independent Tier 1/3/4 measured calibration values (empty before independent silicon/RTL data)."""

    calibration_version: str | None = None
    applicable_scope: str = ""
    coverage_tag: CoverageTag = CoverageTag.REF_ALIGNED_ONLY
    eta_l1: float | None = None
    ddr_bw_eff_bytes: float | None = None
    ddr_n_outstanding: int | None = None
    tae_vae_online_fifo_eff_bw: float | None = None
    source_trace_id: str | None = None
    ddr_latency_cycles: float | None = None
    tae_startup_cycles: float | None = None
    dve_startup_cycles: float | None = None
    vae_startup_cycles: float | None = None


@dataclass(frozen=True)
class TierBAssumptions:
    """Named Tier B operational assumptions with mandatory sensitivity intervals."""

    eta_l1_default: float = 0.85
    eta_l1_low: float = 0.75
    eta_l1_high: float = 0.95
    ddr_n_outstanding_default: int = 16
    ddr_n_outstanding_low: int = 8
    ddr_n_outstanding_high: int = 32
    ddr_req_bytes_default: int = 8192
    tae_op_startup_cycles: int = 64
    tae_op_teardown_cycles: int = 32
    tae_k_split_drain_cycles: int = 49


@dataclass(frozen=True)
class HardwarePerformanceIR:
    profile_id: str
    display_name: str
    deployment_status: DeploymentStatus
    evidence_type: EvidenceType
    hw_cfg_commit_sha: str
    hw_cfg_source_path: str
    hw_cfg_files_sha256: dict[str, str]
    theoretical_peak: TheoreticalPeakTrack
    configured_spec: ConfiguredSpecTrack
    measured_effective: MeasuredEffectiveTrack
    tier_b_assumptions: TierBAssumptions
    tae_efficiency: TaeEfficiencyModel
    hsu_spec: HsuSpec
    esu_spec: EsuSpec
    address_map_regions: dict[str, dict[str, int]] = field(default_factory=dict)
    pending_items: tuple[dict[str, object], ...] = ()
    reference_only: bool = False

    @property
    def active_eta_l1(self) -> float:
        if self.measured_effective.eta_l1 is not None:
            return self.measured_effective.eta_l1
        return self.tier_b_assumptions.eta_l1_default

    @property
    def active_ddr_bw_eff(self) -> float:
        if self.measured_effective.ddr_bw_eff_bytes is not None:
            return self.measured_effective.ddr_bw_eff_bytes
        return float(self.configured_spec.ddr_bw_bytes)

    @property
    def active_ddr_n_outstanding(self) -> int:
        if self.measured_effective.ddr_n_outstanding is not None:
            return self.measured_effective.ddr_n_outstanding
        return self.tier_b_assumptions.ddr_n_outstanding_default

    @property
    def active_ddr_latency_cycles(self) -> float:
        measured = self.measured_effective.ddr_latency_cycles
        return measured if measured is not None else float(self.configured_spec.ddr_latency_cycles)

    @property
    def active_online_fifo_bw(self) -> float:
        measured = self.measured_effective.tae_vae_online_fifo_eff_bw
        return measured if measured is not None else float(self.configured_spec.online_fifo.link_bw_bytes_per_cycle)

    @property
    def active_tae_startup_cycles(self) -> float:
        measured = self.measured_effective.tae_startup_cycles
        return measured if measured is not None else float(self.tier_b_assumptions.tae_op_startup_cycles)

    @property
    def active_dve_startup_cycles(self) -> float:
        measured = self.measured_effective.dve_startup_cycles
        # Preserve the original shared MAC startup assumption until DVE is measured separately.
        return measured if measured is not None else float(self.tier_b_assumptions.tae_op_startup_cycles)

    @property
    def active_vae_startup_cycles(self) -> float:
        measured = self.measured_effective.vae_startup_cycles
        return measured if measured is not None else 0.0

    def canonical_identity_payload(self) -> dict[str, object]:
        """Path-invariant canonical hardware identity covering all effective parameters for caching & run_id."""
        return {
            "profile_id": self.profile_id,
            "display_name": self.display_name,
            "deployment_status": self.deployment_status,
            "evidence_type": self.evidence_type,
            "hw_cfg_commit_sha": self.hw_cfg_commit_sha,
            "hw_cfg_files_sha256": self.hw_cfg_files_sha256,
            "theoretical_peak": self.theoretical_peak,
            "configured_spec": self.configured_spec,
            "measured_effective": self.measured_effective,
            "tier_b_assumptions": self.tier_b_assumptions,
            "tae_efficiency": self.tae_efficiency,
            "hsu_spec": self.hsu_spec,
            "esu_spec": self.esu_spec,
            "address_map_regions": self.address_map_regions,
            "pending_items": self.pending_items,
            "reference_only": self.reference_only,
        }
