"""Tier 2 DoD: 20-case Negative Legality Test Suite — 20/20 (100%) must verdict INVALID with diagnostics."""

from __future__ import annotations

import unittest
from dataclasses import replace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.legality import LegalityChecker
from perf_agent.ir.base import (
    EngineType,
    MemorySpace,
    QuantFormat,
    ResultVerdict,
    RunMode,
    SolverMode,
)
from perf_agent.ir.mapping import (
    MappingIR,
    MemoryAccessDescriptor,
    OnlineFifoFusionConfig,
    OperatorMapping,
    SchedulingConfig,
)
from perf_agent.ir.workload import WorkloadIR, make_q_gate_proj_workload
from perf_agent.orchestrator.runner import run_perf_analysis


class TestNegativeLegalitySuite20(unittest.TestCase):
    """20 distinct hardware legality violations; every single one MUST return INVALID + exact diagnostic code."""

    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()
        self.checker = LegalityChecker()

    def _assert_invalid(self, wl: WorkloadIR, mapping: MappingIR, expected_code: str, case_name: str) -> None:
        leg = self.checker.check(wl, self.hw, mapping)
        codes = [d.code for d in leg.diagnostics]
        self.assertFalse(leg.is_legal, f"[{case_name}] unexpectedly marked legal")
        self.assertIn(expected_code, codes, f"[{case_name}] expected {expected_code}, got {codes}")

        # Also verify end-to-end 8-state orchestrator delivers INVALID directly without wasted loops
        out = run_perf_analysis(
            workload=wl,
            hw=self.hw,
            mapping=replace(mapping, enable_auto_retile=False),
            run_mode=RunMode.OFFICIAL,
        )
        self.assertEqual(out.result.result_verdict, ResultVerdict.INVALID, f"[{case_name}] verdict != INVALID")
        self.assertIn(expected_code, [d.code for d in out.result.legality_diagnostics])

    def test_all_20_negative_legality_cases(self) -> None:
        base_wl = make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=8192, quant_format=QuantFormat.W4A16_RAW)
        base_op = base_wl.operators[0]

        def m_of(om: OperatorMapping) -> MappingIR:
            return MappingIR(mapping_id="neg", solver_mode=SolverMode.PHYSICS_STRICT, operator_mappings=(om,))

        cases: list[tuple[str, WorkloadIR, MappingIR, str]] = [
            # 1. N0 > N1
            (
                "01_N0_gt_N1",
                base_wl,
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=128, l0_tile_n=256)),
                "N0_GT_N1",
            ),
            # 2. L1 capacity overflow (> 4 MiB)
            (
                "02_L1_overflow",
                make_q_gate_proj_workload(seq_len=512, k_dim=2048, n_dim=8192),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128)),
                "L1_CAPACITY_OVERFLOW",
            ),
            # 3. L0 capacity overflow (> 512 KiB/slice)
            (
                "03_L0_overflow",
                make_q_gate_proj_workload(seq_len=256, k_dim=2048, n_dim=8192),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=512)),
                "L0_CAPACITY_OVERFLOW",
            ),
            # 4. Scale SRAM WGT slot overflow (> 16 KiB/slice: K=8192, N0=128, g=128 => 32 KiB)
            (
                "04_scale_sram_wgt_overflow",
                make_q_gate_proj_workload(seq_len=64, k_dim=8192, n_dim=2048, quant_format=QuantFormat.W4A16_G128_SCALE),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128)),
                "L0_SCALE_SRAM_WGT_OVERFLOW",
            ),
            # 5. Scale SRAM total overflow (> 32 KiB/slice: NV-16 block quant large K & N0)
            (
                "05_scale_sram_total_overflow",
                make_q_gate_proj_workload(seq_len=64, k_dim=4096, n_dim=2048, quant_format=QuantFormat.W4A16_NV16),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128, mdma_broadcast=False)),
                "L0_SCALE_SRAM_TOTAL_OVERFLOW",
            ),
            # 6. DDR capacity OOM (> 64 GiB)
            (
                "06_ddr_oom",
                replace(base_wl, extra_ddr_footprint_bytes=65 * (1024**3)),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128)),
                "DDR_CAPACITY_OOM",
            ),
            # 7. Tensor base address not 64 B aligned
            (
                "07_base_addr_unaligned_64B",
                replace(base_wl, operators=(replace(base_op, base_addr_act=0x0080_0020),)),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128)),
                "TENSOR_BASE_ALIGN_64B",
            ),
            # 8. Tensor innermost dimension not 64 B aligned
            (
                "08_inner_dim_unaligned_64B",
                replace(base_wl, operators=(replace(base_op, inner_dim_bytes_override=100),)),
                m_of(OperatorMapping(op_id=base_op.op_id, l1_tile_n=1024, l0_tile_n=128)),
                "TENSOR_INNER_DIM_ALIGN_64B",
            ),
            # 9. L0 allocation not 64 KiB aligned
            (
                "09_l0_alloc_unaligned_64K",
                base_wl,
                m_of(OperatorMapping(op_id=base_op.op_id, l0_alloc_offset_bytes=4096)),
                "L0_ALLOC_ALIGN_64K",
            ),
            # 10. Illegal L0 read by non-TAE engine (VAE reading L0)
            (
                "10_l0_illegal_read_vae",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        explicit_accesses=(
                            MemoryAccessDescriptor(engine=EngineType.VAE, memory_space=MemorySpace.L0, direction="read"),
                        ),
                    )
                ),
                "L0_ILLEGAL_PORT_ACCESS",
            ),
            # 11. Illegal L0 write by non-MDMA engine (LDMA0 writing L0)
            (
                "11_l0_illegal_write_ldma",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        explicit_accesses=(
                            MemoryAccessDescriptor(engine=EngineType.LDMA0, memory_space=MemorySpace.L0, direction="write"),
                        ),
                    )
                ),
                "L0_ILLEGAL_PORT_ACCESS",
            ),
            # 12. DVE accessing DDR (must be L1<->L1 only)
            (
                "12_dve_illegal_ddr_access",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        explicit_accesses=(
                            MemoryAccessDescriptor(engine=EngineType.DVE, memory_space=MemorySpace.DDR, direction="read"),
                        ),
                    )
                ),
                "DVE_TRANS_ILLEGAL_MEM_SPACE",
            ),
            # 13. TAE accessing DDR directly (only LDMA0/1, VAE, HSU may access DDR)
            (
                "13_tae_illegal_ddr_access",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        explicit_accesses=(
                            MemoryAccessDescriptor(engine=EngineType.TAE, memory_space=MemorySpace.DDR, direction="read"),
                        ),
                    )
                ),
                "DDR_ILLEGAL_ENGINE_ACCESS",
            ),
            # 14. MDMA1 attempting broadcast (only MDMA0 supports broadcast)
            (
                "14_mdma1_broadcast",
                base_wl,
                m_of(OperatorMapping(op_id=base_op.op_id, mdma_engine=EngineType.MDMA1, mdma_broadcast=True)),
                "MDMA_NON_ZERO_BROADCAST",
            ),
            # 15. MDMA0 broadcast with bwp_en=True
            (
                "15_mdma0_broadcast_with_bwp",
                base_wl,
                m_of(OperatorMapping(op_id=base_op.op_id, mdma_engine=EngineType.MDMA0, mdma_broadcast=True, mdma_bwp_en=True)),
                "MDMA0_BROADCAST_WITH_BWP",
            ),
            # 16. Scale tensor attempting broadcast (Scale/PPU must never broadcast)
            (
                "16_scale_broadcast_forbidden",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        explicit_accesses=(
                            MemoryAccessDescriptor(
                                engine=EngineType.MDMA0,
                                memory_space=MemorySpace.SCALE_SRAM,
                                direction="write",
                                tensor_role="Scale",
                                broadcast=True,
                                fanout=4,
                            ),
                        ),
                    )
                ),
                "SCALE_OR_PPU_BROADCAST",
            ),
            # 17. DVE feeding TAE->Online FIFO->VAEC fusion
            (
                "17_dve_online_fifo_forbidden",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        online_fifo_fusion=OnlineFifoFusionConfig(
                            enabled=True,
                            upstream_engines=(EngineType.DVE,),
                            microblock_bytes=256,
                        ),
                    )
                ),
                "ONLINE_FIFO_NON_TAE_UPSTREAM",
            ),
            # 18. Online FIFO microblock > 512 B or M1 row > 8 KiB
            (
                "18_online_fifo_capacity_exceeded",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        online_fifo_fusion=OnlineFifoFusionConfig(
                            enabled=True,
                            upstream_engines=(EngineType.TAE,),
                            microblock_bytes=1024,
                        ),
                    )
                ),
                "ONLINE_FIFO_CAPACITY_EXCEEDED",
            ),
            # 19. HSU broadcast mask attempting to broadcast DVE (0x0800) or illegal mask
            (
                "19_hsu_dve_broadcast_mask",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        scheduling=SchedulingConfig(hsu_broadcast_mask=0x0800),
                    )
                ),
                "HSU_INVALID_BROADCAST_MASK",
            ),
            # 20. HSU G2 concurrent TAE + DVE violation (also covers ESU/same-core in extra test)
            (
                "20_hsu_g2_concurrent_tae_dve",
                base_wl,
                m_of(
                    OperatorMapping(
                        op_id=base_op.op_id,
                        scheduling=SchedulingConfig(concurrent_g2_tae_and_dve=True),
                    )
                ),
                "HSU_G2_CONCURRENT_TAE_DVE_VIOLATION",
            ),
        ]

        self.assertEqual(len(cases), 20)
        for name, wl, mapping, code in cases:
            with self.subTest(case=name):
                self._assert_invalid(wl, mapping, code, name)

    def test_extra_esu_same_core_and_block_quant_constraints(self) -> None:
        base_wl = make_q_gate_proj_workload(seq_len=64, k_dim=2048, n_dim=2048, quant_format=QuantFormat.W4A16_MX32)
        op_id = base_wl.operators[0].op_id

        # ESU > 16 counters
        self._assert_invalid(
            make_q_gate_proj_workload(seq_len=64),
            MappingIR(
                mapping_id="esu_over",
                operator_mappings=(OperatorMapping(op_id=op_id, scheduling=SchedulingConfig(esu_counters_used=17)),),
            ),
            "ESU_COUNTER_OVERFLOW",
            "extra_esu_overflow",
        )
        # Same-core heterogeneous slice ops
        self._assert_invalid(
            make_q_gate_proj_workload(seq_len=64),
            MappingIR(
                mapping_id="hetero_slices",
                operator_mappings=(
                    OperatorMapping(
                        op_id=op_id,
                        scheduling=SchedulingConfig(same_core_slice_ops=("q_proj", "q_proj", "k_proj", "v_proj")),
                    ),
                ),
            ),
            "SAME_CORE_HETEROGENEOUS_SLICE_OP",
            "extra_same_core_hetero",
        )
        # MX-32 hardware block quant forbids tiny mode / MDMA broadcast
        self._assert_invalid(
            base_wl,
            MappingIR(
                mapping_id="mx32_tiny",
                operator_mappings=(
                    OperatorMapping(op_id=op_id, tiny_mode_enabled=True, mdma_broadcast=False),
                ),
            ),
            "BLOCK_QUANT_RESTRICTED_FEATURE",
            "extra_mx32_tiny",
        )


if __name__ == "__main__":
    unittest.main()
