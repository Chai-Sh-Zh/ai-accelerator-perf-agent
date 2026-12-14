"""Tests for hw_cfg C++17 constexpr adapter, snapshot parity, 3-track isolation, and 51-test check.sh."""

from __future__ import annotations

import os
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import (
    HwCfgAdapterError,
    load_hardware_performance_ir,
    parse_hw_cfg_directory,
    run_hw_cfg_baseline_check,
    verify_snapshot_matches_live_repo,
)
from perf_agent.ir.base import (
    HW_CFG_PINNED_COMMIT_SHA,
    CoverageTag,
    DeploymentStatus,
    EvidenceType,
)


def _safe_is_hw_cfg_repo(cand: Path) -> bool:
    try:
        return (
            cand.is_dir()
            and ((cand / ".git").exists() or (cand / "SNAPSHOT_MANIFEST.json").exists())
            and (cand / "hardware_spec.h").exists()
            and (cand / "tools" / "check.sh").exists()
        )
    except OSError:
        return False


def _discover_live_hw_cfg(search_parent: Path | None = None) -> Path | None:
    env_dir = os.environ.get("PERF_AGENT_HW_CFG_DIR")
    if env_dir:
        p = Path(env_dir)
        try:
            return p if p.exists() else None
        except OSError:
            return None
    repo_parent = search_parent if search_parent is not None else Path(__file__).resolve().parents[2]
    try:
        if not repo_parent.is_dir():
            return None
    except OSError:
        return None
    for preferred_name in ("hw_cfg_gerrit_work", "hw_cfg"):
        cand = repo_parent / preferred_name
        if _safe_is_hw_cfg_repo(cand):
            return cand
    try:
        entries = sorted(repo_parent.iterdir())
    except OSError:
        return None
    for cand in entries:
        if _safe_is_hw_cfg_repo(cand):
            return cand
    return None


LIVE_HW_CFG = _discover_live_hw_cfg()


class TestHwCfgAdapter(unittest.TestCase):
    def test_parse_locked_snapshot_exact_values(self) -> None:
        hw = load_hardware_performance_ir()
        self.assertEqual(hw.profile_id, "npu_a1_perform_4slice")
        self.assertEqual(hw.display_name, "NPU-A1-Typical-4Slice")
        self.assertEqual(hw.deployment_status, DeploymentStatus.CONFIRMED)
        self.assertEqual(hw.evidence_type, EvidenceType.SPEC)
        self.assertEqual(hw.hw_cfg_commit_sha, HW_CFG_PINNED_COMMIT_SHA)

        cfg = hw.configured_spec
        self.assertEqual(cfg.hardware_id, 0x0001_0001)
        self.assertEqual(cfg.num_slices, 4)
        self.assertEqual(cfg.l0_size_bytes, 512 * 1024)
        self.assertEqual(cfg.l0_read_bw_bytes, 320)
        self.assertEqual(cfg.l0_write_bw_bytes, 256)
        self.assertEqual(cfg.l0_alignment_size_bytes, 64 * 1024)
        self.assertEqual(cfg.l0_scale_buffer_size_bytes, 32 * 1024)
        self.assertEqual(cfg.l0_scale_wgt_slot_bytes, 16 * 1024)
        self.assertEqual(cfg.l1_size_bytes, 4 * 1024 * 1024)
        self.assertEqual(cfg.l1_bw_bytes, 1024)
        self.assertEqual(cfg.l1_alignment_size_bytes, 64)
        self.assertEqual(cfg.ddr_capacity_gb, 64)
        self.assertEqual(cfg.ddr_bw_bytes, 128)
        self.assertEqual(cfg.ddr_latency_cycles, 1024)
        self.assertEqual(cfg.slice_link_bw_bytes, 128)

        # Online FIFO strictly decoupled from direct link BW
        self.assertEqual(cfg.online_fifo.total_size_bytes, 512)
        self.assertEqual(cfg.online_fifo.slot_bytes, 256)
        self.assertEqual(cfg.online_fifo.slot_num, 2)
        self.assertEqual(cfg.online_fifo.slot_elements, 64)
        self.assertEqual(cfg.online_fifo.element_bits, 32)
        self.assertEqual(cfg.online_fifo.link_bw_bytes_per_cycle, 128)

        # TAE peaks (per slice)
        self.assertEqual(cfg.tae_description_size_bytes, 1236)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w4a4"], 8192)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w4a8"], 8192)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w4a16"], 4096)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w8a8"], 4096)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w8a16"], 2048)
        self.assertEqual(cfg.tae_peak_macs_per_slice["w16a16"], 1024)

        # Effective path caps = min(path_cap, macro_port_cap)
        self.assertEqual(cfg.effective_tae_l0_read_bw, 192)
        self.assertEqual(cfg.effective_mdma_l0_write_bw, 128)

        # Empty C++ placeholders detected
        self.assertTrue(cfg.dve_spec_is_placeholder)
        self.assertTrue(cfg.vae_spec_is_placeholder)

        # HSU broadcast masks & ESU
        self.assertEqual(hw.hsu_spec.broadcast_masks, {"A": 0x0007, "B": 0x0078, "C": 0x0780, "D": 0xF000})
        self.assertEqual(hw.hsu_spec.dve_single_mask, 0x0800)
        self.assertEqual(hw.esu_spec.num_counters, 16)

    def test_three_track_isolation_and_readonly_configured_spec(self) -> None:
        hw = load_hardware_performance_ir()
        self.assertIsNone(hw.measured_effective.calibration_version)
        self.assertEqual(hw.measured_effective.coverage_tag, CoverageTag.REF_ALIGNED_ONLY)
        with self.assertRaises(FrozenInstanceError):
            hw.configured_spec.ddr_bw_bytes = 256  # type: ignore[misc]

    def test_commit_sha_mismatch_blocked_by_gate4(self) -> None:
        with self.assertRaises(HwCfgAdapterError):
            parse_hw_cfg_directory(expected_commit_sha="0000000000000000000000000000000000000000")

    def test_live_hw_cfg_repo_parity_and_51_baseline_checks(self) -> None:
        if LIVE_HW_CFG is None or not LIVE_HW_CFG.exists():
            self.skipTest("Live hw_cfg repo not configured (set PERF_AGENT_HW_CFG_DIR to enable)")
        # 1. Byte-level parity between live repo and locked snapshot
        parity = verify_snapshot_matches_live_repo(LIVE_HW_CFG)
        self.assertTrue(all(parity.values()), f"Snapshot parity mismatch: {parity}")

        # 2. Direct parse of live repo headers matches snapshot IR
        hw_live = load_hardware_performance_ir(hw_cfg_dir=LIVE_HW_CFG)
        hw_snap = load_hardware_performance_ir()
        self.assertEqual(hw_live.configured_spec, hw_snap.configured_spec)
        self.assertEqual(hw_live.theoretical_peak, hw_snap.theoretical_peak)
        self.assertEqual(hw_live.hw_cfg_commit_sha, HW_CFG_PINNED_COMMIT_SHA)

        # 3. Read-only tools/check.sh 51-test baseline verification
        chk = run_hw_cfg_baseline_check(LIVE_HW_CFG)
        self.assertTrue(chk.passed, f"hw_cfg check.sh failed:\n{chk.stdout}\n{chk.stderr}")
        self.assertEqual(chk.tests_run, 51)
        self.assertEqual(chk.skipped, 1)
        self.assertEqual(chk.commit_sha, HW_CFG_PINNED_COMMIT_SHA)


if __name__ == "__main__":
    unittest.main()
