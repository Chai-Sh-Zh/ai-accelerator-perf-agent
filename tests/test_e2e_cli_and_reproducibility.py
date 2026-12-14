"""End-to-end CLI smoke tests, SQLite content-addressed cache hits, offline HTML check, and 5x bit-exact reproducibility."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from perf_agent.cli import main as cli_main
from perf_agent.ir.base import sha256_bytes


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


class TestE2ECliAndReproducibility(unittest.TestCase):
    def test_cli_five_consecutive_replays_bit_exact_sha256(self) -> None:
        """D8 / Phase 1A DoD: 5 identical runs produce 100% byte-identical SHA-256 across all artifacts."""
        artifact_names = (
            "workload_ir.json",
            "hardware_performance_ir.json",
            "mapping_ir.json",
            "result_evidence_ir.json",
            "evidence_manifest.json",
            "run_manifest.json",
            "summary.md",
            "analysis.html",
        )
        all_hashes: list[dict[str, str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            store_root = Path(tmp) / "store"
            for i in range(5):
                out_dir = Path(tmp) / f"replay_{i}"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(
                        [
                            "run",
                            "--workload",
                            "q_gate_proj",
                            "--mode",
                            "scenario",
                            "--override",
                            "w4a16_g128_block_quant_restriction=false",
                            "--solver",
                            "physics-strict",
                            "--seq-len",
                            "256",
                            "--quant",
                            "W4A16_G128_SCALE",
                            "--store-root",
                            str(store_root),
                            "--out-dir",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0)
                resp = json.loads(buf.getvalue())
                self.assertEqual(resp["verdict"], "COMPLETE")

                run_hashes = {}
                for fname in artifact_names:
                    fpath = out_dir / fname
                    self.assertTrue(fpath.exists(), f"Missing artifact {fname}")
                    run_hashes[fname] = sha256_bytes(fpath.read_bytes())
                all_hashes.append(run_hashes)

                # Verify HTML is 100% offline self-contained (zero external CDN URLs)
                html_text = (out_dir / "analysis.html").read_text(encoding="utf-8")
                self.assertNotIn("http://", html_text)
                self.assertNotIn("https://", html_text)

            for i in range(1, 5):
                self.assertEqual(all_hashes[0], all_hashes[i], f"Replay {i} drifted from replay 0!")

    def test_cli_two_op_official_partial_and_scenario_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Official mode on TBD VAE -> PARTIAL
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(
                    [
                        "run",
                        "--workload",
                        "two_op_tbd_vae",
                        "--mode",
                        "official",
                        "--seq-len",
                        "128",
                        "--out-dir",
                        str(Path(tmp) / "off"),
                    ]
                )
            self.assertEqual(rc1, 0)
            resp1 = json.loads(buf1.getvalue())
            self.assertEqual(resp1["verdict"], "PARTIAL")
            self.assertFalse(resp1["scenario_watermark"])

            # Scenario mode with override -> COMPLETE + watermark
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(
                    [
                        "run",
                        "--workload",
                        "two_op_tbd_vae",
                        "--mode",
                        "scenario",
                        "--seq-len",
                        "128",
                        "--override",
                        "vae_elem_per_cycle_per_slice=64",
                        "--out-dir",
                        str(Path(tmp) / "scen"),
                    ]
                )
            self.assertEqual(rc2, 0)
            resp2 = json.loads(buf2.getvalue())
            self.assertEqual(resp2["verdict"], "COMPLETE")
            self.assertTrue(resp2["scenario_watermark"])

    def test_cli_v6_compat_and_verify_hw_cfg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "run",
                        "--workload",
                        "q_gate_proj",
                        "--solver",
                        "v6-compat",
                        "--seq-len",
                        "256",
                        "--quant",
                        "W4A16_RAW",
                        "--out-dir",
                        str(Path(tmp) / "v6"),
                    ]
                )
            self.assertEqual(rc, 0)
            resp = json.loads(buf.getvalue())
            self.assertEqual(resp["verdict"], "COMPLETE")
            self.assertAlmostEqual(resp["total_cycles"], 284160.0, places=4)
            self.assertAlmostEqual(resp["eta_eff_pct"], 92.2523, places=3)

        if LIVE_HW_CFG is not None and LIVE_HW_CFG.exists():
            buf_v = io.StringIO()
            with redirect_stdout(buf_v):
                rc_v = cli_main(["verify-hw-cfg", "--hw-cfg-dir", str(LIVE_HW_CFG), "--run-check-sh"])
            self.assertEqual(rc_v, 0)
            ver = json.loads(buf_v.getvalue())
            self.assertTrue(ver["all_snapshot_files_match"])
            self.assertTrue(ver["check_sh"]["passed"])
            self.assertEqual(ver["check_sh"]["tests_run"], 51)

    def test_sqlite_content_addressed_cache_hit(self) -> None:
        from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
        from perf_agent.ir.base import RunMode, SolverMode
        from perf_agent.ir.mapping import MappingIR, OperatorMapping
        from perf_agent.ir.workload import make_q_gate_proj_workload
        from perf_agent.orchestrator.runner import run_perf_analysis

        hw = load_hardware_performance_ir()
        wl = make_q_gate_proj_workload(seq_len=256)
        m = MappingIR(
            mapping_id="cache_test",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj"),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            store_root = Path(tmp) / "store"
            r1 = run_perf_analysis(workload=wl, hw=hw, mapping=m, run_mode=RunMode.OFFICIAL, store_root=store_root)
            r2 = run_perf_analysis(workload=wl, hw=hw, mapping=m, run_mode=RunMode.OFFICIAL, store_root=store_root)
            assert r1.bundle is not None and r2.bundle is not None
            self.assertFalse(r1.bundle.cache_hit)
            self.assertTrue(r2.bundle.cache_hit)
            self.assertEqual(r1.bundle.manifest.deterministic_signature, r2.bundle.manifest.deterministic_signature)


if __name__ == "__main__":
    unittest.main()
