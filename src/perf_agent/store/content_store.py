"""Content-addressed local store backed by SQLite + byte-deterministic RunManifest delivery (Section 3.4 & 7.2)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from perf_agent.ir.base import canonical_json, sha256_bytes, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.result_evidence import ResultEvidenceIR, RunManifest
from perf_agent.ir.workload import WorkloadIR


@dataclass(frozen=True)
class DeliveryBundle:
    run_dir: Path
    manifest: RunManifest
    artifact_paths: dict[str, Path]
    cache_hit: bool


class ContentAddressedStore:
    """SQLite-indexed content-addressed artifact ledger ensuring bit-exact reproducibility."""

    SCHEMA_VERSION = "1.0.0"

    def __init__(self, store_root: Path) -> None:
        self.store_root = Path(store_root)
        self.store_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_root / "perf_agent_index.sqlite3"
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    cache_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    run_mode TEXT NOT NULL,
                    solver_mode TEXT NOT NULL,
                    hw_profile_id TEXT NOT NULL,
                    hw_cfg_commit_sha TEXT NOT NULL,
                    workload_id TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    run_dir TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def compute_cache_key(
        self,
        *,
        workload: WorkloadIR | None,
        hw: HardwarePerformanceIR | None,
        mapping: MappingIR,
        run_mode: str,
        assumption_overrides: dict[str, object],
    ) -> str:
        return sha256_obj(
            {
                "schema_version": self.SCHEMA_VERSION,
                "workload": workload,
                "hw_profile_id": hw.profile_id if hw is not None else None,
                "hw_cfg_commit_sha": hw.hw_cfg_commit_sha if hw is not None else None,
                "hw_cfg_files_sha256": hw.hw_cfg_files_sha256 if hw is not None else {},
                "calibration_version": hw.measured_effective.calibration_version if hw is not None else None,
                "mapping": mapping,
                "run_mode": run_mode,
                "assumption_overrides": assumption_overrides,
            }
        )

    def lookup_cached_run(self, cache_key: str) -> dict[str, str] | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT run_id, verdict, manifest_sha256, run_dir FROM runs WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": str(row[0]),
            "verdict": str(row[1]),
            "manifest_sha256": str(row[2]),
            "run_dir": str(row[3]),
        }

    def persist_delivery_bundle(
        self,
        *,
        cache_key: str,
        workload: WorkloadIR | None,
        hw: HardwarePerformanceIR | None,
        mapping: MappingIR,
        result: ResultEvidenceIR,
        summary_md: str,
        analysis_html: str,
        missing_params_log: tuple[dict[str, object], ...],
        replay_command: str,
        output_dir: Path | None = None,
    ) -> DeliveryBundle:
        """Write all 4 IR JSONs, evidence_manifest.json, summary.md, analysis.html, and run_manifest.json."""
        existing = self.lookup_cached_run(cache_key)
        run_dir = Path(output_dir) if output_dir is not None else (self.store_root / "runs" / result.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        hw_profile_id = hw.profile_id if hw is not None else "missing_hardware"
        hw_commit_sha = hw.hw_cfg_commit_sha if hw is not None else "missing"
        hw_files_sha = dict(hw.hw_cfg_files_sha256) if hw is not None else {}
        cal_ver = hw.measured_effective.calibration_version if hw is not None else None
        wl_id = workload.workload_id if workload is not None else "missing_workload"
        wl_source_id = workload.source_id if workload is not None else "missing"
        wl_config_hash = workload.config_hash if workload is not None else "missing"

        evidence_manifest = {
            "run_id": result.run_id,
            "hw_cfg_commit_sha": hw_commit_sha,
            "evidence_count": len(result.evidence_records),
            "records": result.evidence_records,
        }

        payloads: dict[str, bytes] = {
            "workload_ir.json": canonical_json(workload if workload is not None else {"missing": True}).encode("utf-8"),
            "hardware_performance_ir.json": canonical_json(hw if hw is not None else {"missing": True}).encode("utf-8"),
            "mapping_ir.json": canonical_json(mapping).encode("utf-8"),
            "result_evidence_ir.json": canonical_json(result).encode("utf-8"),
            "evidence_manifest.json": canonical_json(evidence_manifest).encode("utf-8"),
            "summary.md": summary_md.encode("utf-8"),
            "analysis.html": analysis_html.encode("utf-8"),
        }

        artifact_paths: dict[str, Path] = {}
        artifact_sha256: dict[str, str] = {}
        for fname, raw in sorted(payloads.items()):
            fpath = run_dir / fname
            fpath.write_bytes(raw)
            artifact_paths[fname] = fpath
            artifact_sha256[fname] = sha256_bytes(raw)

        cov_dist: dict[str, int] = {}
        for op in result.operator_results:
            tag = op.coverage_tag.value
            cov_dist[tag] = cov_dist.get(tag, 0) + 1
        if not cov_dist:
            cov_dist[result.coverage_tag.value] = 1

        det_sig = sha256_obj(
            {
                "cache_key": cache_key,
                "artifact_sha256": artifact_sha256,
            }
        )

        manifest = RunManifest(
            run_id=result.run_id,
            schema_version=self.SCHEMA_VERSION,
            run_mode=result.run_mode,
            solver_mode=result.solver_mode,
            result_verdict=result.result_verdict,
            scenario_watermark=result.scenario_watermark,
            hw_profile_id=hw_profile_id,
            hw_cfg_commit_sha=hw_commit_sha,
            hw_cfg_files_sha256=hw_files_sha,
            calibration_version=cal_ver,
            workload_source_id=wl_source_id,
            workload_config_hash=wl_config_hash,
            missing_params_log=missing_params_log,
            coverage_tag_distribution=cov_dist,
            artifact_sha256=artifact_sha256,
            deterministic_signature=det_sig,
            replay_command=replay_command,
        )
        manifest_bytes = canonical_json(manifest).encode("utf-8")
        manifest_path = run_dir / "run_manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        artifact_paths["run_manifest.json"] = manifest_path
        manifest_sha = sha256_bytes(manifest_bytes)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    cache_key, run_id, verdict, run_mode, solver_mode,
                    hw_profile_id, hw_cfg_commit_sha, workload_id, manifest_sha256, run_dir
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    result.run_id,
                    result.result_verdict.value,
                    result.run_mode.value,
                    result.solver_mode.value,
                    hw_profile_id,
                    hw_commit_sha,
                    wl_id,
                    manifest_sha,
                    str(run_dir),
                ),
            )
            conn.commit()

        return DeliveryBundle(
            run_dir=run_dir,
            manifest=manifest,
            artifact_paths=artifact_paths,
            cache_hit=existing is not None,
        )
