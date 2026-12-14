"""Deterministic M1b analytical inventory delivery."""
from html import escape
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.model_topology_adapter import load_minicpm5_topology
from perf_agent.engine.moe_attention import decode_sequence, decode_step, prefill_bound
from perf_agent.ir.base import canonical_json, sha256_bytes, sha256_obj


def deliver_minicpm5(output_dir: Path) -> dict[str, object]:
    t = load_minicpm5_topology()
    hw = load_hardware_performance_ir()
    assumptions = {"TRANS": "64 B/c L1 shared R/W", "RVV": "parametric_excluded",
                   "w4a16_g128_block_quant_restriction": False,
                   "eta_l1": [0.75, 0.85, 0.95], "n_outstanding": [8, 16, 32],
                   "moe_capacity_factor": "+inf", "ragged_batching_mode": "packed"}
    result = {
        "result_verdict": "PARTIAL", "run_mode": "scenario",
        "watermark": "SCENARIO_ASSUMED", "coverage_tag": "extrapolated",
        "assumption_overrides": assumptions,
        "prefill": prefill_bound(), "decode": decode_sequence(),
        "batch16_smoke": [decode_step(16, 4097, alpha) for alpha in (1.0, 2.0, 3.5)],
        "unresolved_items": [
            "Full operator prediction pipeline, seven fusion switches and capacity budgets pending",
            "Tier 0 sixteen-case deterministic ablation alignment pending",
        ],
        "recommended_profiling_counters": ["Per-Expert Token Histogram", "TRANS_DISPATCH_CYC",
                                             "DDR_RD_WR_BURST_EFF", "L1_BANK_CONFLICT_CYC"],
    }
    workload = {"model": "openbmb/MiniCPM5-15B-A2.5B", "topology": t,
                "config_hash": t.config_hash, "total_parameters": t.parameter_groups(),
                "active_parameters": t.parameter_groups(active=True),
                "static_weight_bytes": t.weight_bytes(),
                "active_weight_bytes": t.weight_bytes(active=True),
                "batch": 1, "sequence": 4096, "initial_context": 4096, "output_tokens": 128}
    artifacts = {"workload_ir.json": workload, "hardware_performance_ir.json": hw,
                 "mapping_ir.json": {"status": "PENDING", "requested_fusion_masks": ["1111111", "0000000"],
                                     "residency_policy": "resident_l1 with materialized_ddr overflow"},
                 "result_evidence_ir.json": result}
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, payload in artifacts.items():
        content = canonical_json(payload)
        (output_dir / name).write_text(content, encoding="utf-8")
        hashes[name] = sha256_bytes(content.encode())
    summary = ("# MiniCPM5 M1b analytical inventory\n\n"
               "SCENARIO_ASSUMED · PARTIAL · extrapolated\n\n"
               f"Total parameters {sum(t.parameter_groups().values()):,}\n\n"
               f"Active parameters {sum(t.parameter_groups(active=True).values()):,}\n\n"
               f"Static weights {t.weight_bytes():,.0f} bytes\n\n"
               "Full prediction and Tier 0 alignment remain pending.\n")
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>MiniCPM5 analytical inventory</title><body><h1>SCENARIO_ASSUMED · PARTIAL</h1>'
            '<p>Coverage extrapolated</p><details><summary>Analytical results</summary><pre>'
            + escape(canonical_json(result)) + '</pre></details></body></html>')
    for name, content in {"summary.md": summary, "analysis.html": html}.items():
        (output_dir / name).write_text(content, encoding="utf-8")
        hashes[name] = sha256_bytes(content.encode())
    manifest = {"artifact_sha256": hashes, "config_hash": t.config_hash,
                "hw_cfg_commit_sha": hw.hw_cfg_commit_sha, "deterministic_signature": sha256_obj(hashes)}
    (output_dir / "run_manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    return result
