"""Deterministic M1b analytical inventory delivery."""
from html import escape
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.adapters.model_topology_adapter import build_linear_workload, load_minicpm5_topology
from perf_agent.engine.legality import auto_retile_mapping
from perf_agent.engine.moe_attention import decode_sequence, decode_step, prefill_bound
from perf_agent.ir.base import ResultVerdict, RunMode, canonical_json, sha256_bytes, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.orchestrator.runner import run_perf_analysis


def deliver_minicpm5(output_dir: Path, *, reference_dir: Path | None = None,
                     include_linear_diagnostics: bool = False) -> dict[str, object]:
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
        "prefill": prefill_bound(hw=hw), "decode": decode_sequence(hw=hw),
        "batch16_smoke": [decode_step(16, 4097, alpha, hw=hw) for alpha in (1.0, 2.0, 3.5)],
        "unresolved_items": [
            "Full operator prediction pipeline, seven fusion switches and capacity budgets pending",
            "Tier 0 sixteen-case deterministic ablation alignment pending",
        ],
        "recommended_profiling_counters": ["Per-Expert Token Histogram", "TRANS_DISPATCH_CYC",
                                             "DDR_RD_WR_BURST_EFF", "L1_BANK_CONFLICT_CYC"],
    }
    if reference_dir is not None:
        from perf_agent.audit_harness.arch_model_diff_harness import verify_reference

        result["tier0_reference"] = verify_reference(reference_dir)
    if include_linear_diagnostics:
        result["linear_diagnostics"] = deliver_linear_diagnostics(output_dir / "linear_diagnostics", hw=hw)
    result["prediction_runs"] = deliver_graph_predictions(output_dir / "predictions", hw=hw)
    workload = {"model": "openbmb/MiniCPM5-15B-A2.5B", "topology": t,
                "config_hash": t.config_hash, "total_parameters": t.parameter_groups(),
                "active_parameters": t.parameter_groups(active=True),
                "static_weight_bytes": t.weight_bytes(),
                "active_weight_bytes": t.weight_bytes(active=True),
                "batch": 1, "sequence": 4096, "initial_context": 4096, "output_tokens": 128}
    artifacts = {"workload_ir.json": build_minicpm5_graph(hw),
                 "workload_inventory.json": workload, "hardware_inventory.json": hw,
                 "mapping_inventory.json": {"status": "PENDING", "requested_fusion_masks": ["1111111", "0000000"],
                                     "residency_policy": "resident_l1 with materialized_ddr overflow"},
                 "analytical_inventory.json": result}
    for alpha in (1.0, 2.0, 3.5):
        artifacts[f"batch16_alpha_{alpha:g}_workload_ir.json"] = build_minicpm5_graph(
            hw, batch=16, sequence=1, past=4096, alpha=alpha)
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
    artifact_directories = [output_dir / "predictions"]
    if include_linear_diagnostics:
        artifact_directories.append(output_dir / "linear_diagnostics")
    for directory in artifact_directories:
        for artifact in sorted(directory.rglob("*")):
            if artifact.is_file() and artifact.suffix in {".json", ".html", ".md"}:
                hashes[artifact.relative_to(output_dir).as_posix()] = sha256_bytes(artifact.read_bytes())
    manifest = {"artifact_sha256": hashes, "config_hash": t.config_hash,
                "hw_cfg_commit_sha": hw.hw_cfg_commit_sha, "deterministic_signature": sha256_obj(hashes)}
    (output_dir / "inventory_manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    return result


def deliver_graph_predictions(output_dir: Path, *, hw: HardwarePerformanceIR) -> list[dict[str, object]]:
    """Deliver typed full-graph runs through the normal state machine and store."""
    reports = []
    cases = [("prefill", 1, 4096, 0, 1.0), ("decode_first", 1, 1, 4096, 1.0)]
    cases.extend((f"batch16_alpha_{alpha:g}", 16, 1, 4096, alpha)
                 for alpha in (1.0, 2.0, 3.5))
    for name, batch, sequence, past, alpha in cases:
        workload = build_minicpm5_graph(hw, batch=batch, sequence=sequence, past=past, alpha=alpha)
        mapping = MappingIR(mapping_id=f"minicpm5_{name}", enable_auto_retile=True)
        mapping, _ = auto_retile_mapping(workload, hw, mapping)
        output = run_perf_analysis(
            workload=workload, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": False,
                                  "trans_l1_bw_bytes": 64},
            output_dir=output_dir / name, replay_command="perf-agent minicpm5",
        )
        reports.append({"slice": name, "result_verdict": output.result.result_verdict.value,
                        "cycles": output.result.total_cycles,
                        "gates_passed": all(gate.passed for gate in output.result.gate_results),
                        "unresolved_items": output.result.unresolved_items})
    return reports


def deliver_linear_diagnostics(output_dir: Path, *,
                               hw: HardwarePerformanceIR | None = None) -> list[dict[str, object]]:
    """Run the linear subset through the existing typed pipeline and gates."""
    hw = hw or load_hardware_performance_ir()
    reports = []
    for fused in (False, True):
        workload = build_linear_workload(sequence=1, fusion=fused, m_align_slice=hw.tae_efficiency.m_align_slice)
        mapping = MappingIR(
            mapping_id=f"minicpm5_linear_qkv_fusion_{int(fused)}",
            enable_auto_retile=True,
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id)
                                    for op in workload.operators))
        mapping, _ = auto_retile_mapping(workload, hw, mapping)
        output = run_perf_analysis(
            workload=workload, hw=hw, mapping=mapping, run_mode=RunMode.SCENARIO,
            assumption_overrides={"w4a16_g128_block_quant_restriction": False},
            output_dir=output_dir / ("qkv_fused" if fused else "qkv_unfused"),
            replay_command="perf-agent minicpm5 --linear-diagnostics")
        reports.append({"scope": "linear_backbone_subset", "batch": 1, "sequence": 1,
                        "routing": "deterministic_uniform_integer_histogram", "qkv_fused": fused,
                        "result_verdict": output.result.result_verdict.value,
                        "cycles": output.result.total_cycles,
                        "gates_passed": all(gate.passed for gate in output.result.gate_results)})
        if output.result.result_verdict != ResultVerdict.COMPLETE:
            reports[-1]["blocking_diagnostics"] = [d.code for d in output.result.legality_diagnostics]
    return reports
