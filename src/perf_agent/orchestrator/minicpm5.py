"""Deterministic M1b analytical inventory delivery."""
import json
import math
import shlex
from html import escape
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.adapters.minicpm5_graph import build_minicpm5_graph
from perf_agent.adapters.model_topology_adapter import build_linear_workload, load_minicpm5_topology
from perf_agent.engine.legality import auto_retile_mapping
from perf_agent.engine.moe_attention import decode_sequence, decode_step, prefill_bound
from perf_agent.ir.base import ResultVerdict, RunMode, canonical_json, sha256_bytes, sha256_obj
from perf_agent.ir.hardware import HardwarePerformanceIR
from perf_agent.ir.mapping import MappingIR, OnlineFifoFusionConfig, OperatorMapping
from perf_agent.ir.schema_validator import SCHEMA_FILES, load_ir_schema, validate_against_schema
from perf_agent.orchestrator.runner import run_perf_analysis


def deliver_minicpm5(output_dir: Path, *, reference_dir: Path | None = None,
                     include_linear_diagnostics: bool = False, run_mode: RunMode = RunMode.SCENARIO,
                     alpha: float = 1.0, chunk_size: int | None = None,
                     assumption_overrides: dict[str, object] | None = None,
                     slice_name: str | None = None,
                     replay_command_override: str | None = None) -> dict[str, object]:
    t = load_minicpm5_topology()
    hw = load_hardware_performance_ir()
    scenario_overrides = {"w4a16_g128_block_quant_restriction": False,
                          "trans_l1_bw_bytes": 64, "rvv_fallback_cycles": "parametric_excluded",
                          "vae_elem_per_cycle_per_slice": 64}
    scenario_overrides.update(assumption_overrides or {})
    supported_overrides = {"w4a16_g128_block_quant_restriction",
                           "trans_l1_bw_bytes", "rvv_fallback_cycles",
                           "vae_elem_per_cycle_per_slice"}
    unknown_overrides = set(scenario_overrides) - supported_overrides
    if unknown_overrides:
        raise ValueError(f"Unsupported scenario overrides: {sorted(unknown_overrides)}")
    if run_mode == RunMode.OFFICIAL and assumption_overrides:
        raise ValueError("Scenario overrides require --mode scenario")
    for key, value in scenario_overrides.items():
        if key == 'w4a16_g128_block_quant_restriction':
            if type(value) is not bool:
                raise ValueError(f'{key} must be boolean')
        elif key == 'rvv_fallback_cycles' and value == 'parametric_excluded':
            continue
        elif (isinstance(value, bool) or not isinstance(value, (int, float))
              or not math.isfinite(value) or value <= 0):
            raise ValueError(f'{key} must be finite and strictly positive')
    if slice_name is not None:
        if reference_dir is not None or include_linear_diagnostics:
            raise ValueError("--slice cannot be combined with --reference-dir or --linear-diagnostics")
        replay_args = ["perf-agent", "minicpm5", "--out-dir", "minicpm5-replay",
                       "--mode", run_mode.value, "--alpha", str(alpha), "--slice", slice_name]
        if chunk_size is not None:
            replay_args.extend(["--chunk-size", str(chunk_size)])
        for key, value in sorted((assumption_overrides or {}).items()):
            replay_args.extend(["--override", f"{key}={value}"])
        reports = deliver_graph_predictions(
            output_dir, hw=hw, run_mode=run_mode, alpha=alpha, chunk_size=chunk_size,
            replay_command=replay_command_override or shlex.join(replay_args),
            overrides=scenario_overrides if run_mode == RunMode.SCENARIO else {},
            slice_name=slice_name,
        )
        report = reports[0]
        return {"result_verdict": report["result_verdict"], "prediction_runs": reports,
                "slice": slice_name}
    result = {
        "result_verdict": "PARTIAL", "run_mode": run_mode.value,
        "watermark": "SCENARIO_ASSUMED" if run_mode == RunMode.SCENARIO else None, "coverage_tag": "extrapolated",
        "assumption_overrides": scenario_overrides if run_mode == RunMode.SCENARIO else {},
        "prefill": prefill_bound(hw=hw, alpha=alpha, chunk_size=chunk_size),
        "decode": decode_sequence(hw=hw, alpha=alpha),
        "batch16_smoke": [decode_step(16, 4097, alpha, hw=hw) for alpha in (1.0, 2.0, 3.5)],
        "unresolved_items": [],
        "recommended_profiling_counters": ["Per-Expert Token Histogram", "TRANS_DISPATCH_CYC",
                                             "DDR_RD_WR_BURST_EFF", "L1_BANK_CONFLICT_CYC"],
    }
    if reference_dir is not None:
        from perf_agent.audit_harness.arch_model_diff_harness import verify_reference

        result["tier0_reference"] = verify_reference(reference_dir)
    if include_linear_diagnostics:
        result["linear_diagnostics"] = deliver_linear_diagnostics(output_dir / "linear_diagnostics", hw=hw)
    replay_args = ["perf-agent", "minicpm5", "--out-dir", "minicpm5-replay", "--mode", run_mode.value,
                   "--alpha", str(alpha)]
    if include_linear_diagnostics:
        replay_args.append("--linear-diagnostics")
    if reference_dir is not None:
        replay_args.extend(["--reference-dir", "$M1B_REFERENCE_DIR"])
    if chunk_size is not None:
        replay_args.extend(["--chunk-size", str(chunk_size)])
    for key, value in sorted((assumption_overrides or {}).items()):
        replay_args.extend(["--override", f"{key}={value}"])
    prediction_runs = deliver_graph_predictions(output_dir / "predictions", hw=hw, run_mode=run_mode,
                                               alpha=alpha, chunk_size=chunk_size,
                                               replay_command=shlex.join([a for a in replay_args if a not in {"--reference-dir", "$M1B_REFERENCE_DIR", "--linear-diagnostics"}]),
                                               overrides=scenario_overrides if run_mode == RunMode.SCENARIO else {})
    result["prediction_runs"] = [{key: value for key, value in report.items()
                                  if key not in {"formal_artifacts", "artifact_hashes"}}
                                    for report in prediction_runs]
    def sequence_summary(mask):
        steps = [r for r in json.loads(canonical_json(result['prediction_runs']))
                 if r['slice'].startswith('decode_') and r['mask'] == mask]
        successful = [r for r in steps if r['gates_passed']]
        prefix = []
        for step in steps:
            if not step['gates_passed']:
                break
            prefix.append(step['cycles'])
        complete = len(successful) == 128
        totals = None
        if complete:
            totals = dict(low=math.fsum(r['total_cycles_interval']['low'] if r['total_cycles_interval'] else r['cycles'] for r in steps),
                          high=math.fsum(r['total_cycles_interval']['high'] if r['total_cycles_interval'] else r['cycles'] for r in steps),
                          nominal=math.fsum(r['cycles'] for r in steps), unit='cycles', parameter='decode_sequence')
        return dict(steps=steps, successful_steps=len(successful), failed_steps=[r for r in steps if not r['gates_passed']],
                    total_cycles=math.fsum(r['cycles'] for r in steps) if complete else None,
                    total_cycles_interval=totals, successful_prefix_cycles=math.fsum(prefix))

    result['decode_prediction'] = sequence_summary('0000000')
    result['decode_prediction_fused'] = sequence_summary('1111111')
    result['unresolved_items'] = sorted({
        item.item_id for report in prediction_runs for item in report['unresolved_items'] if not item.override_applied
    })
    if not all(report['gates_passed'] for report in prediction_runs):
        result['unresolved_items'].append('Full-graph prediction has failed acceptance gates')
    reference = result.get('tier0_reference', {})
    if not reference.get('alignment_passed', False):
        result['unresolved_items'].append('Tier 0 sixteen-case alignment has not passed')
    result['result_verdict'] = ('COMPLETE' if not result['unresolved_items']
                                and all(report['result_verdict'] == 'COMPLETE'
                                        for report in prediction_runs) else 'PARTIAL')
    if any(not r['gates_passed'] or r['result_verdict'] in {'FAILED', 'CANCELLED'} for r in prediction_runs):
        result['result_verdict'] = 'FAILED'
    elif any(report["result_verdict"] == "INVALID" for report in prediction_runs):
        result["result_verdict"] = "INVALID"
    formal = next(report["formal_artifacts"] for report in prediction_runs if report["slice"] == "prefill_unfused")
    workload = {"model": "openbmb/MiniCPM5-15B-A2.5B", "topology": t,
                "config_hash": t.config_hash, "total_parameters": t.parameter_groups(),
                "active_parameters": t.parameter_groups(active=True),
                "static_weight_bytes": t.weight_bytes(),
                "active_weight_bytes": t.weight_bytes(active=True),
                "batch": 1, "sequence": 4096, "initial_context": 4096, "output_tokens": 128}
    package_id = sha256_obj({'runs': [r['run_id'] for r in prediction_runs], 'mode': run_mode.value})
    coverage = {'extrapolated': len(prediction_runs)}
    series_workload = dict(workload_id='minicpm5_series', source_id='openbmb/MiniCPM5-15B-A2.5B:official-sample',
                           config_hash=t.config_hash, slices=[{k: r[k] for k in ('slice', 'run_id', 'batch', 'sequence', 'past', 'alpha', 'template')} for r in prediction_runs])
    series_mapping = dict(mapping_id='minicpm5_series', slices=[{k: r[k] for k in ('slice', 'run_id', 'mapping_id', 'mask', 'template')} for r in prediction_runs])
    series_result = dict(run_id=package_id, result_verdict=result['result_verdict'], run_mode=run_mode.value,
                         scenario_watermark=run_mode == RunMode.SCENARIO, assumption_overrides=result['assumption_overrides'],
                         unresolved_items=result['unresolved_items'], coverage_tag_distribution=coverage,
                         tier0_status=reference.get('status', 'UNAVAILABLE'), slices=result['prediction_runs'],
                         decode_totals={'0000000': result['decode_prediction'], '1111111': result['decode_prediction_fused']})
    artifacts = {"workload_ir.json": series_workload,
                 "workload_inventory.json": workload, "hardware_inventory.json": hw,
                 "mapping_inventory.json": series_mapping,
                 "analytical_inventory.json": series_result}
    artifacts["hardware_inventory.json"] = json.loads(formal["hardware_performance_ir.json"])
    for alpha in (1.0, 2.0, 3.5):
        artifacts[f"batch16_alpha_{alpha:g}_workload_ir.json"] = build_minicpm5_graph(
            hw, batch=16, sequence=1, past=4096, alpha=alpha)
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, payload in artifacts.items():
        content = canonical_json(payload)
        (output_dir / name).write_text(content, encoding="utf-8")
        hashes[name] = sha256_bytes(content.encode())
    labels = ["Slice", "Context", "Prediction (cycles)", "Verdict", "Gates"]
    rows = [[r['slice'], str(r['context']), str(r['cycles']), r['result_verdict'],
             'PASS' if r['gates_passed'] else 'FAIL'] for r in prediction_runs]
    title = f"MiniCPM5 M1b · {result['result_verdict']} · {result['watermark'] or run_mode.value}"
    total = f"128-step Decode prediction: {result['decode_prediction']['total_cycles']} cycles"
    summary = f"# {title}\n\n{total}\n\n" + "\n".join(
        "| " + " | ".join(row) + " |" for row in [labels, ["---"] * len(labels), *rows])
    html = (f'<!doctype html><meta charset="utf-8"><title>{escape(title)}</title>'
            f'<h1>{escape(title)}</h1><p>{escape(total)}</p><table><tr>'
            + ''.join(f'<th>{cell}</th>' for cell in labels) + '</tr>'
            + ''.join('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>' for row in rows)
            + '</table><h2>Tier 0</h2><pre>' + escape(canonical_json(reference))
            + '</pre><h2>coverage</h2><p>' + escape(str(coverage)) + '</p>'
            + ''.join(f'<p><a href="predictions/{r["slice"]}/analysis.html">{r["slice"]}</a></p>' for r in prediction_runs)
            + '<script>document.querySelectorAll("th").forEach((h,i)=>h.onclick=()=>{const t=h.closest("table");[...t.rows].slice(1).sort((a,b)=>a.cells[i].textContent.localeCompare(b.cells[i].textContent,undefined,{numeric:true})).forEach(r=>t.append(r));});</script>')
    for name, content in {"summary.md": summary, "analysis.html": html}.items():
        (output_dir / name).write_text(content, encoding="utf-8")
        hashes[name] = sha256_bytes(content.encode())
    for report in prediction_runs:
        for filename, digest in report['artifact_hashes'].items():
            name = f"predictions/{report['slice']}/{filename}"
            hashes[name] = digest
    if include_linear_diagnostics:
        for case in ('qkv_unfused', 'qkv_fused'):
            for filename in formal:
                artifact = output_dir / 'linear_diagnostics' / case / filename
                hashes[artifact.relative_to(output_dir).as_posix()] = sha256_bytes(artifact.read_bytes())
    delivery = canonical_json(result)
    (output_dir / 'delivery.json').write_text(delivery, encoding='utf-8')
    hashes['delivery.json'] = sha256_bytes(delivery.encode())
    manifest = json.loads(formal["run_manifest.json"])
    manifest.update(run_id=package_id, result_verdict=result['result_verdict'], coverage_tag_distribution=coverage,
                    replay_command=shlex.join(replay_args).replace("'$M1B_REFERENCE_DIR'", '"$M1B_REFERENCE_DIR"'),
                    reference_commit=reference.get('expected_commit'))
    (output_dir / "inventory_manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    schema_artifacts = {"workload_ir": "workload_ir.json",
                        "hardware_performance_ir": "hardware_inventory.json",
                        "mapping_ir": "mapping_inventory.json",
                        "result_evidence_ir": "analytical_inventory.json",
                        "run_manifest": "inventory_manifest.json"}
    for schema_name in SCHEMA_FILES:
        inventory_name = schema_artifacts[schema_name]
        payload = json.loads((output_dir / inventory_name).read_text(encoding="utf-8"))
        errors = validate_against_schema(payload, load_ir_schema(schema_name))
        if errors:
            raise ValueError(f"{inventory_name} failed {schema_name} schema: {errors[:3]}")
    manifest["artifact_sha256"] = dict(sorted(hashes.items()))
    manifest["deterministic_signature"] = sha256_obj(manifest["artifact_sha256"])
    manifest_content = canonical_json(manifest)
    (output_dir / "inventory_manifest.json").write_text(manifest_content, encoding="utf-8")
    if validate_against_schema(manifest, load_ir_schema("run_manifest")):
        raise ValueError("inventory_manifest.json failed run_manifest schema")
    return result


def deliver_graph_predictions(output_dir: Path, *, hw: HardwarePerformanceIR,
                              run_mode: RunMode = RunMode.SCENARIO, alpha: float = 1.0,
                              chunk_size: int | None = None,
                              replay_command: str = "perf-agent minicpm5 --out-dir minicpm5-replay",
                              overrides: dict[str, object] | None = None,
                              slice_name: str | None = None) -> list[dict[str, object]]:
    """Deliver typed full-graph runs through the normal state machine and store."""
    reports = []
    cases = [("prefill_unfused", 1, 4096, 0, alpha, (False,) * 7),
             ("prefill_fused", 1, 4096, 0, alpha, (True,) * 7),
             ("decode_first", 1, 1, 4096, alpha, (False,) * 7)]
    cases.extend((f"decode_step_{step:03d}", 1, 1, 4095 + step, alpha, (False,) * 7)
                 for step in range(2, 129))
    cases.extend((f"batch16_alpha_{batch_alpha:g}", 16, 1, 4096, batch_alpha, (False,) * 7)
                 for batch_alpha in (1.0, 2.0, 3.5))
    cases.extend(("decode_fused_first" if step == 1 else f"decode_fused_step_{step:03d}", 1, 1, 4095 + step, alpha, (True,) * 7)
                 for step in range(1, 129))
    cases.extend((f"batch16_fused_alpha_{a:g}", 16, 1, 4096, a, (True,) * 7) for a in (1.0, 2.0, 3.5))
    if slice_name is not None:
        cases = [case for case in cases if case[0] == slice_name]
        if not cases:
            raise ValueError(f"Unknown MiniCPM5 slice {slice_name!r}")
    for name, batch, sequence, past, case_alpha, fusion_mask in cases:
        workload = build_minicpm5_graph(hw, batch=batch, sequence=sequence, past=past, alpha=case_alpha,
                                        chunk_size=chunk_size if past == 0 else None,
                                        fusion_mask_7bit=fusion_mask)
        operator_mappings = tuple(OperatorMapping(
            op_id=op.op_id, assigned_engine=op.engine_hint,
            online_fifo_fusion=(OnlineFifoFusionConfig(enabled=True, microblock_bytes=256)
                                if fusion_mask[5] and op.op_id.endswith(".experts_gate_up") else OnlineFifoFusionConfig()),
        ) for op in workload.operators)
        mapping = MappingIR(mapping_id=f"minicpm5_{name}", enable_auto_retile=True,
                            fusion_mask_7bit=fusion_mask, operator_mappings=operator_mappings)
        mapping, _ = auto_retile_mapping(workload, hw, mapping)
        case_replay_command = replay_command
        if slice_name is None:
            try:
                replay_tokens = shlex.split(replay_command)
            except ValueError as exc:
                raise ValueError(f"Invalid MiniCPM5 replay command: {exc}") from exc
            if "--slice" not in replay_tokens:
                replay_tokens.extend(["--slice", name])
            case_replay_command = shlex.join(replay_tokens)
        output = run_perf_analysis(
            workload=workload, hw=hw, mapping=mapping, run_mode=run_mode,
            assumption_overrides=overrides or {},
            output_dir=output_dir / name,
            replay_command=case_replay_command,
        )
        formal_artifacts = ({filename: path.read_text(encoding="utf-8")
                             for filename, path in output.bundle.artifact_paths.items()}
                            if output.bundle is not None else {})
        r = output.result
        gates = r.gate_results
        expected_gates = {'Gate1_ZeroLLMMath', 'Gate2_FiveFoldConservation',
                          'Gate3_NarrativeAndOptimality', 'Gate4_ReadOnlyAndLegality'}
        passed = (len(gates) == 4 and {g.gate_id for g in gates} == expected_gates
                  and all(g.passed for g in gates) and r.result_verdict in {ResultVerdict.COMPLETE, ResultVerdict.PARTIAL})
        reports.append(dict(slice=name, context=past + sequence,
                            formal_artifacts=formal_artifacts if name == "prefill_unfused" else {},
                            artifact_hashes={key: sha256_bytes(value.encode()) for key, value in formal_artifacts.items()},
                            result_verdict=r.result_verdict.value, cycles=r.total_cycles if passed else None,
                            total_cycles_interval=r.total_cycles_interval if passed else None,
                            gates_passed=passed, gate_results=gates, run_id=r.run_id,
                            evidence_path=f'predictions/{name}/result_evidence_ir.json',
                            unresolved_items=r.unresolved_items, missing_inputs_checklist=r.missing_inputs_checklist,
                            mask=''.join('1' if bit else '0' for bit in fusion_mask),
                            batch=batch, sequence=sequence, past=past, alpha=case_alpha,
                            mapping_id=mapping.mapping_id, template=None))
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
            replay_command="perf-agent minicpm5 --linear-diagnostics --out-dir minicpm5-linear-replay")
        reports.append({"scope": "linear_backbone_subset", "batch": 1, "sequence": 1,
                        "routing": "deterministic_uniform_integer_histogram", "qkv_fused": fused,
                        "result_verdict": output.result.result_verdict.value,
                        "cycles": output.result.total_cycles,
                        "gates_passed": all(gate.passed for gate in output.result.gate_results)})
        if output.result.result_verdict != ResultVerdict.COMPLETE:
            reports[-1]["blocking_diagnostics"] = [d.code for d in output.result.legality_diagnostics]
    return reports
