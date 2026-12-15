"""Verify the pinned reference checkout before optional Tier 0 execution."""
from __future__ import annotations

import subprocess
from pathlib import Path

PINNED_COMMIT = "ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b"


def verify_reference(repository: Path) -> dict[str, object]:
    try:
        return _verify_reference(repository)
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "baseline_passed": False, "alignment_passed": False,
                "error": type(error).__name__}


def _verify_reference(repository: Path) -> dict[str, object]:
    """Fail explicitly on provenance mismatch before executing reference code."""
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=repository,
                          capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    if Path(root).resolve() != repository.resolve() or not (repository / "engine/arch_engine.ts").is_file():
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "baseline_passed": False, "alignment_passed": False,
                "error": "Reference root or engine missing"}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                            capture_output=True, text=True, check=True, timeout=15).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=repository, capture_output=True, text=True, check=True, timeout=15).stdout
    if commit != PINNED_COMMIT or dirty:
        return {"status": "BLOCKED", "expected_commit": PINNED_COMMIT,
                "actual_commit": commit, "tracked_changes": bool(dirty),
                "baseline_passed": False, "alignment_passed": False}
    baseline = subprocess.run(["bash", "audit/run_checks.sh"], cwd=repository,
                              capture_output=True, text=True, timeout=180)
    passed = baseline.returncode == 0 and "ALL PASS (257/257 checks)" in baseline.stdout
    alignment = compare_overlap(repository) if passed else None
    status = "BASELINE_FAILED"
    if alignment:
        status = "ALIGNED" if alignment["alignment_passed"] else "ALIGNMENT_FAILED"
    return {"status": status,
            "expected_commit": PINNED_COMMIT, "actual_commit": commit,
            "baseline_passed": passed, "alignment_passed": bool(alignment and alignment["alignment_passed"]),
            "oracle_diff_report": alignment,
            "checks_passed": 257 if passed else None, "returncode": baseline.returncode}


# Frozen matrix: four token counts crossed with four MiniCPM5 projection shapes.
OVERLAP_CASES = tuple((m, k, n) for m in (16, 64, 128, 256)
                      for k, n in ((2048, 8192), (2048, 256), (2048, 1024), (512, 2048)))


def compare_overlap(repository: Path) -> dict[str, object]:
    """Run both engines on identical raw-W4A16 projections under the RTL profile."""
    import json
    from dataclasses import asdict, replace

    from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
    from perf_agent.engine.everest import TaskConfig, solve_task
    from perf_agent.ir.mapping import MappingIR
    from perf_agent.ir.workload import make_q_gate_proj_workload

    harness = str(Path(__file__).with_name('overlap.mjs'))
    config_output = subprocess.run(['node', harness, str(repository.resolve()), '--task-config'],
                                   capture_output=True, text=True, check=True, timeout=30)
    config = TaskConfig(**json.loads(config_output.stdout))
    reference = subprocess.run(['node', harness, str(repository.resolve())],
                               input=json.dumps(OVERLAP_CASES), capture_output=True, text=True,
                               check=True, timeout=90)
    hw = load_hardware_performance_ir(profile_id='everest_rtl_2slice')
    mapping = MappingIR(mapping_id='tier0_native')
    switches = dict(enable_descriptor_overhead=False, enable_ddr_latency=False,
                    enable_l1_efficiency=False, enable_op_startup_teardown=False)
    aligned = replace(mapping, mapping_id='tier0_aligned', **switches)
    rows = []
    for (m, k, n), measurement in zip(OVERLAP_CASES, json.loads(reference.stdout), strict=True):
        workload = make_q_gate_proj_workload(seq_len=m, k_dim=k, n_dim=n)
        solutions = [solve_task(workload, hw, policy, config) for policy in (mapping, aligned)]
        cycles = [solution[0]['total_cycles'] for solution in solutions]
        metrics = solutions[1][0]
        mapping_evidence = {}
        for policy, (_, tile) in zip((mapping, aligned), solutions, strict=True):
            mapping_evidence['native' if policy is mapping else 'aligned'] = {
                'mapping_id': policy.mapping_id, 'is_legal': True,
                'switches': {key: getattr(policy, key) for key in switches},
                'tile': {key: value for key, value in asdict(tile).items()
                         if key in {'op_id', 's_tile', 'k_tile', 'l0_tile_n', 'l1_tile_n'}},
            }
        oracle = measurement['total_cycles']
        residual = abs(cycles[1] - oracle) / oracle
        rows.append({'shape_mkn': [m, k, n], 'native_cycles': cycles[0], 'aligned_cycles': cycles[1],
                     'reference_cycles': oracle, 'reference_metrics': measurement,
                     'aligned_metrics': metrics, 'mapping_evidence': mapping_evidence,
                     'input_diff': {'macs_delta': m * k * n - measurement['macs'],
                                    'native_core_peak': hw.theoretical_peak.core_tae_peak_macs(workload.operators[0].quant_format),
                                    'reference_effective_ideal_peak': measurement['macs'] / measurement['ideal_cycles']},
                     'definition_diff': {'aligned_ddr_read_minus_reference_bytes': metrics['ddr_read_bytes'] - measurement['ddr_read_bytes'],
                                         'aligned_ddr_write_minus_reference_bytes': metrics['ddr_write_bytes'] - measurement['ddr_write_bytes'],
                                         'aligned_compute_issue_cycles': metrics['issue_cycles'],
                                         'reference_tae_task_cycles': measurement['tae_cycles']},
                     'native_only_terms': {'combined_ablation_delta_cycles': cycles[0] - cycles[1]},
                     'unexplained_delta_cycles': cycles[1] - oracle,
                     'unexplained_residual': residual, 'passed': residual <= 0.02})
    return {'profile': hw.profile_id, 'input_diff': {'shape_and_precision': 'shared W4A16 raw'},
            'definition_diff': {'native': 'independent Python RTL task schedule total_cycles', 'reference': 'legacy T_critical'},
            'native_only_terms': {'aligned_switches': switches}, 'cases': rows,
            'unexplained_residual': max(row['unexplained_residual'] for row in rows),
            'alignment_passed': all(row['passed'] for row in rows)}
