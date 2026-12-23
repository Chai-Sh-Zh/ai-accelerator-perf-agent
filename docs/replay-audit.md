# Independent RunManifest replay audit

The repository now includes `python -m perf_agent.replay` to verify an existing delivery bundle and replay its normalized `replay_command` in isolated Python processes. The audit requires at least five runs, uses a fresh temporary output directory and content store for each run, fixes Python hash randomization and common numerical-library thread counts, then compares the produced RunManifest and all seven artifacts named by its `artifact_sha256`. This includes the four core IR files, `evidence_manifest.json`, `summary.md`, and `analysis.html`.

The replay command is parsed with `shlex` and a strict allowlist. Only `perf-agent run` and `perf-agent minicpm5 --slice <name>` are accepted. Transient output and store paths are replaced by temporary paths. Unknown options, shell syntax, arbitrary executable names, live hardware paths, and unbounded MiniCPM5 replays are rejected. A replay audit never modifies its input bundle.

MiniCPM5 supports one named workload case through `--slice`, for example

```bash
PYTHONPATH=src .venv/bin/python -m perf_agent minicpm5 \
  --out-dir /tmp/minicpm5-prefill-fused --mode scenario --slice prefill_fused
PYTHONPATH=src .venv/bin/python -m perf_agent.replay \
  --manifest /tmp/minicpm5-prefill-fused/prefill_fused/run_manifest.json \
  --report /tmp/minicpm5-prefill-fused/replay-audit.json --runs 5
```

## Verification record

On 2026-12-23, the `prefill_fused` graph case completed five independent process replays. All five generated RunManifest byte hashes and all seven declared artifact hashes matched the input package. The graph contained 834 predicted operators. Every operator had an `extrapolated` coverage tag, each tag matched its referenced `total_cycles` evidence record, and the coverage histogram matched the RunManifest. The package verdict was `COMPLETE`. This is a deterministic software replay result and is not a hardware measurement or accuracy comparison against measured latency.

An initial attempt to launch replays through the main CLI was blocked by a syntax error in the concurrently edited `serving_cli.py`. The replay worker now imports only the supported run paths and does not load unrelated CLI plugins. That initial failed attempt did not alter the source delivery package.

The full-machine-run case `q_gate_proj` and other MiniCPM5 slices were not included in this verification record. The replay implementation can audit each supported case independently.
