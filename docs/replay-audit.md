# Independent RunManifest replay audit

Use `python -m perf_agent.replay` to verify an existing delivery bundle and replay its normalized `replay_command` in at least five independent Python processes. Each process gets a fresh output directory and content store, a fixed Python hash seed and single-thread numerical-library settings. The auditor compares RunManifest bytes and all seven declared artifacts, including the four core IR files, `evidence_manifest.json`, `summary.md` and `analysis.html`. It checks operator IDs, cycle units, evidence values and coverage tags against the evidence manifest.

## Supported commands

The auditor accepts canonical `perf-agent run`, one named `minicpm5 --slice`, `routing-stats --predict` and supported `ingest-model --lower --predict` commands. It rejects unknown options, arbitrary executables, shell syntax, live hardware paths and unbounded MiniCPM5 replay. Temporary locations replace output and store paths. Reports cannot overwrite source artifacts or explicitly supplied inputs through direct paths, symbolic links or hard links.

```bash
PYTHONPATH=src .venv/bin/python -m perf_agent minicpm5 \
  --out-dir /tmp/minicpm5-prefill-fused --mode scenario --slice prefill_fused
PYTHONPATH=src .venv/bin/python -m perf_agent.replay \
  --manifest /tmp/minicpm5-prefill-fused/prefill_fused/run_manifest.json \
  --report /tmp/minicpm5-prefill-fused/replay-audit.json --runs 5
```

Supply the additional inputs required by the source command.

- Routing replay requires `--routing-input` pointing to capture bytes matching the recorded SHA-256. Both captured and theoretical prediction bundles are supported.
- Calibrated `run` and `routing-stats` replay require `--calibration-record` pointing to the approved Tier 1 version. The record, hardware identity, cache regime and software revision are validated. Each worker receives an independent temporary calibration store.
- HF or ONNX replay requires `--model-input` pointing to the local snapshot or ONNX file. HF verifies config and Safetensors header hashes. Those hashes exclude tensor payloads. ONNX verifies the whole file hash. External `--hf-inspect` executables are excluded from replay.

## All MiniCPM5 slices

Use the `predictions` directory created by a full `perf-agent minicpm5` delivery.
Set `--reports` to a new directory outside that inventory. Standard output
contains the deterministic JSON summary. Keep it separate from the per-slice
reports. The default concurrency is one slice. `--jobs` controls how many
slices can run at once. Each slice always runs its replay processes sequentially.

```bash
python -m perf_agent.audit_harness.minicpm5_replay \
  --predictions runs/minicpm5/predictions --reports runs/replay-reports \
  --runs 5 --jobs 8 > runs/replay-summary.json
python -m perf_agent.audit_harness.minicpm5_replay \
  --predictions runs/minicpm5/predictions --reports runs/replay-reports \
  --runs 5 --summarize-only > runs/rechecked-summary.json
```

The harness verifies the two Prefill bundles, all 128 Decode steps for each
fusion mask and the six batch-16 skew cases. It checks case names and shared
hardware, mode and scenario settings before launching processes. The summary
includes the source verdicts, coverage, per-slice RunManifest digests and a
digest of the ordered slice records. `--summarize-only` checks the supplied
reports against the current manifests, artifact bytes, prediction evidence and
individual replay results without starting any new replay processes. Those
reports must come from a trusted run. Local audit files cannot authenticate
their own origin.

## Verification record

On 2026-12-23, all 264 MiniCPM5 bundles passed five independent process replays each. The auditor rechecked the 1,320 replay results against the source files with `--summarize-only`. Every RunManifest and all seven declared artifacts matched their source SHA-256 digests. The 264 source bundles returned `COMPLETE` and all 230,736 source operators carried consistent `extrapolated` tags.

| Family | Cases for each fusion mask | Total cases | Independent replays |
|---|---|---:|---:|
| Prefill | One 4,096-token prompt | 2 | 10 |
| Decode | Steps 1 through 128 | 256 | 1,280 |
| Batch 16 skew | Alpha 1, 2 and 3.5 | 6 | 30 |

Each fused case had 834 operators and each unfused case had 914. The summary's `inventory_sha256` was `248ad155274042d9b0c2d496f0aa9db71a7a7671358800e43d73f798b82e3183`. It covers the ordered source slice records, including each manifest hash, verdict and coverage distribution. The twelve previously checked MiniCPM5 cases are included in the matrix. The separate `q_gate_proj` single-operator bundle also passed five independent replays.

Additional synthetic integration tests cover routing, approved calibration records and HF/ONNX model inputs. A separate Zipf routing scenario with seed 7 and two query tokens passed five process replays of the theoretical prediction bundle. All 914 nodes were `extrapolated`. The `PARTIAL` prediction verdict remained unchanged. Synthetic records labeled RTL for adapter testing remain test fixtures.

This record establishes analytical reproducibility for the frozen matrix. Independent hardware latency accuracy still requires RTL or silicon measurements.
