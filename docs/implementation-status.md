# Implementation status against the solution document

## Repository baseline and completion judgment

The comparison follows ai-accelerator-perf-agent-final-solution.md with compilation date 2026-12-14, especially §§8.1–8.2.

The requested `/cursor/stores/bc-988c8ba3-c83c-439a-9c16-b3be7ef44a0d/docs/ai-accelerator-perf-agent-final-solution.md` was located in the matching local Cursor agent store. Its SHA-256 is `16cf27e93d3d9d599db678ce7c56c9ac6895e63c75d96e5b145258147b10a2be`. The previously found workspace copy differs in 11 lines. The differences change the stated Python floor and schema and dependency description, plus the Phase 1A directory wording. Phase 2, Phase 3 and §8.2 are identical between the two copies. The implementation supports the requested Python `3.10+` floor through `pyproject.toml` and uses the checked-in frozen dataclass IR and JSON Schema validator.

M1a/M1b was delivered at 8a62c60e0192bad854bccc47b129e0208adc5905. M2/M3 tooling was added at 847403a8613eacee817601b1f35210b10840e51f. This follow-up began against GitHub main 8f2427862103b1953d45ed63e48d419cd991e044, which already contained DES, sweep, calibration, routing, serving, model ingestion and bounded compiler import.

Phase 2 has its principal software paths and local functional and timing evidence. Its resource scheduling uses analytical operator durations and representative layer templates. Independent hardware validation of that approximation remains open. Phase 3 is partially complete. Calibration, routing, restricted compiler graph binding, bounded model ingestion and finite-trace serving work in software. Independent accuracy targets, production route replacement and full four-slice compiler integration remain open. The solution defines acceptance targets rather than feature weights, so this report gives verifiable milestone status without an arbitrary aggregate percentage.

## Milestone inventory

| Area | Present at 8f24278 | Follow-up implementation and evidence | Remaining acceptance boundary |
|---|---|---|---|
| M1a/M1b analytical core | Deterministic engine, MiniCPM5 graphs, conservation and Gate 1–4 | Preserved and extended for explicit channel-bias traffic accounting | The 264-case inventory remains analytical Level 1 evidence |
| M2 DES, scan and reports | 56-point grid, task-level resource DES, memoization, all-segment Gantt, JSON/Parquet, cache and counters | Approved Tier 1 parameters now reach the sweep before cache lookup. Scope and version are shown in metadata and offline HTML. Cold/warm artifact identity and invariant physical bounds are regression-tested | Dense plus representative MoE ×27 and sequential chunk/step barriers remain explicit assumptions. No independent microarchitecture timing validation |
| M2 state machine and Tier 1 readiness | Eight states, bounded retries, HITL input and trace adapters | Twelve deterministic acceptance paths cover all prescribed terminal outcomes | Frozen hardware TBD parameters still require the owners' specifications or independent measurements |
| M3 trace calibration | Normalization, eight-step diagnosis, immutable versions, Tier 1 fits and Tier 3/4 correction-chain checks | The CLI verifies input bytes before fitting and reports both raw and normalized digests. Calibrated run and routing manifests replay from an explicitly supplied content-addressed record, copied into each process's isolated store | Tier 1 ≤2%, Tier 3 MAPE ≤10%, Tier 4 MAPE ≤15% have no independent validation dataset here |
| M3 routing | Complete 27-layer histograms, bias, source/split provenance, per-layer grouped GEMM | Inference hooks and direct callbacks record selected experts and bias. The official checkpoint's 4,320 bias values have passed a pinned-byte audit, with per-layer capture comparison available. Captured and theoretical graph DES, active weights and alignment waste are exported | Module stubs validate the interface and the official source layout has been inspected. Actual evaluation-set route collection remains open. The 56-point grid keeps theoretical routing and analytical durations |
| M3 compiler | Pinned BF16 single-slice L1/DDR stream import and context assertions | A manifest plus explicit WorkloadIR generates schema-validated WorkloadIR/MappingIR sidecars. Topology, exact edges, parameter closure, M/N/K, buffer addresses and payload bytes are checked. Twenty-five tests and 31 subtests passed | Always PARTIAL. Only slice 0, batch-1 BF16 MatMul graphs within the supported stream contract. Outer tiling, four-slice placement and runtime ESU evidence remain absent |
| M3 serving and model input | Seeded finite-trace batching, queue/KV/prefix metrics, P95/P99, HF projection/SwiGLU and ONNX subset | ONNX adds shared-weight rank-3 MatMul and supported channel bias. Five-process auditor accepts explicit HF/ONNX inputs with matching hashes | Arbitrary Transformer/ONNX lowering, production arrivals and independent device timing remain open. HF metadata hashes exclude weight payloads |
| M3 replay | Bounded q_gate_proj and named MiniCPM5 process replays | All 264 MiniCPM5 cases passed five processes each (1,320 runs). All seven artifacts and the RunManifest matched the corresponding source hashes. The separate q_gate_proj bundle passed five processes. Routing, calibration and model inputs have additional synthetic regressions | All 230,736 source operators in the frozen matrix were extrapolated. Hardware accuracy requires independent validation |

## Verification evidence

### Integrated regression

On 2026-12-23, the integrated run used the pinned `ARCH_MODEL_DIR` and passed 243 tests and 304 subtests in 423.77 seconds. It covered inference capture and the checkpoint bias auditor and deselected three long-running inventory tests in `tests/test_minicpm5.py`. Ruff, compileall and Git diff checks passed.

The earlier full-suite process started before this follow-up was complete. It passed 211 tests and 245 subtests with three skips in 5,247.65 seconds. It included `test_delivery_determinism`, `test_inventory_forwards_loaded_hardware` and `test_cli_diagnostic_manifest_and_layout`. These two regressions overlap and cover different revisions. The separate [five-process inventory audit](replay-audit.md) checked all 264 MiniCPM5 source bundles.

Synthetic gate and tensor stubs exercised the inference hooks. A separate [official checkpoint audit](routing.md#official-checkpoint-bias) verified all 4,320 FP32 bias values across the 27 MoE layers. The environment has no PyTorch or actual MiniCPM5 runtime. It also has no Python 3.10 interpreter, so the declared compatibility floor was not separately executed. Regression runs used CPython 3.11.18.

### Hardware references

- runs/verification/hw.txt identifies hw_cfg commit 783b5578f7718ab1a3d2bd39b99fb2851df2a0b5. All four checked snapshot files match. tools/check.sh reports 51 tests, one skipped, and success.
- runs/verification/tier0.json records the pinned arch_model revision ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b, 257 checks passed, 16 overlap cases and zero unexplained residual in the audit. This establishes reference alignment only. It does not validate NPU-A1 silicon performance.
- configured_spec is hash-checked across calibration application and remains read-only. Fitted parameters occupy the separate effective track.

### M2 timing and replay

A fresh local run used Python 3.11.18, taskset -c 0-7, fixed Python hash seed, single-thread BLAS/OpenMP and Parquet output. The process included output rendering and export.

| Run | Wall time | Sweep cache status | Solver time in metadata |
|---|---:|---|---:|
| Cold | 4.73 s | miss | 3.9928 s |
| Warm | 0.97 s | hit | 0.1349 s |

The canonical 56-row scan contains 16 Prefill and 40 Decode rows. Cold/warm scan.json, analysis.html and scan.parquet compare byte-for-byte. This host was restricted to eight logical CPUs for the run. It is not an isolated standard eight-core reference machine, so the timing is environment evidence and does not certify a benchmark on the specified reference hardware. Run commands and Gantt interpretation are in m2_sweep.md.

The scan produced 46 COMPLETE points, nine DDR-capacity INVALID points and one context-window INVALID point. The fixed theoretical grid remains unchanged when independent calibration options are omitted.

### Compiler descriptor sample

runs/verification/gemm_l1_command.bin is 760 bytes with SHA-256 3a30712d04d7eff2afd22f0533e7f5e2407a6823e7af23dd6f7aa35bd77bf631. The captured pinned compiler DDR fixture is 1216 bytes with SHA-256 2edf1b768be75b1c13feaacccae68a3f1cb91407b9f7a710b8728275160c2f6f. Both imported plans record `result_verdict: PARTIAL` with concrete completeness blockers. The source pin and boundaries are documented in compiler_descriptor.md.

## Explicit limitations and dependencies

1. Independent NPU-A1 RTL waves, silicon microbenchmarks and end-to-end latency captures were not supplied. Accuracy targets remain open. Calibration test fixtures, including records labeled rtl to exercise the adapter, are synthetic tests.
2. Real MiniCPM5 evaluation-set per-layer routing was not supplied or collected. The official static e_score_correction_bias values were retrieved and audited separately. A user-declared inference source does not independently authenticate capture provenance.
3. The fixed sweep uses theoretical routing and representative layers. Explicit captured-route prediction models all 27 supplied layers at the selected shape. A capture is never copied across unrelated grid shapes.
4. Compiler binding is limited to the pinned single-slice BF16 contract. It does not recover general outer loops, four-slice placement, initialization or measured execution.
5. Level 2 evaluates finite supplied arrivals and analytical service times. General model lowering and production service validation remain software and data work.
6. The §8.2 DveSpec/VaeSpec definitions, MDMA cache size, DDR outstanding depth, L1 efficiency, TRANS throughput, RVV ABI, W4A16 block restrictions and effective FIFO rate still need authoritative specification or measurements.
7. [The full replay audit](replay-audit.md) verifies the frozen scenario inventory and its prediction evidence. A `COMPLETE` source verdict indicates that the scenario model had sufficient inputs. Its outputs remain analytical predictions.

## Primary references

- [Calibration](calibration.md)
- [Routing](routing.md) and [synthetic scenarios](routing_scenarios.md)
- [M2 sweep](m2_sweep.md)
- [Serving and model ingestion](M3_SERVING_MODEL_INGEST.md)
- [Compiler descriptors](compiler_descriptor.md)
- [Independent replay](replay-audit.md)
- [Plan](../tasks/plan.md) and [checklist](../tasks/todo.md)
