# Implementation status against the solution document

## Repository baseline and completion judgment

The checked-out GitHub baseline is 847403a8613eacee817601b1f35210b10840e51f at origin/main. The tracked production tree contains the M1a/M1b deterministic core, NPU-A1 hardware adapter, MiniCPM5 graph, analytical lower bounds, nested-tile solver, legality/conservation gates, orchestration, reports and optional Tier 0 audit. The baseline did not contain the coarse DES/sensitivity sweep, calibration package, normalized route-capture adapter, serving Level 2 engine, model-ingest adapter, compiler-stream parser, or corresponding production CLI commands. It is therefore best described as a substantial M1 implementation with M2/M3 open.

The workspace now implements the principal M2 and M3 software paths. Software-path completion is high across requested features, but complete acceptance of the entire solution is lower because the M3 compiler mapping is deliberately partial and independent hardware/production-route evidence is absent. Any one-number percentage would hide the distinction between software tooling and measured accuracy, so this report uses a milestone inventory.

## Milestone inventory

| Area | GitHub baseline | Workspace implementation | Verification and scope |
|---|---|---|---|
| M1a/M1b analytical core | Present | Preserved and extended for evidence-aware inputs and measured-effective parameters | Frozen hw_cfg and Tier 0 checks described below. Existing 264-case M1b model is still an analytical Level 1 projection. |
| M2 sweep and DES | Core files absent | Fixed 56-point Prefill/Decode scan, task-level DES, cache integrity, JSON/Parquet output and offline report are implemented | Default scan has 46 COMPLETE points, nine DDR-capacity INVALID points and one context-window INVALID point. FSM fault suite covers 12 intended terminal cases. The timeline's system path uses compressed layer-shape scheduling. |
| M3 trace calibration | Calibration and CLI absent | Trace normalization, immutable content-addressed records, train/validation grouping, eight-step residual records, Tier 1 fit/application and review gate are implemented | Unit and CLI fixtures use synthetic or test measurements. No independent RTL or silicon sample has been supplied, so nothing establishes Tier 1/3/4 accuracy thresholds in this checkout. Tier 3/4 adoption remains an explicit measured-data-dependent path. |
| M3 route capture | Adapter absent | Validated 27-layer histograms, correction-bias summary, topology/data provenance, per-layer MoE lowering and grouped-GEMM padding are implemented. The routing-scenarios command generates deterministic balanced, Zipf, or Dirichlet shape scenarios with capacity/drop/reroute flow checks, packed-versus-padded accounting, alpha 1/2/3.5 sensitivity points and four-Slice alignment waste. | Synthetic end-to-end regression verifies differing per-layer padding and scenario conservation. No production routing dataset was present. Scenario rows and zero correction bias are analytical assumptions and cannot establish hardware behavior. The standard fixed sweep remains on its explicit theoretical routing assumptions. |
| M3 compiler input | Parser absent | Pinned HSU stream import covers the captured BF16 single-slice L1 and DDR pipelines, with context binding, source SHA checks, LDMA/DDR transfer checks, malformed-input diagnostics and explicit runtime preconditions | Verdict remains PARTIAL because the stream does not carry complete graph binding, outer tiling or verified global four-slice placement and runtime ESU initialization. It is not an NPU measurement and does not synthesize a graph-complete MappingIR. |
| M3 serving and model input | Absent | Finite-window Level 2 simulator supports seeded arrival generation, reusable prefixes, mixed decode/prefill batches, token budgets and queue/KV metrics. HF lowering supports an explicitly selected gate/up/SwiGLU/down block. ONNX lowering supports bound symbolic dimensions and a validated MatMul plus pointwise subset. | Admission, KV, batching, percentiles and model predictions refer to the supplied analytical scenario. General continuous batching and arbitrary Transformer lowering remain unsupported. |
| M3 replay and audit | Absent | `perf_agent.replay` runs at least five fresh processes, validates all four core IR files, evidence/report hashes, node-to-result/evidence correspondence, coverage policy and tamper rejection | `prefill_fused` completed five independent replays with matching RunManifest and artifact hashes and 834 predicted operators. This is reproducibility evidence, not hardware accuracy evidence. |
| General production readiness | Absent | Main CLI exposes sweep, calibrate, routing-stats, routing-scenarios, serve, ingest-model and import-descriptors. Bounded replay and compiler context paths are available. | No production arrival distribution, general Transformer lowering, complete compiler graph contract, independent accuracy record or real evaluation-set route capture is available here. |

## Verification evidence

### Hardware references

- runs/verification/hw.txt identifies hw_cfg commit 783b5578f7718ab1a3d2bd39b99fb2851df2a0b5. All four checked snapshot files match. tools/check.sh reports 51 tests, one skipped, and success.
- runs/verification/tier0.json records the pinned arch_model revision ee3b5815c2eb3ed976cd607b5b9f510a8fea3d5b, 257 checks passed, 16 overlap cases and zero unexplained residual in the audit. This establishes reference alignment only. It does not validate NPU-A1 silicon performance.
- configured_spec is hash-checked across calibration application and remains read-only. Fitted parameters occupy the separate effective track.

### M2 timing and replay

A fresh local run used Python 3.11.18, taskset -c 0-7, fixed Python hash seed, single-thread BLAS/OpenMP and Parquet output. The process included output rendering and export.

| Run | Wall time | Sweep cache status | Solver time in metadata |
|---|---:|---|---:|
| Cold | 3.74 s | miss | recorded in the v3 manifest |
| Warm | 0.60 s | hit | recorded in the v3 manifest |

The canonical 56-row scan contains 16 Prefill and 40 Decode rows. Cold/warm scan.json, analysis.html and scan.parquet compare byte-for-byte. This host was restricted to eight logical CPUs for the run. It is not an isolated standard eight-core reference machine, so the timing is environment evidence and does not certify a benchmark on the specified reference hardware. Run commands and Gantt interpretation are in m2_sweep.md.

The prior broad pytest run completed 185 passed, 3 skipped, 3 deselected, and 234 subtests in 224.28 seconds. The current follow-up focused suite completed 65 passed and 31 subtests across M2 fault handling, routing scenarios and captured/theoretical routing attribution, compiler import, serving, model ingest and replay audit. Ruff, git diff --check, and Python compileall pass on the integrated tree. The optional Tier 0 alignment suite remains a separate reference-alignment check and does not establish silicon accuracy.

### Compiler descriptor sample

runs/verification/gemm_l1_command.bin is 760 bytes with SHA-256 3a30712d04d7eff2afd22f0533e7f5e2407a6823e7af23dd6f7aa35bd77bf631. The captured pinned compiler DDR fixture is 1216 bytes with SHA-256 2edf1b768be75b1c13feaacccae68a3f1cb91407b9f7a710b8728275160c2f6f. Both imported plans record `result_verdict: PARTIAL` with concrete completeness blockers. The source pin and boundaries are documented in compiler_descriptor.md.

## Explicit limitations and dependencies

1. RTL waves, silicon microbenchmarks and independent TTFT/TPOT captures are not present. Tier 1 ≤2%, Tier 3 MAPE ≤10% and Tier 4 MAPE ≤15% therefore remain unmet acceptance targets rather than reported results.
2. The route-capture plumbing and routing-scenarios command are verified using clearly labeled synthetic fixtures. An inference source label alone does not prove dataset identity, and no real evaluation-set capture or frozen provenance was supplied. Synthetic routing, Zipf/Dirichlet draws, and zero correction bias are assumptions for shape analysis, not hardware measurements.
3. Current MiniCPM5 route ingestion accepts a complete 27-layer capture at one fixed shape. The fixed M2 grid still uses its explicit theoretical routing parameterization. Level 2 can sample reproducible analytical arrival traces but has no production distribution or independent device timing input.
4. Compiler-descriptor import now handles the two pinned command-stream examples and context assertions, while retaining `PARTIAL` for missing graph-level MappingIR, slice placement and runtime evidence.
5. Five-process replay is verified for the bounded `prefill_fused` package. Other slices and the full `q_gate_proj` package need separate audit runs.
6. Independent RTL/silicon profiles and real MiniCPM5 evaluation-set route captures were not supplied. Tier 1, Tier 3 and Tier 4 accuracy targets therefore remain unverified.

## Primary references

- calibration.md
- routing.md
- m2_sweep.md
- M3_SERVING_MODEL_INGEST.md
- compiler_descriptor.md
- tasks/plan.md and tasks/todo.md
