# Implementation plan and verification record

Baseline `8a62c60e0192bad854bccc47b129e0208adc5905` is M1a/M1b. This checklist tracks workspace implementation and evidence. Read `docs/implementation-status.md` for acceptance boundaries.

## Inventory

- [x] Compare baseline and solution-document milestones. M2/M3 vertical paths were absent from the tracked baseline.
- [x] Keep configured, effective measured, scenario and synthetic evidence as separate tracks.

## M2

- [x] Add coarse task-level DES and deterministic 56-point Level 1 grid.
- [x] Add SHA-verified persistent cache, JSON/Parquet export, profiling counters, offline report and Gantt drilldown.
- [x] Exercise 12 deterministic FSM acceptance cases.
- [x] Run Python 3.11 8-CPU-affinity cold/warm benchmark and verify byte-identical scan outputs.
- [x] Finish the all-segment whole-system Gantt. The v3 timeline covers every chunk and step with documented compressed layer-shape assumptions.

## M3

- [x] Add independent trace normalization, immutable store, training/validation fitting, eight-step diagnosis and approved Tier 1 CLI application.
- [x] Add 27-layer route capture validation/provenance and connect captured histograms to grouped GEMM execution.
- [x] Implement and test Tier 3/Tier 4 correction-chain approval, ancestor-capture isolation, and hardware/software/cache compatibility gates.
- [ ] Validate those correction chains against actual independent measurements and frozen hardware/software/cache groups.
- [x] Add finite-trace Level 2 service and restricted local HF / ONNX metadata ingestion.
- [x] Add compiler stream decoding for one pinned supported descriptor mode.
- [ ] Complete general whole-graph compiler mapping from compiler output.

## Verification and delivery

- [x] Complete the integrated regression against the pinned ARCH_MODEL_DIR (243 passed, 3 deselected, 304 subtests). The three long inventory tests passed in an earlier full-suite process. Ruff, compileall and diff checks passed.
- [x] Record Tier 0 reference alignment and frozen hw_cfg integrity separately from silicon evidence.
- [ ] Receive independent RTL/silicon profiles and real MiniCPM5 evaluation-set route captures before accuracy acceptance.
- [x] The initial delivery was pushed as 847403a on main.

## Follow-up against GitHub main 847403a

Source spec ai-accelerator-perf-agent-final-solution.md §§3, 5, 7 and 8. Independent tracks share the existing IR and CLI contracts. Keep the default 56-point grid comparable. Each track has a corresponding test entry in tasks/todo.md.

1. Verify bounded FSM Tier C callbacks, resolved and skipped inputs, cancellation and retry paths. CLI choices remain replayable through the normalized RunManifest.
2. Collect per-token expert choices and layer bias, then use validated 27-layer samples for shape-specific DES. Check token conservation, active weights, padding and source isolation.
3. Extend compiler input across pinned L1 and DDR stream examples, bind optional context assertions and keep incomplete graph streams partial.
4. Extend Level 2 with frozen seeded arrivals, reusable prefixes, mixed batching and queue metrics. Add HF SwiGLU and bound-symbolic-dimension ONNX lowering with explicit unsupported-input diagnostics.
5. Audit five independent replays from a manifest, checking four core IR files, report and evidence hashes, coverage and tamper detection. The `prefill_fused` case has passed.
6. Integrate the command paths and focused regressions. Real Tier 1/3/4 accuracy acceptance and production routing need the external §8.2 inputs.

## Follow-up against 8f24278

The remaining software work is split into independently verifiable increments.

1. Validate per-token top-k choices, derive conserved layer histograms and preserve the input byte digest. Run the captured and theoretical graphs through the existing full-graph coarse DES adapter. Check differing layer assignments and prediction replay arguments with focused routing tests.
   The inference integration also supports explicit router hooks and direct per-layer callbacks with complete-forward validation, automatic hook cleanup and lossless bias export. The offline checker verified the official checkpoint's 27 bias vectors and supports per-layer comparison with captures. Actual model integration remains unverified without its runtime.
2. Extend the restricted compiler manifest contract into an explicitly bound WorkloadIR and MappingIR path where descriptor evidence supports it. Reject unsupported semantic or slice mappings. Verify positive and negative compiler fixtures.
3. Extend ONNX lowering to shared-weight batched MatMul and documented pointwise broadcasting. Preserve unsupported-input diagnostics and verify prediction with synthetic graphs.
4. Harden replay evidence correspondence and process isolation. Verify five independent q_gate_proj runs, then audit all 264 MiniCPM5 slices with five independent processes each. The full 1,320-run audit and saved-report recheck passed.
5. Exercise the committed serving distribution example through the main CLI. Verify sampled trace replay and artifact integrity.
6. Run the integrated tests, static checks and review the final diff before committing and pushing. Keep external precision acceptance and general compiler integration open until their required inputs exist. The implementation-status and replay-audit documents record the evidence and its boundaries.
