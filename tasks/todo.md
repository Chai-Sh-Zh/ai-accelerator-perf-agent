# Work checklist

- [x] M1 baseline inventory and M2/M3 gap assessment.
- [x] M2 DES, 56-point sweep, cache and exports, HTML, FSM matrix, and benchmark.
- [x] M3 trace/calibration framework and Tier 1 application; preserve configured_spec.
- [x] Per-layer route import and grouped-GEMM padding with provenance.
- [x] Restricted compiler stream import, model metadata ingestion and Level 2 finite trace serving.
- [x] Final integrated broad tests, lint, compile and diff checks (243 passed, 3 deselected, 304 subtests with pinned ARCH_MODEL_DIR).
- [ ] Capture independent RTL/silicon performance and production route evidence for Tier 1/3/4 acceptance.
- [ ] Complete full graph compiler MappingIR integration.
- [x] Initial delivery pushed at 847403a.

## Follow-up on 847403a

- [x] Check bounded FSM Tier C input callback, partial skip, cancellation and retry/revision paths with deterministic state tests.
- [x] Run captured and theoretical routing predictions with source, dataset SHA and cycle-delta attribution on the validated fixture. The real evaluation-set route input remains external.
- [x] Check compiler context binding, pinned L1/DDR command streams and malformed or incomplete inputs against the pinned layout. Full graph MappingIR remains blocked by absent compiler contract data.
- [x] Test deterministic arrival generation, mixed scheduling, reusable prefixes, queue metrics, HF SwiGLU and symbolic ONNX lowering.
- [x] Verify five separate MiniCPM5 slice replays, node coverage and source tamper detection for `prefill_fused`.
- [x] Rerun focused M2/M3 fault and integration tests and record static check results. The later integrated broad regression is recorded below.
- [ ] Complete graph compiler MappingIR and validate Tier 1/3/4 against independent RTL/silicon measurements and production routing captures.
- [x] Verify five independent q_gate_proj replays and persist the result in the replay audit record.
- [x] Run the checked-in serving distribution example through the main CLI and verify its replay trace and artifact hashes.

## Follow-up on 8f24278

- [x] Apply approved Tier 1 calibration before sweep cache lookup, preserve physical bounds and record the effective version and scope in metadata and HTML.
- [x] Parse profiler inputs from a single hashed byte snapshot, validate the optional expected digest and retain equivalent normalized dataset and calibration versions across JSON/CSV/Parquet.
- [x] Derive and validate histograms from per-token distinct top-k choices. Export per-layer active weights, alignment waste and captured/theoretical full-graph DES comparisons.
- [x] Provide explicit inference hooks and direct per-layer callbacks with complete-forward validation, cleanup and lossless bias export. Exercise the capture-to-CLI path with module stubs.
- [x] Inspect the pinned official router output layout and audit all 4,320 checkpoint bias values from a 69,280-byte range. Add offline per-layer checkpoint/capture comparison and malformed-input tests.
- [x] Preserve token choices through synthetic Zipf export and independently replay the theoretical comparison bundle.
- [x] Bind supported single-slice BF16 descriptor graphs to explicit schema-validated WorkloadIR and MappingIR with topology, shape, address and edge checks. Keep production completeness PARTIAL.
- [x] Support shared-weight rank-3 ONNX MatMul and documented channel-bias forms, including bias traffic and physical bounds.
- [x] Replay routing, approved calibration and supported HF/ONNX inputs from explicit local inputs in isolated processes with artifact and prediction-evidence checks.
- [x] Add the full inventory audit command and read-only report recheck, with missing-report, mixed-settings and tampered-replay regression cases.
- [x] Verify all 264 MiniCPM5 slices in five independent processes each and recheck all 1,320 results. Source coverage totals 230,736 extrapolated operators.
- [x] Verify the three long inventory tests in the earlier full-suite process (211 passed, 3 skipped, 245 subtests). The integrated run used the later code and excluded these three tests.
- [ ] Validate Tier 1/3/4 accuracy and replace theoretical routing using independently collected RTL/silicon and MiniCPM5 evaluation-set evidence.
- [ ] Extend the compiler contract to general outer tiling, four-slice placement and verified runtime scheduling.
- [ ] Complete generic Transformer model lowering and production Level 2 timing validation.
- [ ] Resolve the §8.2 hardware TBD fields using authoritative specifications or measurements.
