# Work checklist

- [x] M1 baseline inventory and M2/M3 gap assessment.
- [x] M2 DES, 56-point sweep, cache and exports, HTML, FSM matrix, and benchmark.
- [x] M3 trace/calibration framework and Tier 1 application; preserve configured_spec.
- [x] Per-layer route import and grouped-GEMM padding with provenance.
- [x] Restricted compiler stream import, model metadata ingestion and Level 2 finite trace serving.
- [x] Final integrated broad tests, lint, compile and diff checks (185 passed, 3 skipped, 3 deselected, 234 subtests).
- [ ] Capture independent RTL/silicon performance and production route evidence for Tier 1/3/4 acceptance.
- [ ] Complete full graph compiler MappingIR integration.
- [x] Initial delivery pushed at 847403a.

## Follow-up on 847403a

- [x] Check bounded FSM Tier C input callback, partial skip, cancellation and retry/revision paths with deterministic state tests.
- [x] Run captured and theoretical routing predictions with source, dataset SHA and cycle-delta attribution on the validated fixture. The real evaluation-set route input remains external.
- [x] Check compiler context binding, pinned L1/DDR command streams and malformed or incomplete inputs against the pinned layout. Full graph MappingIR remains blocked by absent compiler contract data.
- [x] Test deterministic arrival generation, mixed scheduling, reusable prefixes, queue metrics, HF SwiGLU and symbolic ONNX lowering.
- [x] Verify five separate MiniCPM5 slice replays, node coverage and source tamper detection for `prefill_fused`.
- [x] Rerun focused M2/M3 fault and integration tests and record static check results. Broad suite not rerun because it takes over 15 minutes in this environment.
- [ ] Complete graph compiler MappingIR and validate Tier 1/3/4 against independent RTL/silicon measurements and production routing captures.
