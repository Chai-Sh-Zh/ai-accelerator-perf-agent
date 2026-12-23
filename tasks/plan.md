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

- [x] Complete the latest broad quick suite and static checks against the final integrated tree (185 passed, 3 skipped, 3 deselected, 234 subtests. Ruff, compileall, and diff checks passed).
- [x] Record Tier 0 reference alignment and frozen hw_cfg integrity separately from silicon evidence.
- [ ] Receive independent RTL/silicon profiles and real MiniCPM5 evaluation-set route captures before accuracy acceptance.
- [ ] Commit/push only if separately requested.
