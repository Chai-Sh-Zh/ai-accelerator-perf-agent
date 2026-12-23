# Independent calibration

This workflow keeps frozen `configured_spec` values separate from approved `measured_effective` values. Calibration records are content-addressed and append-only. Routing captures cannot establish device timing.

## Measurement files

`perf-agent calibrate --trace traces.json --out-store calibration-store` accepts nonempty JSON arrays, CSV, and Parquet. Parquet requires optional `pyarrow`. CSV stores `replay_cycles` in a JSON array cell. Every row declares device-cycle or wall-clock domain, host launch time, cache state, capture ID, split, hardware profile, and software revision. Wall time is normalized as `(wall_us - host_launch_us) * clock_ghz * 1000` cycles. Keep repeats from a physical capture within one split. Each `(workload_family, hw_profile, sw_revision)` group requires training and held-out validation captures.

The following Tier 1 L1 rows illustrate the required fields. The values are documentation examples and carry no hardware evidence.

```json
[
  {"trace_id":"l1-train-001","capture_id":"capture-l1-a","source":"rtl","tier":1,"workload_family":"l1_bw","hw_profile":"npu_a1_perform_4slice","sw_revision":"compiler-sha","split":"train","cache_state":"cold","clock_ghz":1.0,"clock_domain":"device_cycles","host_launch_us":0,"predicted_cycles":1000,"device_cycles":1000,"size":4096,"transfer_bytes":102400},
  {"trace_id":"l1-validation-001","capture_id":"capture-l1-b","source":"rtl","tier":1,"workload_family":"l1_bw","hw_profile":"npu_a1_perform_4slice","sw_revision":"compiler-sha","split":"validation","cache_state":"cold","clock_ghz":1.0,"clock_domain":"device_cycles","host_launch_us":0,"predicted_cycles":1000,"device_cycles":1000,"size":4096,"transfer_bytes":102400}
]
```

`l1_bw`, `ddr_bw`, and `online_fifo_bw` use total shared read-plus-write `transfer_bytes / device_cycles`. `ddr_n_outstanding` uses a positive integer `outstanding`. `ddr_latency` and the engine `*_startup` families use isolated device cycle counts. Tier 3 and 4 rows carry workload-family cycle predictions and a frozen base version. Up to seven cumulative `replay_cycles` checkpoints support eight-step residual diagnosis. Missing checkpoints remain explicitly missing. Step eight is the measured remaining residual, with no fabricated attribution.

## Fit and inspect

```sh
perf-agent calibrate --trace traces.json --out-store calibration-store
```

The command emits the immutable version, group fits, train and validation `N / P50 / P90 / Max` absolute percentage errors, baseline comparison, eligibility, and eight residual-diagnosis entries with evidence IDs. Bandwidth is compared in bytes per cycle, outstanding depth in requests, and delay values in cycles. Synthetic fixtures exercise ingestion and fitting but cannot be published.

## Review and publish

Run frozen Tier 0, 1, and 2 regressions and retain their evidence reports. `checks.json` contains three records with `tier`, `before_passed`, `before_total`, `after_passed`, `after_total`, and a nonempty `evidence` reference. Before and after counts must both be fully green and coverage must not decrease. A named reviewer publishes explicitly.

```sh
perf-agent calibrate --trace traces.json --out-store calibration-store \
  --reviewer 'reviewer name' --checks checks.json
```

Approval rejects synthetic traces, missing train/validation captures, failed thresholds, stale hardware/spec hashes, incomplete checks, and Tier 0–2 regressions. Records are immutable. Rollback selects an earlier SHA-256 version.

Tier 3 and Tier 4 traces must carry a full SHA-256 base_version. Tier 3 publication requires an approved Tier 1 record in --base-store. Tier 4 publication requires an approved Tier 3 record, whose own Tier 1 base is recursively checked. Every ancestor must reproduce its fitting results and retain complete Tier 0–2 regression evidence. The chain must match the frozen configured-spec hash, hardware commit, device clock, software revision, and cold/hot cache regime. Mixed upper tiers, reused captures, and cross-layer trace IDs are rejected, including reuse between Tier 4 and its Tier 1 ancestor.

Upper-tier output includes a separate corrections array. Each entry carries its parameter, frozen base version, held-out validation sizes, and coverage_by_size. Exact independent held-out sizes are anchored, values strictly between held-out sizes are interpolated, and all other sizes are extrapolated. Unapproved records, unverifiable chains, and records with no held-out point never claim anchored. The summary itself stays extrapolated because it has no queried workload size. Individual validation points and explicit API queries carry their own coverage.

The trace_predictions array preserves raw_solver_cycles, correction_base_cycles, corrected_cycles, and measured_cycles side by side. Tier 3 multiplies the supplied raw prediction. Tier 4 multiplies the fourth replay checkpoint, which must already represent the frozen lower-level parameters. Original traces and solver result artifacts remain unchanged.

To publish Tier 3 after collecting independent operator traces, supply its base store explicitly.

~~~sh
perf-agent calibrate --trace tier3-traces.json --out-store calibration-store \
  --base-store calibration-store --reviewer 'reviewer name' --checks checks.json
~~~

The API loads a separate correction for an explicit workload-family scope and size.

~~~python
from pathlib import Path
from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.calibration import CalibrationStore, correction_for

store = CalibrationStore(Path("calibration-store"))
record = store.load("FULL_TIER3_OR_TIER4_SHA256")
correction = correction_for(
    record, group=("q_gate_proj_w4a16_k2048_n8192_mapping_a", "npu_a1_perform_4slice", "compiler-sha"),
    size=256, cache_state="cold", hw=load_hardware_performance_ir(), store=store,
)
print(correction.value, correction.coverage_tag)
~~~

workload_family is a collector-defined regime. Distinguish precision, shape dimensions other than size, tiling, and relevant compiler mechanisms in this name. The current ratio fit provides no automatic evidence that similarly named regimes are equivalent. This interface validates declared provenance and version chains. It cannot authenticate externally provided capture IDs or replace independent device measurements.

## Apply Tier 1

The `run`, `routing-stats` and `sweep` commands accept the following four options as a set.

```sh
perf-agent run --workload q_gate_proj --mode scenario --out-dir run-output \
  --calibration-store calibration-store --calibration-version FULL_SHA256 \
  --cache-state cold --sw-revision compiler-sha
```

The record must be approved and Tier 1 only, match the current `hw_cfg` and device clock, have one matching cache regime and software revision, and reproduce its fit. The effective track can supply L1 efficiency, DDR bandwidth and outstanding depth, TAE-to-VAE FIFO bandwidth, DDR latency, and independently measured TAE/DVE/VAE startup delays. Families without data retain configured or Tier B defaults. Calibration does not change theoretical peaks or `configured_spec`. Coverage is `extrapolated` until validation coverage is applied to the prediction workload.

Routing captures are separate evidence. `routing-stats --predict` records its selected sample, split, and scenario overrides in `routing_result.json` and a replay command in the prediction manifest.

```sh
perf-agent sweep --out-dir sweep-output \
  --calibration-store calibration-store --calibration-version FULL_SHA256 \
  --cache-state cold --sw-revision compiler-sha
```

Sweep calibration is validated and applied before cache lookup. The cache key
includes effective parameters, and scan metadata and offline HTML record the
approved version and application scope. Calibrated prediction cycles may change.
Physical lower bounds retain their configured theoretical basis. A synthetic
approved-record fixture verifies all 56 points, cache separation, repeated cache
hits and rejection of mismatched cache regimes. This verifies integration only.

## Provenance and independent replay

The calibration CLI parses JSON, CSV and optional Parquet from the byte snapshot
used for its raw input SHA-256. Its JSON output includes `input_sha256` and
`dataset_sha256`. The optional `--expected-input-sha256` rejects changed files
before fitting or publication. Equivalent encodings of the same sorted traces
retain the same dataset digest and immutable calibration version. Raw-file
digests can differ between encodings. Existing stored versions remain compatible.
Retain the CLI output with collection evidence. A digest identifies supplied
data and cannot authenticate its physical source.

For `run` and `routing-stats` prediction bundles, the independent process auditor
accepts `--calibration-record` with the exact approved Tier 1 record. Each worker
reconstructs a separate temporary store. Hardware identity, record digest, cache
state, software revision and the read-only configured-spec hash must match.
Captured and theoretical routing predictions can both be audited. See the
[replay guide](replay-audit.md) for required explicit input paths.
