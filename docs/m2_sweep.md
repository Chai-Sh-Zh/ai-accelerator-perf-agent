# MiniCPM5 Level 1 sensitivity sweep

Run the fixed 56-point grid with the pinned single-core NPU-A1 profile. The
default scenario uses uniform theoretical routing, W4A16 weights and all seven
fusion switches. The report labels its predictions `SCENARIO_ASSUMED` and
`extrapolated`. Its provenance panel lists the explicit hardware assumptions.

```sh
PYTHONPATH=src python3 -m perf_agent sweep --out-dir runs/m2 --cache-root runs/m2-cache
PYTHONPATH=src python3 -m perf_agent sweep --out-dir runs/m2-skew --cache-root runs/m2-cache \
    --alpha 3.5 --fusion-mask 0000000
```

## Reading the grid

| View | Frozen coordinates | Interpretation |
|---|---|---|
| Prefill | 4 sequences × 4 requested chunk sizes | Effective chunk size is the smaller of the sequence and request. A gold outline marks the lowest cycle count among feasible requests for that sequence. Ties choose the smallest request. |
| Decode | 7 batch sizes × 5 context lengths | The context length includes the current token. Each layer reads 1,024 bytes per past token and request. |
| Decode accumulation | 1 request × 5 initial context lengths | Each feasible point sums 128 successive steps, beginning at the initial context plus one. The report includes per-step and cumulative cycles. |

The grid keeps infeasible cells. The default profile has 46 feasible points,
nine DDR capacity failures and one context window overflow. Selecting an invalid
cell shows its diagnostic. These cells have no predicted latency or DES events.

Select a feasible cell in `analysis.html` to inspect the physical bound,
prediction, resource counters and timeline. The System → Layer Group → Operator
→ Phase tree compares the same operator across workloads and links each duration
to the corresponding scheduled event. Orange bars identify the critical path
within the displayed schedule. Each event records its blocker and start and end
cycles. Independent events on different engines may overlap.

The report now includes two linked Gantt views. The representative view covers
the first chunk or step and keeps the operator-level DES events used by the
critical-path links. The full system view expands every chunk or decode step
onto one absolute axis and exposes embedding, Layer 0 Dense, all 27 sequential
MoE layer copies and the output head. Select a segment, then a layer, to inspect
its absolute start and end cycles and each operator's local DES event. Orange
bars identify critical-path events. Segment boundaries are barriers because the
current Level 1 model evaluates chunks and steps sequentially. Attention is
recomputed for each segment. Only the final Prefill chunk runs the LM head.

`system_timeline` in `scan.json` contains `segments`, a deduplicated `templates`
array of operator metadata and each layer group's `copies`, `start`, `end`,
`layer_cycles`, template index and local event times. This keeps the 27-layer
expansion compact while preserving the full absolute axis. The expansion uses
the existing Dense + representative-MoE ×27 approximation and assumes identical
routing and mapping across MoE layers. It does not claim independent per-layer
placement, cross-layer overlap or production routing variability. Such evidence
requires per-layer compiler schedules and measured routing captures.

## Persistence and replay

`scan.json` contains the canonical rows. `--parquet` adds `scan.parquet` and
requires the `parquet` extra. Nested timeline, full-system timeline, diagnostic,
step and profiling counter fields use JSON strings in Parquet. `scan_metadata.json`
records the cache hit, cache key, SHA-256 digest, scenario, hardware pin and
solver versions. The full-system schedule changed the cache namespace to
`m2-sweep-v3`, so an older representative-only artifact is never silently reused.
The SQLite index references a local JSON file. A missing file or digest, or a
digest mismatch, forces recomputation.

For the §8.1 benchmark, use Python 3.11 on an eight-core x86-64 CPU with
PyArrow installed. Time the process through file export. The metadata timer
only covers cache lookup, optional computation and JSON decoding.

```sh
export PYTHONPATH=src PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
for mode in cold warm; do
    /usr/bin/time -p python3.11 -m perf_agent sweep --out-dir "$out/$mode" \
        --cache-root "$out/cache" --parquet
done
for file in scan.json scan.parquet analysis.html; do
    cmp "$out/cold/$file" "$out/warm/$file"
done
```

Check that `cache_hit` changes from false to true. Run-specific metadata includes
timing and therefore differs across invocations. The cold and warm targets are
less than 10 seconds and less than one second, respectively.

## Recorded verification

The full-system schedule was verified on 2026-12-23 with CPython 3.11.18 on
x86-64, binding the single process to eight logical CPUs with
`taskset -c 0-7`. The host has additional cores. End-to-end wall times including
JSON, self-contained HTML and Parquet export were 3.74 seconds cold and 0.60
seconds cached. Cache metadata changed from miss to hit. The three exported
artifacts were byte-identical between the two runs. All pre-existing values and
representative events in the 56 rows matched the preceding implementation.

After integrating approved Tier 1 calibration, the 56-point baseline with the
same affinity and Parquet export took 4.73 seconds cold and 0.97 seconds warm.
Solver times were 3.9928 and 0.1349 seconds. The 46 `COMPLETE` rows, nine
`DDR_CAPACITY_OOM` rows and one `CONTEXT_WINDOW_EXCEEDED` row were identical
across both runs. JSON, HTML and Parquet exports matched byte-for-byte. This
shared host provides local timing evidence. A dedicated reference host remains
necessary for benchmark certification.

Optional `--calibration-store`, `--calibration-version`, `--cache-state` and
`--sw-revision` must be supplied together. The sweep validates the Tier 1
record before cache lookup and records the effective version and scope in
`scan_metadata.json` and the HTML report. Device cache state describes the
measurement regime. Sweep cache hits describe reuse of analytical results.
The [calibration guide](calibration.md) describes the approval requirements.

The focused DES, scan, cache, Parquet and HTML suite passed 26 tests plus four
subtests. Offline Chrome checks selected chunk 256, MoE layer 27, the final
prefill LM head and decode step 128 without JavaScript errors. Local verification
artifacts are under `runs/verification/m2-system-v3/`. These timings describe
this host and affinity condition and do not establish independent hardware
prediction accuracy.

The separate FSM acceptance suite exercises 12 terminal paths including partial
human input, L1 and L0 retiling, exhausted revision budgets, narrative retries,
unresolved official parameters and physically invalid mappings.

```sh
PYTHONPATH=src python3 -m unittest -v tests.test_m2_fault_matrix
```
