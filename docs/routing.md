# Per-layer MiniCPM5 routing capture

The routing-stats command validates an input dataset and can export a selected,
complete sample of 27 MoE-layer expert histograms. It does not treat router
traffic as device-cycle measurement. Dataset source remains explicitly
inference or synthetic. Predictions carry the scenario watermark and
extrapolated coverage until independently validated timing exists.

## Input contract

Each sample contains exactly one ordered row for each MoE layer 1 through 27.
Rows bind to the frozen MiniCPM5 topology hash and declare dataset/sample IDs,
split, batch, sequence, past length, top-k and a 160-entry expert-token
histogram. Every token selects 16 distinct experts, so each expert count is no
larger than the query-token count and the histogram sum is exactly
16 times batch times sequence. The 160 correction-bias values are retained and
summarized. Samples from different sources, splits, configurations or shapes
cannot be combined.

```sh
perf-agent routing-stats --input route-captures.json \
  --sample-id sample-a --split test --out-dir runs/routes
perf-agent routing-stats --input route-captures.json \
  --sample-id sample-a --split test --predict --out-dir runs/routes-prediction
```

Outputs include a dataset summary, the selected Workload IR with all 27
histograms and its provenance, and a deterministic replay record. The capture
digest identifies supplied bytes. An inference-labeled capture does not by
itself attest that its source is an approved production dataset.

## Prediction and DES scope

The M1b grouped-GEMM solver consumes each captured layer's routing distribution.
Gate 2 checks top-k, per-layer assignment conservation, provenance, and
4-Slice M-row hardware padding. The present sensitivity grid continues to use
its explicitly selected theoretical routing assumptions. No real captured
routing distribution is yet wired into the grid cache or full serving sweep.

The coarse DES grid compresses 27 MoE layers into one representative layer and
repeats that schedule. Per-layer captures can affect an explicit captured
Workload IR run, but dense/MoE phase resource overlap remains a finite Level 1
model. The dataset summary and prediction report both preserve the
synthetic/inference origin, and neither makes a hardware accuracy claim.
