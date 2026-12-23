# Per-layer MiniCPM5 routing capture

The `routing-stats` command validates a dataset and exports a selected complete sample of 27 MoE-layer expert histograms. Dataset source remains explicitly `inference` or `synthetic`. Predictions carry the scenario watermark and `extrapolated` coverage until independently validated timing exists.

## Input contract

Each sample has one ordered row for each MoE layer 1 through 27 and binds to the frozen MiniCPM5 topology hash. Rows declare dataset/sample IDs, split, batch, sequence, past length, top-k, a 160-entry histogram and 160 `e_score_correction_bias` values. Every token selects 16 distinct experts. Each expert count is bounded by the query-token count, and the histogram sum is exactly `16 * batch * sequence`.

Optional `token_experts` contains one array of 16 distinct integer expert IDs in `[0,159]` per query token. Histograms are derived when omitted and cross-checked when supplied. Different sources, splits, configurations or shapes cannot be combined. Histogram-only captures remain supported. The adapter parses and hashes the same input-byte snapshot. The declared inference source and digest identify supplied data without authenticating how a capture was collected.

```sh
perf-agent routing-stats --input route-captures.json \
  --sample-id sample-a --split test --out-dir runs/routes
perf-agent routing-stats --input route-captures.json \
  --sample-id sample-a --split test --predict --out-dir runs/routes-prediction
```

## Capture during inference

Use `RoutingCapture` in the model's inference environment. It has no PyTorch
dependency. Provide a mapping from layer numbers 1 through 27 to distinct
router modules with `register_forward_hook`. For the pinned model revision,
identify the field containing the actual selected expert IDs and the field
holding the 160 original bias values. The example follows the
[Transformers implementation at e5d511e](https://github.com/huggingface/transformers/blob/e5d511e9d40edde214429a059790bc6256da6a6c/src/transformers/models/minicpm5_moe/modeling_minicpm5_moe.py).
`MiniCPM5MoeTopkRouter.forward` returns logits, weights and selected expert IDs,
in that order. A causal-LM instance exposes routers as
`model.model.layers[layer].mlp.gate` for layers 1 through 27.

```python
from pathlib import Path
from perf_agent.adapters.routing_capture import RoutingCapture

def collect_prefill(gates, run_forward, *, batch, sequence, dataset_id, sample_id):
    capture = RoutingCapture(dataset_id=dataset_id, source="inference")
    with capture.hooks(
        gates,
        selected_experts=lambda output: output[2],
        correction_bias=lambda gate: gate.e_score_correction_bias,
    ):
        with capture.sample(sample_id=sample_id, split="test", batch=batch, sequence=sequence):
            run_forward()
    return capture.export(Path("route-captures.json"))
```

For a runtime without hooks, call `capture.record_layer(layer, selected_ids,
bias)` from each router inside the same `capture.sample` context. Selected IDs
must have shape `[B, S, 16]` or `[B*S, 16]` in batch-major order. Each decode
forward needs its own unique sample ID, `sequence=1` and the actual `past`
length. Use an unpadded batch with a single sequence length and one inference
thread. Repeated layer calls, missing layers and inconsistent bias values fail
validation. Exceptions that leave the sample context discard that forward.
Leaving the hook context removes registrations, including after a failed forward.

Export writes a new JSON file and returns a summary with `input_sha256`. Use
that digest with `routing-stats --expected-input-sha256`. The raw file retains
the bias values at their original precision. Record the pinned model, evaluation
dataset revision and selectors with the collection evidence. Hooks may synchronize
device tensors to the host, so collect latency measurements separately.

Synthetic module and tensor stubs exercise the interface, export and CLI import.
The public source layout has been inspected. End-to-end execution with the
actual model and evaluation-set routing collection remain unverified.

## Official checkpoint bias

The official checkpoint at revision `060a32668a2363f99451509bac436c103e7c5268`
contains all 27 bias tensors as F32[160] in its sixth Safetensors shard. The
69,280-byte prefix includes the full tensor header and all 17,280 bias bytes.
The remaining weights are outside this audit. Retrieve just these inputs and
run the offline checker.

```sh
root=runs/official-minicpm5-bias
base=https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/resolve/060a32668a2363f99451509bac436c103e7c5268
mkdir -p "$root"
curl -fL "$base/config.json" -o "$root/config.json"
curl -fL "$base/model.safetensors.index.json" -o "$root/model.safetensors.index.json"
curl -fL --max-filesize 69280 -r 0-69279 \
  "$base/model-00005-of-00006.safetensors" -o "$root/bias-prefix.bin"
python -m perf_agent.audit_harness.minicpm5_bias \
  --snapshot "$root" --shard "$root/bias-prefix.bin" > "$root/bias-audit.json"
```

The checker pins the config, index and selected prefix byte hashes and reports
each layer's statistics and bias-payload digest. It also accepts a full local
snapshot, without `--shard`. Add `--routing-input route-captures.json` to check
every captured bias vector against the corresponding checkpoint layer.

The official data audit passed on 2026-12-23. Across 4,320 values, the minimum
was 168.40872192382812, maximum 279.2791748046875, mean 236.3835304260254 and
median 242.10079956054688. No values were zero. The 69,280-byte prefix SHA-256
was `5d9312928de3d4ec2f9446c97e5103d87c03c8976e500663c2f31e2782adb4d9`.
Matching static bias vectors establishes checkpoint consistency. Real routing
frequencies still require inference on the selected evaluation set.

## Outputs and prediction scope

The command exports the dataset summary, selected WorkloadIR and provenance. `routing_shape_comparison.json` reports per-sample, per-layer active expert counts, active routed weight bytes, uniform coupon-collector expected weights and ratios, logical assignments, four-slice padded M rows and waste. Its uniform padding comparator uses a balanced representative histogram. Expected distinct experts and balanced padding are separately identified analytical comparisons.

With `--predict`, `prediction/` and `theoretical_prediction/` contain standard Gate 1–4 delivery bundles. `routing_result.json` records source hashes, selected shape, analytical cycle differences and verdicts. `routing_des_comparison.json` schedules each complete graph, including all 27 captured MoE layers, through the coarse DES adapter. It reports makespans, events, provenance and the theoretical/captured difference. Operator durations remain analytical. The [replay guide](replay-audit.md) describes independent replay with `--routing-input` and optional `--calibration-record`.

The fixed 56-point sweep continues to use theoretical routing and representative-layer memoization. Captured routes apply to their selected shape and are never copied to unrelated sweep shapes. Production evaluation-set captures and independent timing remain required for acceptance of the real-routing replacement target.

## Synthetic round trip

```sh
perf-agent routing-scenarios --batch-seq-lens 2 --distribution zipf --seed 7 \
  --export-routing-stats --out-dir runs/zipf
perf-agent routing-stats --input runs/zipf/routing_dataset.json \
  --predict --out-dir runs/zipf-prediction
python -m perf_agent.replay --runs 5 --routing-input runs/zipf/routing_dataset.json \
  --manifest runs/zipf-prediction/theoretical_prediction/run_manifest.json \
  --report runs/zipf-prediction/theory-replay.json
```
