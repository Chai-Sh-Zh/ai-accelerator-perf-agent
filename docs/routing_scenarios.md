# Synthetic MoE routing scenarios

The perf-agent routing-scenarios command evaluates deterministic analytical
scenarios for MiniCPM5's 27 routed MoE layers. Results are marked
run_mode=scenario, evidence_type=ASSUMED, and coverage_tag=extrapolated. Values
are synthetic shape and conservation calculations. They are not device
measurements.

## Example

    perf-agent routing-scenarios --out-dir out/routing --batch-seq-lens 128,64,32 --ragged-batching-mode packed \
    --distribution zipf --zipf-exponent 1.2 --seed 7 --moe-capacity-factor 1.1 --overflow-policy reroute

batch-seq-lens gives valid rows. Packed mode processes their sum, while padded
mode reports the rectangular size and its input-row waste. past can describe a
decode-style row and is checked against the 524288 context limit.

alpha controls the support cap for balanced and weighted generators. The
support is ceil(160/alpha) with a minimum of top_k=16. The result includes
sensitivity points at alpha 1, 2, and 3.5. Requested and realized skew are both
reported because integer token counts can differ from a target.

zipf uses rank weights rank**(-zipf_exponent). dirichlet samples one
expert-weight vector with a seeded local generator. Every token is sampled by
weighted Gumbel-top-k without replacement, so an expert cannot occur twice for
one token. Repeating the inputs and seed reproduces the histograms.

## Capacity and conservation

Finite capacity uses ceil(moe_capacity_factor * top_k * T_valid / 160) rows per
expert. Original assignments are retained until capacity is full. Overflow
assignments are dropped or greedily rerouted to an available expert the token
did not select. The output exposes logical, retained, overflow, rerouted-in,
dropped, and execution counts per expert. It checks top-k conservation,
execution plus drop, overflow equals reroute plus drop, and execution equals
retained plus rerouted-in. The deterministic reroute is greedy and is not
presented as globally optimal.

## Packed, padded, and four-slice alignment

Packed activation rows are T_valid = sum(batch_seq_lens). Padded mode reports
B * max(batch_seq_lens) and rectangular padding rows. Expert execution rows are
rounded independently to num_slices * m_align_slice using the pinned hardware
profile. Input padding and expert alignment waste are separate values.

Active routed weight bytes use the topology's W4A16 G128 scale accounting. The
field `active_routed_weight_bytes` covers routed experts across 27 MoE layers.
`active_weight_bytes_total` also includes fixed non-routed weights and the LM
head, while excluding embedding. These are active-weight shape estimates and
do not assert measured cache or DDR traffic.

## Optional routing-stats export

The `--export-routing-stats` option requires 27 layers, equal sequence lengths and zero
dropped assignments. It writes routing_dataset.json with source=synthetic,
split=test, zero correction bias and the actual per-token expert choices after
any deterministic rerouting. Reimport verifies choices against histograms.
Other scenarios remain valid analyses but are rejected for export with an
explicit diagnostic.
