# Compiler descriptor import

`perf-agent import-descriptors` reads the compiler's little-endian HSU command stream and writes a deterministic `compiler_mapping_plan.json` plus a SHA-256 artifact manifest. A successful import returns `result_verdict: PARTIAL`. The plan records recovered descriptor fields, per-write source offsets and supported memory paths. A single stream leaves `mapping_ir` null because one encoded tile does not define a graph-wide assignment.

## Supported input

The importer accepts the host-generated single-slice BF16 GEMM-L1 and GEMM-DDR pipelines from `ai_compiler-minicpm5` at commit `67197e4125a8fa0e7173502f6d90f235c7ae9150`. The L1 flow has two MDMA0 writes and one TAE0 MatMul. The DDR flow adds two initial LDMA0 loads and one final LDMA0 store. It checks each command word, eight-byte payload unit, padding, descriptor tiling, SET, START, engine ID, event dependencies and reserved descriptor bits. Unsupported instructions and descriptor modes stop the import with an `INVALID` diagnostic.

Hardware layout is bound to `hw_cfg` commit `783b5578f7718ab1a3d2bd39b99fb2851df2a0b5`. The specified Git checkout must have the pinned HEAD, and every consumed source file must byte-match the pinned commit object. The importer cross-checks generated LDMA, MDMA and TAE headers against CSV register snapshots and parses the pinned address map. An optional compiler checkout is checked against its pinned revision and the stream-view, HSU-format, LDMA and encoder source files used as evidence.

## Reproduce the captured example

Set `COMPILER_ROOT` to the root of a checkout at the compiler revision above. Run these commands from the performance agent root to build and run the host encoder in a temporary directory.

```sh
export HW_CFG_ROOT="$(realpath ../hw_cfg_gerrit_work)"
export PYTHONDONTWRITEBYTECODE=1
BUILD="$(mktemp -d)"
cmake -S "$COMPILER_ROOT/assembler" -B "$BUILD"
cmake --build "$BUILD" --target gemm_l1_encode_example --parallel 4
ASSEMBLER_EXAMPLES_OUTS="$BUILD/out" "$BUILD/bin/gemm_l1_encode_example"
sha256sum "$BUILD/out/gemm_l1_command.bin"
```

The captured 760-byte stream has SHA-256 `3a30712d04d7eff2afd22f0533e7f5e2407a6823e7af23dd6f7aa35bd77bf631`. For a previously captured binary, supply its path to `--input` and omit the optional `--compiler-dir` when the pinned source checkout is unavailable. The CLI checks reference sources and records that it cannot verify binary build provenance from stream bytes alone.

The DDR example is a captured 1216-byte stream with SHA-256 `2edf1b768be75b1c13feaacccae68a3f1cb91407b9f7a710b8728275160c2f6f`. The recovered descriptor order is LDMA0, LDMA0, MDMA0, MDMA0, TAE0, LDMA0. The importer reports load/store addresses and dependency counters. A `compiler_context.v1` JSON can bind an operator ID, descriptor IDs, tile geometry, slice/core assertions, the LDMA DDR region value and declared ESU state to this stream SHA-256. These values remain assertions until runtime trace contents are independently checked.

```sh
.venv/bin/perf-agent import-descriptors \
  --input "$BUILD/out/gemm_l1_command.bin" \
  --hw-cfg-dir "$HW_CFG_ROOT" \
  --hw-cfg-commit 783b5578f7718ab1a3d2bd39b99fb2851df2a0b5 \
  --compiler-dir "$COMPILER_ROOT" \
  --out-dir "$BUILD/plan"
```

The example encodes a 64 × 64 × 128 BF16 tile, two 16 KiB L1-to-L0 transfers with 64 KiB L0 allocations, an 8 KiB L1 output, and the TAE wait for ESU counter 6 to reach two. Dimensions, addresses, descriptor IDs and counter index are decoded from the stream. The example assumes an initial counter value of zero and exclusive counter use. The stream does not clear or inspect the initial counter. HSU Wait alone does not establish that all engines retired.

## What remains partial

The binaries have no whole-graph op IDs, outer M/N/K tiling, graph-wide four-slice placement or independently verified runtime ESU initialization trace. DDR descriptor addresses and one tile refill/store schedule can be decoded, but that is not a full graph schedule. Those remaining blockers are listed in `missing_for_complete_mapping_ir`. The compiler example validates register values on the host and states that NPU execution has not been verified. Importing its binary therefore does not establish a measured cycle count or a complete production compiler/performance-model loop.

The current descriptor snapshot contains an old address-origin phrase in the TAE `act_src_base` description. Address checks use the pinned `address_map.csv` and `hardware_spec_0x0001_0001.h`, which agree with the binary's slice-zero L0 base at `0x100000`. The discrepancy is included in `source_conflicts` in each plan.

## Regressions

`tests/test_compiler_descriptor.py` checks the 760-byte L1 fixture and the 1216-byte DDR fixture against their SHA-256 values, decoded fields, source pins and malformed-input rejection. Synthetic byte mutations test unsupported boundaries. They are separate from captured binaries and are not described as compiler-generated streams.

## Multi-operator graph manifest

When more than one command stream is available, `import-descriptors` also accepts `--manifest graph.json`. The manifest uses `schema_version: "compiler_graph_manifest.v1"`, a non-empty `graph_id`, and an `operators` array whose entries contain a unique `op_id`, a relative `stream_path`, and the SHA-256 of that stream. An entry may include a relative `context_path` for hash-bound `compiler_context.v1` assertions. Paths cannot escape the manifest directory, duplicate IDs are rejected, and every stream is decoded by the same pinned descriptor validator. The aggregate is written as `compiler_graph_mapping_plan.json`.

The graph result reports operator and edge coverage, observed stream slices, and every stream hash verification. `graph_complete: true` is retained as a declaration. It does not certify complete MappingIR. Graph-wide tiling, four-slice placement, inter-operator scheduling, runtime counter initialization and retirement remain unverified, so a successfully decoded manifest remains `PARTIAL`. A context's `whole_graph` and runtime fields are declarations bound to a stream hash. They are never promoted to independent verification without an external graph or runtime evidence artifact.

Pass `--workload` or its `--workload-ir` alias with a manifest to bind every manifest operator to an explicit WorkloadIR document. The binding checks the canonical WorkloadIR schema, exact operator IDs and order, dense batch-1 BF16 TAE MatMul semantics, one encoded slice per operator, dimensions, parameter counts and the expected total. Every WorkloadIR edge must match the manifest producer, consumer and tensor identity. The edge checks compare the producer's actual output address, consumer activation address and payload bytes. L1 edges require the resident buffer to match exactly. DDR edges require the materialized store and next load endpoints to match exactly. Unsupported copies, staging, reductions, multiple activation inputs, cycles, reversed order and overwritten producer buffers are rejected.

The bound graph writes three deterministic files under `--out-dir`. `compiler_graph_mapping_plan.json` contains the aggregate evidence, `workload_ir.json` is the canonical validated WorkloadIR copy, and `mapping_ir.json` is the schema-validated sidecar generated from the decoded streams. `artifact_manifest.json` records SHA-256 digests for all files. `coverage.mapping_ir_generated` and `coverage.mapping_ir_schema_validated` describe this generation. `coverage.mapping_ir_verified` remains false because descriptor bytes cannot prove production placement, execution or measured performance.

Use a manifest with `0` as its only expected slice, or omit `expected_active_slices`. Supply a matching WorkloadIR file in the same invocation.

```sh
.venv/bin/perf-agent import-descriptors \
  --manifest /path/to/graph.json \
  --workload-ir /path/to/workload_ir.json \
  --hw-cfg-dir ../hw_cfg_gerrit_work \
  --hw-cfg-commit 783b5578f7718ab1a3d2bd39b99fb2851df2a0b5 \
  --out-dir /tmp/compiler_graph_plan
```

The manifest's `stream_sha256` values and the workload's buffer addresses are source-bound inputs. A successful graph bind still reports `PARTIAL`. The sidecar represents only the streams that were decoded at slice 0. It does not estimate single-slice timing and it does not claim the production core's four-slice MappingIR.

The following example declares four expected slices for manifest-only aggregation. Binding a WorkloadIR to this declaration would fail because the streams cover only slice 0.

```json
{
  "schema_version": "compiler_graph_manifest.v1",
  "graph_id": "mini_block_0",
  "expected_active_slices": [0, 1, 2, 3],
  "operators": [
    {"op_id": "linear_q", "stream_path": "q.bin", "stream_sha256": "<64 hex>"},
    {"op_id": "linear_k", "stream_path": "k.bin", "stream_sha256": "<64 hex>"}
  ],
  "edges": [{"producer": "linear_q", "consumer": "linear_k", "tensor_id": "q_out"}]
}
```
