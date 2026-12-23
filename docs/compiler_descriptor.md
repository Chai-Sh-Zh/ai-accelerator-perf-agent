# Compiler descriptor import

`perf-agent import-descriptors` reads the compiler's little-endian HSU command stream and writes a deterministic `compiler_mapping_plan.json` plus a SHA-256 artifact manifest. A successful import returns `result_verdict: PARTIAL`. The plan records recovered descriptor fields, per-write source offsets and supported memory paths. It leaves `mapping_ir` null because one encoded tile does not define a graph-wide assignment.

## Supported input

The importer accepts the host-generated single-slice BF16 GEMM-L1 pipeline from `ai_compiler-minicpm5` at commit `67197e4125a8fa0e7173502f6d90f235c7ae9150`. The flow has two MDMA0 writes from L1 to L0, a TAE0 MatMul from L0 to L1 and a final HSU Wait. It checks each command word, eight-byte payload unit, padding, descriptor tiling, SET, START, engine ID and reserved descriptor bits. Unsupported instructions and descriptor modes stop the import with an `INVALID` diagnostic.

Hardware layout is bound to `hw_cfg` commit `783b5578f7718ab1a3d2bd39b99fb2851df2a0b5`. The specified Git checkout must have the pinned HEAD, and every consumed source file must byte-match the pinned commit object. The importer cross-checks generated MDMA and TAE headers against CSV register snapshots and parses the pinned address map. An optional compiler checkout is checked against its pinned revision and the stream-view, HSU-format and encoder source files used as evidence.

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

The binary has no whole-graph op IDs, outer M/N/K tiling, global four-slice assignment, DDR materialization and refill schedule, or runtime ESU initialization trace. Those are listed in the plan's `missing_for_complete_mapping_ir` array. The compiler example validates register values on the host and states that NPU execution has not been verified. Importing its binary therefore does not establish a measured cycle count or a complete production compiler/performance-model loop.

The current descriptor snapshot contains an old address-origin phrase in the TAE `act_src_base` description. Address checks use the pinned `address_map.csv` and `hardware_spec_0x0001_0001.h`, which agree with the binary's slice-zero L0 base at `0x100000`. The discrepancy is included in `source_conflicts` in each plan.

## Regressions

`tests/test_compiler_descriptor.py` embeds the 760-byte stream produced by `gemm_l1_encode_example` and checks its SHA-256, decoded fields, stable serialization, pinned-source checks and malformed-input rejection. Synthetic byte mutations test unsupported boundaries. They are separate from the captured binary and are not described as compiler-generated streams.
