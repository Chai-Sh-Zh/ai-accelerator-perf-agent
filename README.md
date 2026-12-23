# AI Accelerator Perf Agent (`perf_agent`)

Deterministic-first, physics-anchored performance modeling and calibration system for **`NPU-A1-Typical-4Slice`** (`0x0001'0001` @ `1.0 GHz`) and **`MiniCPM5-15B-A2.5B`** (W4A16).

## Implemented milestones

The repository began with the deterministic Level 1 core and the MiniCPM5
analytical vertical slice. M2 scan/DES and M3 calibration, serving, model
ingestion, route capture, and bounded compiler-descriptor ingestion have since
been added to this repository. The evidence, finite scope and external
hardware acceptance gaps are recorded in
[docs/implementation-status.md](docs/implementation-status.md).

- Run the fixed 56-point Level 1 sweep with perf-agent sweep. Read
  [docs/m2_sweep.md](docs/m2_sweep.md) for grid semantics and timing.
- Normalize and review independent traces with perf-agent calibrate, or inspect
  explicitly synthetic / inference routing through routing-stats. Routing CLI
  boundaries are documented in [docs/routing.md](docs/routing.md).
- Explore deterministic Zipf/Dirichlet or balanced MoE shape scenarios with
  perf-agent routing-scenarios. This command reports capacity, drop/reroute,
  packed-versus-padded, and four-Slice alignment assumptions. Its synthetic
  rows are analytical evidence and are never hardware measurements. See
  [docs/routing_scenarios.md](docs/routing_scenarios.md).
- Run finite request arrival scenarios with perf-agent serve, and inspect
  supported local HF/ONNX metadata with perf-agent ingest-model. See
  [docs/M3_SERVING_MODEL_INGEST.md](docs/M3_SERVING_MODEL_INGEST.md).
- Import the supported pinned compiler command-stream slice with
  perf-agent import-descriptors. An explicit WorkloadIR can bind supported
  single-slice BF16 graph edges and generate schema-validated MappingIR.
  The mapping remains partial. See
  [docs/compiler_descriptor.md](docs/compiler_descriptor.md).
- Apply approved Tier 1 calibration to run, routing predictions and the fixed
  sweep, with hardware identity and cache-regime checks. Independent process
  replay accepts explicit routing, calibration and model inputs. The MiniCPM5
  audit harness can replay all 264 cases and verify saved reports. See
  [docs/calibration.md](docs/calibration.md) and
  [docs/replay-audit.md](docs/replay-audit.md).

Predictions remain scenario/extrapolated until independent RTL or silicon
measurements validate the relevant workloads. Synthetic routing and Tier 0
reference alignment do not establish hardware accuracy.

## Phase 1A Core Capabilities

- **Zero Node.js / Pure Python 3.10+ Production Monolith**: Frozen-dataclass IR core + 5 formal JSON Schema Draft 2020-12 contracts (`schemas/*.schema.json`) + Jinja2 templates (`src/perf_agent/reporting/templates/*.j2`) with zero-crash stdlib fallback when Jinja2/PyYAML/jsonschema are absent.
- **Authoritative `hw_cfg` C++17 Adapter**: Parses pinned `ai_soc/hw_cfg` Commit `783b5578f7718ab1a3d2bd39b99fb2851df2a0b5` (`hardware_spec*.h`, `hw_cfg.h`, `address_map.csv`) with bundled byte-identical offline snapshot (`configs/hw_cfg_snapshot/`) and 3-track parameter isolation (`theoretical_peak`, read-only `configured_spec`, `measured_effective`).
- **Four Core IRs + Formal Draft 2020-12 Schemas + SQLite Content-Addressed Store**: `WorkloadIR`, `HardwarePerformanceIR`, `MappingIR`, `ResultEvidenceIR`, and `RunManifest` backed by canonical JSON, Draft 2020-12 JSON Schema validation (`src/perf_agent/ir/schema_validator.py`), and bit-exact SHA-256 reproducibility.
- **Deterministic Analytical Engine**:
  - Three-layer Graham lower bounds (`T_phys_abs_lb <= T_lb(pi) <= T_pred`) + Roofline ridge points + `S` hiding line with denominator singularity guard;
  - Dual-mode nested L1/L0 tile pipeline (`v6-compat` + `physics-strict`), shared R+W DDR/L1 bus contention, Little's Law DDR 1024c latency with 2 cold-fetch predicates, Scale SRAM (`32 KiB` / `16 KiB WGT`) & L1/L0 capacity budgets, mixed-precision dual MAC utilization (`eta_eff`, `eta_exec`, non-MAC `N/A`);
  - 100% conservative 7-step ordered waterfall + non-additive counterfactual marginal sensitivity.
- **Bounded 8-State FSM & Gates 1–4**: `max_revisions=2`, direct `PARTIAL`/`INVALID` pass-through to `Delivering`, `run_mode ∈ {official, scenario}` TBD governance, and deterministic Jinja2-rendered `summary.md` + 100% offline interactive `analysis.html`.

## Architecture Decision Record (ADR-M1a): Tech Stack

M1a formally adopts **`frozen dataclass` + 5 JSON Schema Draft 2020-12 contracts + Jinja2** on **Python `>=3.10`** (rather than requiring Pydantic v2 in the core solver):

1. **Immutable Core IR (`frozen dataclass`)**: Guarantees compile-time/runtime immutability of Track 2 (`ConfiguredSpecTrack`) and all 4 IRs with zero third-party serialization overhead or binary wheel constraints in air-gapped environments.
2. **Formal Machine-Checkable Contracts (5 Draft 2020-12 JSON Schemas)**: `schemas/{workload_ir,hardware_performance_ir,mapping_ir,result_evidence_ir,run_manifest}.schema.json` enforce strict external schema contracts (`additionalProperties: false`, explicit enums/bounds, and `oneOf` Tier C missing placeholders), verifiable both by the built-in zero-dependency stdlib validator (`perf_agent.ir.schema_validator`) and by `jsonschema.Draft202012Validator`.
3. **Template-First Deterministic Rendering (Jinja2 + Safe Stdlib Fallback)**: `perf_agent.reporting.renderer` renders `summary.md.j2` and `analysis.html.j2` (`autoescape=True`, zero external CDN) via `Jinja2>=3.1` when installed, and transparently degrades to an equivalent pure-stdlib renderer with identical structure, XSS escaping, and deterministic SHA-256 when Jinja2 is unavailable.
4. **Deferred Boundary Evaluation**: Introducing Pydantic v2 at external ingestion/API boundaries remains an optional future evaluation item if later phases (M2/M3) add complex external configuration APIs.

## Quick Start

```bash
# Run full automated test suite (no external test runner required)
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_*.py' -v

# Run static lint check
ruff check src tests

# Verify live hw_cfg parity and 51-test baseline
PYTHONPATH=src python3 -m perf_agent verify-hw-cfg \
  --hw-cfg-dir /path/to/hw_cfg \
  --run-check-sh

# Run canonical Phase 1A W4A16 q_gate_proj analysis
PYTHONPATH=src python3 -m perf_agent run \
  --workload q_gate_proj --seq-len 256 --quant W4A16_G128_SCALE \
  --solver physics-strict --mode official --out-dir ./runs/q_gate_proj
```
