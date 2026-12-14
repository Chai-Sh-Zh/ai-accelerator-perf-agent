# AI Accelerator Perf Agent (`perf_agent`)

Deterministic-first, physics-anchored performance modeling and calibration system for **`NPU-A1-Typical-4Slice`** (`0x0001'0001` @ `1.0 GHz`) and **`MiniCPM5-15B-A2.5B`** (W4A16).

## Phase 1A Core Capabilities

- **Zero Node.js / Pure Python 3.10+ Production Monolith**: Zero mandatory third-party runtime dependencies; optional `PyYAML` supported.
- **Authoritative `hw_cfg` C++17 Adapter**: Parses pinned `ai_soc/hw_cfg` Commit `783b5578f7718ab1a3d2bd39b99fb2851df2a0b5` (`hardware_spec*.h`, `hw_cfg.h`, `address_map.csv`) with bundled byte-identical offline snapshot (`configs/hw_cfg_snapshot/`) and 3-track parameter isolation (`theoretical_peak`, read-only `configured_spec`, `measured_effective`).
- **Four Core IRs + SQLite Content-Addressed Store**: `WorkloadIR`, `HardwarePerformanceIR`, `MappingIR`, `ResultEvidenceIR`, and `RunManifest` with canonical JSON and bit-exact SHA-256 reproducibility.
- **Deterministic Analytical Engine**:
  - Three-layer Graham lower bounds (`T_phys_abs_lb <= T_lb(pi) <= T_pred`) + Roofline ridge points + `S` hiding line with denominator singularity guard;
  - Dual-mode nested L1/L0 tile pipeline (`v6-compat` + `physics-strict`), shared R+W DDR/L1 bus contention, Little's Law DDR 1024c latency with 2 cold-fetch predicates, Scale SRAM (`32 KiB` / `16 KiB WGT`) & L1/L0 capacity budgets, mixed-precision dual MAC utilization (`eta_eff`, `eta_exec`, non-MAC `N/A`);
  - 100% conservative 7-step ordered waterfall + non-additive counterfactual marginal sensitivity.
- **Bounded 8-State FSM & Gates 1–4**: `max_revisions=2`, direct `PARTIAL`/`INVALID` pass-through to `Delivering`, `run_mode ∈ {official, scenario}` TBD governance, and deterministic `summary.md` + 100% offline interactive `analysis.html`.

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
