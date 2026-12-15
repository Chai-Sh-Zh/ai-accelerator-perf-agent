import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = process.argv[2];
const {loadCanvasEngine, resolveConfig} = await import(pathToFileURL(resolve(root, 'audit/canvas_engine.mjs')));
const engine = await loadCanvasEngine(resolve(root, 'engine/arch_engine.ts'),
  ['TAE_START_LAT', 'TAE_POST_LAT', 'TAE_RESP_LAT']);
const config = resolveConfig(engine, {EVAL_BASIS: 1, Slice_Num: 2, Core_Num: 1,
  WGT_BITS: 4, ACT_BITS: 16, OUT_BITS: 16, E2E_MODE: 1, QUANT_SCALE: 0});
// Export only shape-independent RTL inputs, before receiving any projections.
// Legacy auto Ktile_L0 uses an eight-pass streaming ring (evalGemmMode).
if (process.argv[3] === '--task-config') {
  process.stdout.write(JSON.stringify({
    positions: config.SP_LEN, l0_passes: config.Ktile_L0 || 8, l1_passes: config.Ktile_L1,
    odma_bw: config.ODMA_L1_BW_per_slice, dispatch: config.DESC_CFG_LAT,
    start: engine.TAE_START_LAT, mac: config.MAC_LAT, fetch: config.DATA_FETCH_LAT,
    post: engine.TAE_POST_LAT, response: engine.TAE_RESP_LAT,
  }));
} else {
const cases = JSON.parse(readFileSync(0, 'utf8'));
const measurements = cases.map(([m, k, n]) => {
  const op = {name: 'linear', block: 'tier0', scene: 'Prefill', is_mm: 1, op_type: 'gemm',
    occ: () => 1, m: () => m, k: () => k, n: () => n};
  const metrics = engine.evalOp(config, op, 'legacy');
  if (!Number.isFinite(metrics.T_critical) || metrics.T_critical <= 0) throw Error('Invalid reference cycles');
  return {total_cycles: metrics.T_critical, tae_cycles: metrics.T_TAE, mdma_cycles: metrics.T_MDMA,
    ddr_cycles: metrics.T_DDR, ideal_cycles: metrics.T_ideal, macs: metrics.macs_op,
    shape_mkn: [metrics.M, metrics.K, metrics.N], tiles_per_slice: metrics.N_desc, slice_split: metrics.slice_split,
    strategy: metrics.sched_strategy, act_reads: metrics.R_ACT_sched, weight_reads: metrics.R_WGT_sched,
    startup_cycles: metrics.T_startup, drain_cycles: metrics.T_drain,
    compute_cycles: metrics.T_compute, memory_cycles: metrics.T_memory,
    precision: metrics.precision_label, ddr_read_bytes: metrics.DDR_read_B, ddr_write_bytes: metrics.DDR_write_B};
});
process.stdout.write(JSON.stringify(measurements));
}
