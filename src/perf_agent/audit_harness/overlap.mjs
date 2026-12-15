import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const root = process.argv[2];
const {loadCanvasEngine, resolveConfig} = await import(pathToFileURL(resolve(root, 'audit/canvas_engine.mjs')));
const engine = await loadCanvasEngine(resolve(root, 'engine/arch_engine.ts'));
const config = resolveConfig(engine, {EVAL_BASIS: 1, Slice_Num: 2, Core_Num: 1,
  WGT_BITS: 4, ACT_BITS: 16, OUT_BITS: 16, E2E_MODE: 1, QUANT_SCALE: 0});
const cases = JSON.parse(readFileSync(0, 'utf8'));
const cycles = cases.map(([m, k, n]) => engine.evalOp(config, {
  name: 'linear', block: 'tier0', scene: 'Prefill', is_mm: 1, op_type: 'gemm',
  occ: () => 1, m: () => m, k: () => k, n: () => n,
}, 'legacy').T_critical);
if (cycles.some(value => !Number.isFinite(value) || value <= 0)) throw Error('Invalid reference cycles');
process.stdout.write(JSON.stringify(cycles));
