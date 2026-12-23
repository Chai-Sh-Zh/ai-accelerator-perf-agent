"""Resource, causality and traffic regressions for Phase 2."""
import math
import unittest
from dataclasses import replace

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.engine.coarse_des import DESTask, schedule_workload, simulate_tasks
from perf_agent.engine.sensitivity import SCENARIO_OVERRIDES
from perf_agent.engine.tile_pipeline import solve_workload
from perf_agent.ir.base import ColdFetchReason, EngineType, EvidenceRegistry, RunMode
from perf_agent.ir.mapping import MappingIR
from perf_agent.ir.workload import make_two_op_subgraph_workload


class CoarseDESTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw = load_hardware_performance_ir()

    def test_g2_fifo_blocked_by_unready_head(self):
        tasks = [DESTask('load', EngineType.LDMA0, 15),
                 DESTask('matmul', EngineType.TAE, 10, ('load',)),
                 DESTask('dot', EngineType.DVE, 5),
                 DESTask('nonlinear', EngineType.VAE, 25)]
        result = simulate_tasks(tasks, self.hw)
        self.assertEqual(result, simulate_tasks(tasks, self.hw))
        self.assertEqual(result.makespan, 30)
        self.assertEqual(result.critical_path, ('load', 'matmul', 'dot'))
        by_id = {e.op_id: e for e in result.events}
        self.assertEqual(by_id['dot'].start, 25)
        # The VAE completes at the same time but never held the G2 engine.
        self.assertEqual(by_id['dot'].blocked_by, 'matmul')
        self.assertFalse(by_id['nonlinear'].critical)

    def test_generic_dve_shares_g2_with_generic_tae(self):
        result = simulate_tasks([DESTask('tae', EngineType.TAE, 7),
                                 DESTask('dve', EngineType.DVE, 3)], self.hw)
        self.assertEqual(result.makespan, 10)
        self.assertEqual(result.critical_path, ('tae', 'dve'))
        self.assertEqual(next(e for e in result.events if e.op_id == 'dve').start, 7)

    def test_non_g2_fifo_blocks_then_releases_different_engines_together(self):
        result = simulate_tasks([DESTask('scores', EngineType.VAE, 12),
                                 DESTask('gather', EngineType.LDMA0, 4, ('scores',)),
                                 DESTask('copy', EngineType.LDMA1, 8)], self.hw)
        self.assertEqual(result.makespan, 20)
        self.assertEqual(result.critical_path, ('scores', 'copy'))
        self.assertEqual([e.start for e in result.events], [0, 12, 12])

    def test_esu_uses_counter_count_and_flash_bypass(self):
        full = DESTask('full', EngineType.TAE, 12, esu_counters=16)
        normal = DESTask('normal', EngineType.VAE, 6, esu_counters=1)
        result = simulate_tasks([full, normal], self.hw)
        self.assertEqual(result.makespan, 18)
        self.assertEqual(result.critical_path, ('full', 'normal'))
        self.assertEqual(simulate_tasks([full, replace(normal, vae_mode=5)], self.hw).makespan, 12)
        with self.assertRaisesRegex(ValueError, 'ESU capacity'):
            simulate_tasks([replace(full, esu_counters=17)], self.hw)

    def test_shared_ddr_and_l1_free_on_transfer_end(self):
        bw = self.hw.configured_spec.l1_bw_bytes * self.hw.active_eta_l1
        work = [DESTask('load', EngineType.LDMA0, 20, ddr_read_bytes=128, l1_bytes=bw),
                DESTask('store', EngineType.LDMA1, 0, ddr_write_bytes=128 * 3, l1_bytes=bw * 3)]
        result = simulate_tasks(work, self.hw)
        self.assertEqual((result.ddr_read_bytes, result.ddr_write_bytes), (128, 384))
        self.assertEqual(result.l1_bytes, 4 * bw)
        self.assertEqual(result.makespan, 20)
        self.assertAlmostEqual(next(e.end for e in result.events if e.op_id == 'store'), 4)
        for bus in ('ddr_read_bytes', 'l1_bytes'):
            demand = {bus: 128 if bus.startswith('ddr') else bw}
            first = DESTask('x', EngineType.LDMA0, 0, **demand)
            second = DESTask('y', EngineType.LDMA1, 0, **demand)
            self.assertEqual(simulate_tasks([first, second], self.hw).makespan, 2)

    def test_cold_fetch_and_littles_law(self):
        stream = DESTask('load', EngineType.LDMA0, 0, ddr_read_bytes=512 * 1024)
        limited = replace(self.hw, tier_b_assumptions=replace(
            self.hw.tier_b_assumptions, ddr_n_outstanding_default=8, ddr_req_bytes_default=4096))
        self.assertEqual(simulate_tasks([stream], limited).makespan, 16384)
        cold = replace(stream, cold_fetch=ColdFetchReason.INDIRECT_DEREF_COLD_FETCH)
        self.assertEqual(simulate_tasks([cold], limited).makespan, 16384 + 1024)
        self.assertEqual(simulate_tasks([replace(cold, ddr_read_bytes=64)], limited).makespan, 1024)
        # An independent stream can occupy the bus during the first response latency.
        warm = DESTask('warm', EngineType.LDMA1, 0, ddr_read_bytes=32768)
        self.assertEqual(simulate_tasks([cold, warm], limited).makespan, 16384 + 1024)
        measured = replace(self.hw, measured_effective=replace(self.hw.measured_effective,
                                                               ddr_bw_eff_bytes=16))
        self.assertEqual(simulate_tasks([stream], measured).makespan, 32768)
        measured = replace(limited, measured_effective=replace(
            limited.measured_effective, ddr_latency_cycles=512))
        self.assertEqual(simulate_tasks([stream], measured).makespan, 8192)
        self.assertEqual(simulate_tasks([cold], measured).makespan, 8192 + 512)
        self.assertEqual(simulate_tasks([replace(cold, ddr_read_bytes=64)], measured).makespan, 512)
        self.assertEqual(measured.configured_spec.ddr_latency_cycles, 1024)

    def test_invalid_demands_cycles_and_fifo_deadlock(self):
        x = DESTask('x', EngineType.TAE, 1)
        for value in (-1, True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                replace(x, duration_cycles=value)
        for tasks in ([x, x], [replace(x, predecessors=('missing',))],
                      [replace(x, predecessors=('x',))],
                      [replace(x, predecessors=('y',)), DESTask('y', EngineType.DVE, 1)]):
            with self.assertRaises(ValueError):
                simulate_tasks(tasks, self.hw)
        self.assertEqual(simulate_tasks([], self.hw).makespan, 0)

    def test_workload_result_adapter_obeys_data_dependencies(self):
        workload = make_two_op_subgraph_workload(seq_len=64, include_tbd_vae=True)
        mapping = MappingIR(mapping_id='two')
        solution = solve_workload(workload=workload, hw=self.hw, mapping=mapping,
                                  run_mode=RunMode.SCENARIO, assumption_overrides=SCENARIO_OVERRIDES,
                                  registry=EvidenceRegistry())
        results = solution.operator_results
        des = schedule_workload(workload, self.hw, results, mapping)
        self.assertEqual(des.critical_path, tuple(op.op_id for op in workload.operators))
        self.assertEqual(des.events[0].end, des.events[1].start)
        self.assertEqual(des.ddr_read_bytes, sum(r.ddr_read_bytes for r in results))
        self.assertEqual(des.ddr_write_bytes, sum(r.ddr_write_bytes for r in results))
        self.assertEqual(des.l1_bytes, sum(r.traffic_ledger.l4_link_bytes['L1'] for r in results))
        with self.assertRaisesRegex(ValueError, 'one analytical result'):
            schedule_workload(workload, self.hw, results[:1])
