"""JSON Schema Draft 2020-12 contract tests for all 4 core IRs + RunManifest (Section 3.3 / 4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from perf_agent.adapters.hw_cfg_adapter import load_hardware_performance_ir
from perf_agent.ir.base import QuantFormat, ResidencyState, RunMode, SolverMode
from perf_agent.ir.mapping import MappingIR, OperatorMapping
from perf_agent.ir.schema_validator import (
    DRAFT_2020_12_META_URI,
    SCHEMA_FILES,
    load_ir_schema,
    validate_against_schema,
)
from perf_agent.ir.workload import (
    make_q_gate_proj_workload,
    make_two_op_subgraph_workload,
)
from perf_agent.orchestrator.runner import run_perf_analysis

try:
    import jsonschema  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    jsonschema = None


class TestJsonSchemasDraft202012(unittest.TestCase):
    def setUp(self) -> None:
        self.hw = load_hardware_performance_ir()

    def _assert_artifact_valid(self, schema_name: str, payload: object) -> None:
        schema = load_ir_schema(schema_name)
        self.assertEqual(schema.get("$schema"), DRAFT_2020_12_META_URI)
        stdlib_errors = validate_against_schema(payload, schema)
        self.assertEqual(
            stdlib_errors,
            [],
            f"Stdlib validator failed for {schema_name}: {stdlib_errors[:5]}",
        )
        if jsonschema is not None:
            jsonschema.Draft202012Validator.check_schema(schema)
            validator = jsonschema.Draft202012Validator(schema)
            js_errors = [f"{list(e.path)}: {e.message}" for e in validator.iter_errors(payload)]
            self.assertEqual(
                js_errors,
                [],
                f"jsonschema Draft202012Validator failed for {schema_name}: {js_errors[:5]}",
            )

    def test_all_5_schemas_are_valid_draft_2020_12_and_validate_live_bundles(self) -> None:
        """All 4 core IR JSONs + RunManifest from COMPLETE, PARTIAL, and INVALID runs pass Draft 2020-12."""
        wl_complete = make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_RAW)
        m_complete = MappingIR(
            mapping_id="m_complete",
            solver_mode=SolverMode.PHYSICS_STRICT,
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        wl_partial = make_two_op_subgraph_workload(
            seq_len=128,
            quant_format=QuantFormat.W4A16_G128_SCALE,
            residency_state=ResidencyState.RESIDENT_L1,
            include_tbd_vae=True,
        )
        m_partial = MappingIR(
            mapping_id="m_partial",
            operator_mappings=tuple(OperatorMapping(op_id=op.op_id) for op in wl_partial.operators),
        )
        m_invalid = MappingIR(
            mapping_id="m_invalid",
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=128, l0_tile_n=256),),
        )

        cases = [
            ("complete", wl_complete, m_complete, RunMode.OFFICIAL),
            ("partial", wl_partial, m_partial, RunMode.OFFICIAL),
            ("invalid", wl_complete, m_invalid, RunMode.OFFICIAL),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for label, wl, mp, mode in cases:
                out_dir = Path(tmp) / label
                run = run_perf_analysis(
                    workload=wl,
                    hw=self.hw,
                    mapping=mp,
                    run_mode=mode,
                    store_root=Path(tmp) / f"store_{label}",
                    output_dir=out_dir,
                )
                self.assertIsNotNone(run.bundle)
                for schema_name in SCHEMA_FILES:
                    artifact_path = out_dir / f"{schema_name}.json"
                    self.assertTrue(artifact_path.exists(), f"Missing {artifact_path}")
                    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
                    self._assert_artifact_valid(schema_name, payload)

    def test_schema_rejects_missing_required_fields_bad_enums_and_extra_keys(self) -> None:
        """Negative contract tests: corrupted IR payloads must be rejected by both stdlib and jsonschema."""
        wl_schema = load_ir_schema("workload_ir")
        bad_wl = {"workload_id": "x", "execution_phase": "bogus_phase"}
        self.assertTrue(len(validate_against_schema(bad_wl, wl_schema)) > 0)

        rm_schema = load_ir_schema("run_manifest")
        bad_rm = {"run_id": "r1", "unexpected_extra": 123}
        self.assertTrue(len(validate_against_schema(bad_rm, rm_schema)) > 0)

        if jsonschema is not None:
            self.assertFalse(jsonschema.Draft202012Validator(wl_schema).is_valid(bad_wl))
            self.assertFalse(jsonschema.Draft202012Validator(rm_schema).is_valid(bad_rm))

    def test_tier_c_partial_missing_placeholders_validate_cleanly(self) -> None:
        """P2-3: Tier C PARTIAL delivery bundles with {"missing": true} placeholders satisfy Draft 2020-12."""
        wl = make_q_gate_proj_workload(seq_len=128, quant_format=QuantFormat.W4A16_RAW)
        mp = MappingIR(
            mapping_id="m_tier_c",
            operator_mappings=(OperatorMapping(op_id="op_q_gate_proj", l1_tile_n=1024, l0_tile_n=128),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for label, cur_wl, cur_hw in (
                ("missing_wl", None, self.hw),
                ("missing_hw", wl, None),
            ):
                out_dir = Path(tmp) / label
                run = run_perf_analysis(
                    workload=cur_wl,
                    hw=cur_hw,
                    mapping=mp,
                    run_mode=RunMode.OFFICIAL,
                    store_root=Path(tmp) / f"store_{label}",
                    output_dir=out_dir,
                )
                self.assertIsNotNone(run.bundle)
                for schema_name in SCHEMA_FILES:
                    payload = json.loads((out_dir / f"{schema_name}.json").read_text(encoding="utf-8"))
                    self._assert_artifact_valid(schema_name, payload)

        # Invalid missing placeholders must still be rejected
        for sname in ("workload_ir", "hardware_performance_ir"):
            schema = load_ir_schema(sname)
            for bad_placeholder in ({"missing": False}, {"missing": True, "extra": 1}):
                self.assertTrue(len(validate_against_schema(bad_placeholder, schema)) > 0)
                if jsonschema is not None:
                    self.assertFalse(jsonschema.Draft202012Validator(schema).is_valid(bad_placeholder))


if __name__ == "__main__":
    unittest.main()
