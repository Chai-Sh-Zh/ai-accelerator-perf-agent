"""Deterministic performance modeling engine exports."""

from perf_agent.engine.attribution import (
    build_counterfactual_marginal_sensitivity,
    build_recommended_profiling_counters,
    build_seven_step_waterfall,
    classify_primary_bottleneck,
)
from perf_agent.engine.conservation import ConservationValidator
from perf_agent.engine.legality import (
    BufferFootprint,
    LegalityChecker,
    LegalityResult,
    auto_retile_mapping,
    compute_op_buffer_footprint,
)
from perf_agent.engine.lower_bounds import (
    LittlesLawDdrResult,
    RooflineRidgePoint,
    SHidingLineResult,
    compute_littles_law_ddr_cycles,
    compute_roofline_ridge_point,
    compute_s_hiding_line_ddr,
    compute_s_hiding_line_l0,
    compute_three_layer_lower_bounds,
)
from perf_agent.engine.tile_pipeline import SubgraphSolveOutput, solve_workload

__all__ = [
    "BufferFootprint",
    "ConservationValidator",
    "LegalityChecker",
    "LegalityResult",
    "LittlesLawDdrResult",
    "RooflineRidgePoint",
    "SHidingLineResult",
    "SubgraphSolveOutput",
    "auto_retile_mapping",
    "build_counterfactual_marginal_sensitivity",
    "build_recommended_profiling_counters",
    "build_seven_step_waterfall",
    "classify_primary_bottleneck",
    "compute_littles_law_ddr_cycles",
    "compute_op_buffer_footprint",
    "compute_roofline_ridge_point",
    "compute_s_hiding_line_ddr",
    "compute_s_hiding_line_l0",
    "compute_three_layer_lower_bounds",
    "solve_workload",
]
