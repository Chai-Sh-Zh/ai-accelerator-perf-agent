"""Reporting and Gate 1/3 verification exports."""

from perf_agent.reporting.gate_verifier import (
    ALLOWED_SOFTWARE_ACTION_TYPES,
    build_deterministic_narrative,
    extract_numeric_claims,
    verify_gate1_zero_llm_math,
    verify_gate3_narrative,
)
from perf_agent.reporting.renderer import render_analysis_html, render_summary_markdown

__all__ = [
    "ALLOWED_SOFTWARE_ACTION_TYPES",
    "build_deterministic_narrative",
    "extract_numeric_claims",
    "render_analysis_html",
    "render_summary_markdown",
    "verify_gate1_zero_llm_math",
    "verify_gate3_narrative",
]
