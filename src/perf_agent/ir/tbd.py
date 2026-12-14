"""Single source of truth mapping IR operator/mapping attributes to pending TBD items (Section 2.3 & 8.1)."""

from __future__ import annotations

from perf_agent.ir.base import EngineType, QuantFormat
from perf_agent.ir.mapping import OperatorMapping
from perf_agent.ir.workload import OperatorNode

TBD_ENGINE_TO_ITEM: dict[EngineType, str] = {
    EngineType.DVE: "TBD-DVE-SPEC",
    EngineType.VAE: "TBD-VAE-SPEC",
    EngineType.TRANS: "TBD-TRANS-BW",
    EngineType.RVV: "TBD-RVV-ABI",
}

TBD_ITEM_TO_OVERRIDE_KEY: dict[str, str] = {
    "TBD-DVE-SPEC": "dve_peak_macs_per_cycle",
    "TBD-VAE-SPEC": "vae_elem_per_cycle_per_slice",
    "TBD-TRANS-BW": "trans_l1_bw_bytes",
    "TBD-RVV-ABI": "rvv_fallback_cycles",
    "CONFLICT-MDMA-DATA-BUF": "mdma_data_buf_bytes",
    "TBD-W4A16-G128-BLOCK-QUANT": "w4a16_g128_block_quant_restriction",
}


def resolve_operator_tbd_item_ids(
    op: OperatorNode,
    om: OperatorMapping | None = None,
) -> tuple[str, ...]:
    """Single source of truth for all pending TBD/CONFLICTED items touched by an operator and its mapping."""
    ids: list[str] = []
    for tid in op.tbd_item_ids:
        if tid not in ids:
            ids.append(tid)
    auto_id = TBD_ENGINE_TO_ITEM.get(op.engine_hint)
    if auto_id and auto_id not in ids:
        ids.append(auto_id)
    if op.quant_format == QuantFormat.W4A16_G128_SCALE:
        uses_contested_feature = (
            True if om is None else (om.mdma_broadcast or om.tiny_mode_enabled or om.mdma_bwp_en)
        )
        if uses_contested_feature and "TBD-W4A16-G128-BLOCK-QUANT" not in ids:
            ids.append("TBD-W4A16-G128-BLOCK-QUANT")
    return tuple(ids)
