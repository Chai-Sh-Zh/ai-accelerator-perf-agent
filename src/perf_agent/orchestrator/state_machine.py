"""Strict 8-state bounded finite state machine (Section 3.2)."""

from __future__ import annotations

from perf_agent.ir.base import ResultVerdict, StateName
from perf_agent.ir.result_evidence import StateTransitionRecord


class IllegalStateTransitionError(RuntimeError):
    """Raised on any attempt to violate the 8-state bounded FSM transition table."""


_ALLOWED_TRANSITIONS: dict[StateName, frozenset[StateName]] = {
    StateName.CREATED: frozenset({StateName.PLANNING, StateName.TERMINATED}),
    StateName.PLANNING: frozenset({StateName.WAITING_FOR_INPUT, StateName.EXECUTING, StateName.TERMINATED}),
    StateName.WAITING_FOR_INPUT: frozenset({StateName.PLANNING, StateName.DELIVERING, StateName.TERMINATED}),
    StateName.EXECUTING: frozenset({StateName.VALIDATING, StateName.TERMINATED}),
    StateName.VALIDATING: frozenset({StateName.DELIVERING, StateName.REVISING, StateName.TERMINATED}),
    StateName.REVISING: frozenset({StateName.EXECUTING, StateName.VALIDATING, StateName.DELIVERING, StateName.TERMINATED}),
    StateName.DELIVERING: frozenset({StateName.TERMINATED}),
    StateName.TERMINATED: frozenset(),
}


class BoundedOrchestratorFSM:
    """Enforces the exact 8-state lifecycle, max_revisions=2 convergence, and PARTIAL/INVALID pass-through."""

    MAX_REVISIONS: int = 2

    def __init__(self, *, max_revisions: int = 2) -> None:
        if max_revisions < 0 or max_revisions > self.MAX_REVISIONS:
            raise ValueError(f"max_revisions must be in [0, {self.MAX_REVISIONS}], got {max_revisions}")
        self.max_revisions = max_revisions
        self.state: StateName = StateName.CREATED
        self.revision: int = 0
        self.verdict: ResultVerdict | None = None
        self._trace: list[StateTransitionRecord] = []

    @property
    def trace(self) -> tuple[StateTransitionRecord, ...]:
        return tuple(self._trace)

    @property
    def can_revise(self) -> bool:
        return self.revision < self.max_revisions

    @property
    def is_terminal(self) -> bool:
        return self.state == StateName.TERMINATED

    def transition(self, target: StateName, reason: str, *, verdict: ResultVerdict | None = None) -> None:
        if target not in _ALLOWED_TRANSITIONS[self.state]:
            raise IllegalStateTransitionError(
                f"Illegal transition {self.state.value} -> {target.value} (reason={reason!r})"
            )
        if target == StateName.REVISING:
            if not self.can_revise:
                raise IllegalStateTransitionError(
                    f"Cannot enter Revising: revision ({self.revision}) reached max_revisions ({self.max_revisions})"
                )
            self.revision += 1

        if target == StateName.TERMINATED:
            if verdict is None:
                raise IllegalStateTransitionError("Transition to Terminated requires an explicit ResultVerdict")
            self.verdict = verdict

        rec = StateTransitionRecord(
            step=len(self._trace) + 1,
            from_state=self.state,
            to_state=target,
            reason=reason,
            revision=self.revision,
        )
        self._trace.append(rec)
        self.state = target

    def fail(self, reason: str) -> None:
        if self.state != StateName.TERMINATED:
            self.transition(StateName.TERMINATED, reason, verdict=ResultVerdict.FAILED)

    def cancel(self, reason: str = "User cancelled execution") -> None:
        if self.state != StateName.TERMINATED:
            self.transition(StateName.TERMINATED, reason, verdict=ResultVerdict.CANCELLED)
