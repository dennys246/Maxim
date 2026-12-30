"""The planning-failure budget (bugs ledger D13): bounded retries for a planning turn that failed, moved out of
``LoopController`` (B2 #1352).

A planning submit that ends in parse failure, an invalid response, a dropped proposal, or a silently-expired await
window must LOUDLY reschedule or abort, never fall through to idle (the D13 livelock). ``PlanningBudget`` only
decides; the caller does the logging and requeueing (``runtime/loop_controller.py::_handle_planning_failure``).

``LoopController`` composes one and keeps ``record_planning_failure`` & co. as the call path (they delegate), with
its old attributes (``planning_failure_streak``, ``planning_retry_limit``, ...) as properties over this object, so a
per-instance ``ctrl.planning_retry_limit = 0`` still takes effect.

Also here: which proposals a loop drops unexecuted and how each drop is classified (``proposal_is_dropped``,
``classify_dropped``), moved out of ``runtime/sim_adapter.py::SimulationAdapter.should_skip_fallback_proposal`` and
``runtime/loop_intake.py::_drop_skipped_fallback``, so a drop is rescheduled under the same reason and abort status in
both loops.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from maxim.simulation.sinks import LLM_UNAVAILABLE
from maxim.turn.fallback import LOST_REPLY_REASONING

#: Planning failures a turn may retry before the budget is spent (the fourth failure in a row exhausts it).
PLANNING_RETRY_LIMIT: int = 3

#: Worker-transport failures (a job that could not run or publish) retried before ``worker_unavailable``.
PLANNING_TRANSPORT_RETRY_LIMIT: int = 3

#: The exhausted status a fresh (or reset) budget reports.
DEFAULT_EXHAUSTED_STATUS: str = "llm_wedged"


class PlanningBudget:
    """The D13 bounded-retry state machine for failed planning turns (mutable, one per loop).

    Two streaks share ONE latch: a model-planning failure streak (``failure_streak`` against ``retry_limit``) and a
    worker-transport streak (``transport_streak`` against ``transport_limit``). Whichever spends its budget first
    latches ``exhausted`` with its status and reason; until a reset, every later failure answers
    ``"already_exhausted"`` and the first status and reason stay.
    """

    __slots__ = (
        "failure_streak",
        "retry_limit",
        "transport_streak",
        "transport_limit",
        "exhausted",
        "exhausted_status",
        "exhausted_reason",
    )

    def __init__(
        self,
        *,
        retry_limit: int = PLANNING_RETRY_LIMIT,
        transport_limit: int = PLANNING_TRANSPORT_RETRY_LIMIT,
    ) -> None:
        self.failure_streak: int = 0
        self.retry_limit: int = retry_limit
        self.transport_streak: int = 0
        self.transport_limit: int = transport_limit
        self.exhausted: bool = False
        self.exhausted_status: str = DEFAULT_EXHAUSTED_STATUS
        self.exhausted_reason: str = ""

    def record_failure(self, *, reason: str, exhausted_status: str = DEFAULT_EXHAUSTED_STATUS) -> str:
        """One failed planning turn.

        Returns:
            ``"retry"`` — within budget; the caller requeues the request and re-stamps its submit time.
            ``"exhausted"`` — this failure spent the budget; the caller emits the loud abort. ``exhausted``
            latches True.
            ``"already_exhausted"`` — the budget was already spent; the caller must not retry or re-log.
        """
        if self.exhausted:
            return "already_exhausted"
        self.failure_streak += 1
        if self.failure_streak > self.retry_limit:
            self.exhausted = True
            self.exhausted_status = exhausted_status
            self.exhausted_reason = reason
            return "exhausted"
        return "retry"

    def record_transport_failure(self, *, reason: str) -> str:
        """One worker job that could not run or publish.

        Transport failures do not spend the model-planning budget, but they cannot retry forever either.
        Exhaustion is reported separately as ``worker_unavailable`` so a healthy model is never labeled wedged.
        """
        if self.exhausted:
            return "already_exhausted"
        self.transport_streak += 1
        if self.transport_streak > self.transport_limit:
            self.exhausted = True
            self.exhausted_status = "worker_unavailable"
            self.exhausted_reason = reason
            return "exhausted"
        return "retry"

    def reset_transport(self) -> None:
        """A worker job completed and published; transport is healthy."""
        self.transport_streak = 0

    def reset(self) -> None:
        """An executable proposal arrived — planning is alive again."""
        self.failure_streak = 0
        self.reset_transport()
        self.exhausted = False
        self.exhausted_status = DEFAULT_EXHAUSTED_STATUS
        self.exhausted_reason = ""


@dataclass(frozen=True)
class DropVerdict:
    """How a dropped proposal is rescheduled (``classify_dropped``).

    Runtime-ephemeral: built and read inside one intake pass, never persisted and never sent anywhere, so the CC3
    forward-compat rule for frozen dataclasses does not apply.
    """

    reason: str  # the planning-failure reason (``fallback_proposal_dropped`` / ``unregistered_tool_proposed``)
    exhausted_status: str  # the abort status if this drop spends the budget (``llm_wedged`` / ``planning_failed``)
    failed_tool: str | None  # the unregistered name, for the retry's corrective prompt; None for a lost reply
    is_parse_failure: bool  # the model gave no usable answer (a lost planning turn), not a bad choice


def proposal_is_dropped(proposal: Any, registered_tools: Collection[str] | None) -> bool:
    """Whether a loop drops ``proposal`` instead of running it: a lost reply's fallback text
    (``LOST_REPLY_REASONING``: wait for the real model), or an action naming a tool not in ``registered_tools`` (e.g.
    ``respond`` in embodied arcs where conversational tools are removed). The ``_llm_unavailable`` marker is never an
    unregistered tool, and with no roster (``registered_tools`` None) no name is."""
    if getattr(proposal, "reasoning", "") == LOST_REPLY_REASONING:
        return True
    action = getattr(proposal, "action", None)
    if isinstance(action, dict) and registered_tools is not None:
        tool_name = action.get("tool_name", "")
        if tool_name and tool_name not in registered_tools and tool_name != LLM_UNAVAILABLE:
            return True
    return False


def classify_dropped(proposal: Any) -> DropVerdict:
    """Classify a proposal the loop dropped (``proposal_is_dropped``). The two kinds are not the same defect (review
    round, executor lens F1): a lost reply (``llm_fallback``) means the model never produced a usable answer, a lost
    planning turn, so its abort status is ``llm_wedged``; a proposal naming an unregistered tool is a RESPONSIVE model
    making a bad choice, so calling it wedged would be a false diagnosis (``planning_failed``), and the bad name rides
    along so the retry can differ instead of reproducing it byte-identically."""
    if getattr(proposal, "reasoning", "") == LOST_REPLY_REASONING:
        return DropVerdict(
            reason="fallback_proposal_dropped", exhausted_status="llm_wedged", failed_tool=None, is_parse_failure=True
        )
    action = proposal.action if isinstance(proposal.action, dict) else {}
    return DropVerdict(
        reason="unregistered_tool_proposed",
        exhausted_status="planning_failed",
        failed_tool=str(action.get("tool_name", "") or ""),
        is_parse_failure=False,
    )
