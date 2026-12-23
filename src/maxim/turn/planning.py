"""The planning-failure budget (bugs ledger D13): bounded retries for a planning turn that failed, moved out of
``LoopController`` (B2 #1352).

A planning submit that ends in parse failure, an invalid response, a dropped proposal, or a silently-expired await
window must LOUDLY reschedule or abort, never fall through to idle (the D13 livelock). ``PlanningBudget`` only
decides; the caller does the logging and requeueing (``runtime/loop_controller.py::_handle_planning_failure``).

``LoopController`` composes one and keeps ``record_planning_failure`` & co. as the call path (they delegate), with
its old attributes (``planning_failure_streak``, ``planning_retry_limit``, ...) as properties over this object, so a
per-instance ``ctrl.planning_retry_limit = 0`` still takes effect.
"""

from __future__ import annotations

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
