"""The refusal follow-up cap (#1413, #1549, #1550), moved out of ``runtime/tool_dispatch.py`` (B2 #1352).

A refused action (the autonomy level's hard rejection, or a dispatch gate's refusal) gets a ``refused`` follow-up so
the model re-plans, at most ``MAX_REJECTION_FOLLOWUPS`` times in a chain of refusals; then the turn ends.

``refusal_followup`` is the cap; ``cap_gate_refusal`` is a dispatch gate's refusal through it (the AUT's
``tool_dispatch.book_hard_rejection`` and ``batch_followup`` call the cap too, through ``tool_dispatch``'s wrappers that
pass the loop's ``ctrl`` as the counters); ``origin_of`` / ``parent_of`` / ``is_refusal`` read the proposal and the
recent outcome the cap keys on. ``tool_dispatch`` re-exports every old name.

``RejectionCounters`` is the cap's state: the rejection follow-ups the current user turn has had, that turn's input
and who said it. ``LoopController`` composes one and keeps ``rejection_followups``, ``rejection_turn`` and
``rejection_turn_origin`` as properties over it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Protocol

from maxim.turn.followup import ActionFollowup
from maxim.turn.mode import operational_mode
from maxim.utils.input_source import InputSource, as_input_source
from maxim.utils.net import redact_urls

# The records keep the ``maxim.runtime.tool_dispatch`` logger name they have always had.
logger = logging.getLogger("maxim.runtime.tool_dispatch")

#: How many rejection follow-ups one user turn gets before the turn ends with the refusal (#1413; owner decision
#: 2026-10-22): the model may re-plan twice; a third refusal in the same turn ends it.
MAX_REJECTION_FOLLOWUPS = 2

#: The label every autonomy rejection's outcome error starts with (§4's and a batched one, #1550). For people and the
#: model to read: the refusal chain never tests an outcome's error for it, because a command can print it (#2057).
#: ``console.handle._describe_silent_turn`` (on a blocked record's reason, which no command writes) and ``agent_loop``
#: carry their own copy of the literal (a test pins that they still match it).
AUTONOMY_REJECTION_PREFIX = "Rejected by autonomy"


class VoiceBooker(Protocol):
    """What ``CapCtrl.autonomy_controller`` is called for: the voice rate cap's booking (``AutonomyController``)."""

    def book_voice_dispatch(self, origin: InputSource) -> None: ...


class RejectionCounts(Protocol):
    """The refusal cap's counters, as the cap functions below read and write them: ``RejectionCounters``, or any
    object carrying the same three attributes (``LoopController``, a ``CapCtrl``)."""

    rejection_followups: int  # read and written

    @property
    def rejection_turn(self) -> str | None: ...

    @property
    def rejection_turn_origin(self) -> InputSource: ...


class CapCtrl(RejectionCounts, Protocol):
    """Exactly what ``runtime/tool_dispatch.py::capped_execute_and_learn`` reads and writes on its ``ctrl`` (traced
    through ``cap_gate_refusal`` / ``refusal_followup`` below): the AUT passes its ``LoopController``; the bare-LLM
    arm (PR 2) passes its own object with these attributes, and nothing else on it is touched.

    - ``recent_outcomes``: read only, its last entry (the previous outcome, read BEFORE the dispatch; ``is_refusal``
      keys on its ``refused`` / ``autonomy_rejected``).
    - ``autonomy_controller.book_voice_dispatch(origin)``: called once per dispatch (the voice rate cap, #1729).
    - ``executor``: the run's executor; ``operational_mode`` calls ``effective_operational_mode()`` on it (None is
      allowed), and at the cap ``refusal_followup`` calls its ``record_block`` when it has one.
    - ``state``: the loop state; ``operational_mode`` reads ``state.data["mode"]`` when the executor gives no mode.
    - ``rejection_followups`` (read and written), ``rejection_turn`` and ``rejection_turn_origin`` (read): the
      refusal cap's counters, as on ``RejectionCounters``.
    """

    @property
    def recent_outcomes(self) -> Sequence[dict[str, Any]]: ...

    @property
    def autonomy_controller(self) -> VoiceBooker: ...

    @property
    def executor(self) -> Any: ...

    @property
    def state(self) -> Any: ...


class RejectionCounters:
    """The refusal cap's per-turn state (mutable, one per loop). A turn starts when a fresh user input arrives
    (``LoopController.note_user_input``), never by comparing proposal text: a repeated utterance is a new turn, and
    deliberated proposals carry no input.

    The attribute names are ``LoopController``'s own, so any object carrying the three (the controller itself, a
    test's stand-in) can be handed to the cap functions below in place of this class."""

    __slots__ = ("rejection_followups", "rejection_turn", "rejection_turn_origin")

    def __init__(self) -> None:
        self.rejection_followups: int = 0  # the rejection follow-ups this user turn has had
        self.rejection_turn: str | None = None  # this turn's input
        self.rejection_turn_origin: InputSource = InputSource.UNKNOWN  # who said ``rejection_turn`` (#1943)


def origin_of(proposal: Any) -> InputSource:
    """The origin a follow-up inherits from the proposal it follows (#1729, O4); UNKNOWN when it carries none."""
    return as_input_source(getattr(proposal, "origin", InputSource.UNKNOWN))


def parent_of(proposal: Any) -> tuple[str, InputSource]:
    """The query a follow-up of ``proposal`` shows and who said it (#1943, P3), from ONE read of the request the
    proposal answered: its triggering input with ``triggering_input_origin``, else a deliberation continuation's
    carried request with ``carried_request_origin``. A proposal with no request falls back to its own
    ``triggering_input``, UNKNOWN (labelled unverified)."""
    request = getattr(proposal, "original_request", None)
    if request is not None:
        if getattr(request, "triggering_input", ""):
            return str(request.triggering_input), as_input_source(getattr(request, "triggering_input_origin", None))
        if getattr(request, "carried_request", ""):
            return str(request.carried_request), as_input_source(getattr(request, "carried_request_origin", None))
    return str(getattr(proposal, "triggering_input", "") or ""), InputSource.UNKNOWN


def is_refusal(outcome: dict[str, Any] | None) -> bool:
    """Whether a recent outcome is a refusal that continues a refusal chain: §4's hard rejection (or a batched one,
    #1550) or a dispatch gate's refusal (#1549). Anything else, an action that ran, breaks the chain. Both are marks
    Maxim's own code sets, never the error's text: a command's stderr is its ``error`` (#2057)."""
    outcome = outcome or {}
    return bool(outcome.get("refused")) or outcome.get("autonomy_rejected") is True


def refusal_followup(
    counters: RejectionCounts,
    executor: Any,
    state: Any,
    aut_mode: str,
    proposal: Any,
    tool_name: str,
    message: str,
    *,
    blocks: list[tuple[str, str, Any]],
) -> ActionFollowup | None:
    """The refusal follow-up cap ``tool_dispatch.book_hard_rejection`` documents, shared with :func:`cap_gate_refusal`
    (#1549): a ``refused`` follow-up while the chain is under :data:`MAX_REJECTION_FOLLOWUPS`, else ``None`` (the turn
    ends), recording each of ``blocks`` (tool name, reason, params) as a BLOCKED action through the run's executor.
    ``counters`` carries ``rejection_followups`` (read and written), ``rejection_turn`` and ``rejection_turn_origin``
    (a :class:`RejectionCounters`, or the AUT's ``LoopController``); ``executor`` and ``state`` are the run's handles
    the follow-up's mode is read through (``turn.mode.operational_mode``). ``aut_mode`` is the calling loop's own
    stack mode (the AUT's ``substrate-primary`` gets no follow-up); the bare-LLM arm passes its own mode."""
    if aut_mode == "substrate-primary":
        return None
    if counters.rejection_followups < MAX_REJECTION_FOLLOWUPS:
        counters.rejection_followups += 1
        query, query_origin = parent_of(proposal)
        if not query:  # the turn's input, with the origin ``note_user_input`` recorded beside it (#1943)
            query, query_origin = str(counters.rejection_turn or ""), as_input_source(counters.rejection_turn_origin)
        return ActionFollowup(
            tool=tool_name,
            result=message,
            original_query=query,
            followup_type="refused",
            mode=operational_mode(executor, state),
            timestamp=time.time(),
            origin=origin_of(proposal),  # the parent's (#1729, O4)
            query_origin=query_origin,
        )
    record_block = getattr(executor, "record_block", None)  # the run's InstrumentedExecutor, given a sink
    if callable(record_block):
        for blocked_tool, reason, params in blocks:
            record_block(blocked_tool, reason, dict(params))
    logger.info("Rejection cap reached (%d) for this turn: ending it on %s", MAX_REJECTION_FOLLOWUPS, tool_name)
    return None


def cap_gate_refusal(
    counters: RejectionCounts,
    executor: Any,
    state: Any,
    *,
    aut_mode: str,
    proposal: Any,
    action: dict[str, Any],
    error: str | None,
    previous: dict[str, Any] | None,
) -> ActionFollowup | None:
    """The follow-up for an action a dispatch gate refused (``gate_refusal_of``), already booked by
    ``tool_dispatch.execute_and_learn`` (#1549; owner decision 2026-11-27): §4's refusal cap, not a new mechanism. The model is
    told the tool was refused and re-plans, at most :data:`MAX_REJECTION_FOLLOWUPS` times in a chain of refusals of
    either kind; then the turn ends. Before, a ``process`` tool's follow-up fired on every refusal, so a model that
    kept naming a refused tool looped without end, and the ``max_consecutive_failures`` violation it raised
    (severity ``error``) stopped nothing. No blocked record at the cap: the executor already recorded the refused
    call, so a second record would count the one action twice.

    ``previous``: the newest recent outcome BEFORE the refused action was dispatched (the caller's snapshot), the
    one the chain test reads, as ``tool_dispatch.book_hard_rejection`` reads its own before booking. Not ``[-2]``:
    ``execute_and_learn`` books a second entry when a step after its booking raises. ``counters``, ``executor`` and
    ``state`` as :func:`refusal_followup` reads them."""
    tool_name = action.get("tool_name", "unknown")
    if not is_refusal(previous):
        counters.rejection_followups = 0
    message = f"Refused (the tool did not run): {redact_urls(str(error or 'refused by a dispatch gate'))}"
    return refusal_followup(counters, executor, state, aut_mode, proposal, tool_name, message, blocks=[])
