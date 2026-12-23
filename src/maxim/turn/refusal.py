"""The refusal follow-up cap (#1413, #1549, #1550), moved out of ``runtime/tool_dispatch.py`` (B2 #1352).

A refused action (the autonomy level's hard rejection, or a dispatch gate's refusal) gets a ``refused`` follow-up so
the model re-plans, at most ``MAX_REJECTION_FOLLOWUPS`` times in a chain of refusals; then the turn ends.

``RejectionCounters`` is the cap's state: the rejection follow-ups the current user turn has had, that turn's input
and who said it. ``LoopController`` composes one and keeps ``rejection_followups``, ``rejection_turn`` and
``rejection_turn_origin`` as properties over it.
"""

from __future__ import annotations

from maxim.utils.input_source import InputSource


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
