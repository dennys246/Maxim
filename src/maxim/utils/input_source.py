"""Who supplied a tick's input, and so who answered a gating prompt (#1185, owner decisions 2026-11-21).

One enum for the answer's SOURCE, read where an approval is judged: a reason that needs a human's approval
(``ActionVerdict.satisfied_by``) is satisfied only by an approver in its set. It lives in ``utils`` so every layer
that labels or reads input (``runtime``, ``agents``, ``memory``) may import it (``utils/audit.py::LAYER_RULES``).

It is the approver axis, not the channel axis: the loop's ``pending_user_input_source`` label ("CLI" / "voice")
says how the words arrived, and stays as it is.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any


class InputSource(str, Enum):
    """Who an input came from."""

    OPERATOR = "operator"  # a person: the interactive CLI / API / robot mailbox
    VOICE = "voice"  # a voice turn: the room mic's ``pending_voice_input``, or a transcript (#1729)
    SIM = "sim"  # a simulation: its narrator's words, or its response policy's answer (human-involved, decision B)
    LOOP = "loop"  # the loop answering itself: the non-interactive auto-yes, an adapter's default "yes"
    SELF = "self"  # the agent's own choice (a substrate pick, a reflex); a follow-up keeps its query's origin (#1943)
    UNKNOWN = "unknown"


# Who may satisfy a reason that needs a human's approval (a confirmable autonomy reason). The loop's own reply
# never does: a machine auto-approve lifts only the PLANNING gate. Listed member by member, never derived from the
# enum, so adding a source can never lift a gate by accident. VOICE is NOT in it: a room microphone's "yes" must not
# confirm a write, so a VOICE yes is refused (``needs_person``, booked as a machine refusal). Voice turns bind VOICE
# since #1729 (``loop_perception.take_user_input``).
HUMAN_APPROVERS: frozenset[InputSource] = frozenset({InputSource.OPERATOR, InputSource.SIM})
# Who may lift the PLANNING level gate alone: any approval, a machine's included (the loop's own reply). Not VOICE
# (above), SELF (the agent's own tool result) or UNKNOWN.
PLANNING_GATE_APPROVERS: frozenset[InputSource] = HUMAN_APPROVERS | frozenset({InputSource.LOOP})

# Who may confirm an action above the voice ceiling (#1729, owner decision 3, 2026-12-06): a typed operator only.
# Listed member by member and never derived from ``HUMAN_APPROVERS`` (S-B): a SIM answer does not confirm a voice
# action (a clean sim's input binds SIM, so its actions never reach this reason), and neither do VOICE or LOOP.
VOICE_CEILING_APPROVERS: frozenset[InputSource] = frozenset({InputSource.OPERATOR})
# The origins the voice ceiling judges (#1729, owner decision 2): a voice turn, and an origin nobody can name, which
# counts as voice (fail-closed).
VOICE_GATED_ORIGINS: frozenset[InputSource] = frozenset({InputSource.VOICE, InputSource.UNKNOWN})

# The trust order of the human inputs an instruction can come from (owner decision 2): VOICE = UNKNOWN < SIM <
# OPERATOR. LOOP and SELF are no person's words, so they never lower an origin: a request or goal that renders only
# them (a substrate pick, a drive, the agent's own tool result) is SELF.
_TRUST_RANK: dict[InputSource, int] = {
    InputSource.VOICE: 0,
    InputSource.UNKNOWN: 0,
    InputSource.SIM: 1,
    InputSource.OPERATOR: 2,
    InputSource.LOOP: 3,
    InputSource.SELF: 3,
}


def as_input_source(value: object) -> InputSource:
    """``value`` as an ``InputSource``: the member itself, its string value, else ``UNKNOWN`` (fail-closed: a value
    nobody can name gates like voice, #1729)."""
    if isinstance(value, InputSource):
        return value
    try:
        return InputSource(str(value))
    except ValueError:
        return InputSource.UNKNOWN


def with_origins(items: Iterable[Any] | None, origins: Iterable[Any] | None) -> list[tuple[Any, InputSource]]:
    """Each of ``items`` paired with the origin at its own POSITION in ``origins`` (#1943), UNKNOWN where none was
    recorded or the value is not an ``InputSource`` (fail-closed). Zip before any slice, so a renderer's ``[-3:]``
    window can never pair a text with another text's origin."""
    known = list(origins or [])
    return [
        (item, known[i] if i < len(known) and isinstance(known[i], InputSource) else InputSource.UNKNOWN)
        for i, item in enumerate(items or [])
    ]


def least_trusted(origins: Iterable[object]) -> InputSource:
    """The least-trusted origin among ``origins`` (#1729, owner decision 2): what every instruction rendered into a
    request or a goal came from, so one voice line among typed ones makes the whole request VOICE. A value that is
    not an ``InputSource`` counts as ``UNKNOWN``. VOICE and UNKNOWN rank together; the first of them met is kept, so
    a voice turn stays VOICE. Nothing human rendered (an empty set, or only LOOP and SELF) is ``SELF``."""
    best = InputSource.SELF
    for raw in origins:
        origin = as_input_source(raw)
        if _TRUST_RANK[origin] < _TRUST_RANK[best]:
            best = origin
    return best


def gated_origin_label(origin: object) -> str:
    """How the voice gate names a gated action's origin to the person (#1729): "a voice turn" for VOICE, "an
    unverified request" for anything else (UNKNOWN: an origin nobody can name, gated like voice)."""
    return "a voice turn" if as_input_source(origin) is InputSource.VOICE else "an unverified request"


# How an approver that cannot satisfy a reason is named to the person (``needs_person_detail``).
_WHO = {
    InputSource.LOOP: "this run answered its own prompt, and no person did",
    InputSource.SELF: "the agent's own output answered the prompt, and no person did",
    InputSource.UNKNOWN: "the prompt's answer came from no known person",
    InputSource.OPERATOR: "the operator's answer cannot satisfy it",
    InputSource.SIM: "the simulation's answer cannot satisfy it",
    InputSource.VOICE: "a voice answer cannot approve it, so it was refused",
}


def needs_person_detail(cause: str, approver: InputSource) -> str:
    """Why an approved action needs a person, from its cause and who approved it (#1185): true for the loop's own
    non-interactive answer, an interactive run nobody answered, and a future voice-only reason alike."""
    return f"{cause} needs a person's approval; {_WHO.get(approver, 'no person approved it')}"


# The DERIVED marker (#1944 PR B2, owner decision D1): a model call whose inputs are the run's own text (the narrator,
# the DM, the fear review, the entity designer, the roundup) is not bound to an input source; its cleanliness follows
# from the run's bound sends. It is a context-local scope, not a request key, so the derived sites keep their call
# signatures (``generate_json(prompt, ...)``, which tests fake narrowly). The router reads it once per dispatch, where
# the dispatch is counted (``call_accounting.classify_origin``); a bound origin in the request wins over it. A site
# that forgets the scope counts as unmarked, which is unverified: it fails a row, never passes one. The sites are
# pinned by ``tests/unit/test_run_evidence_b2.py``'s census, so adding one is a reviewed diff.
_DERIVED: ContextVar[bool] = ContextVar("maxim_derived_call", default=False)


@contextmanager
def derived_scope() -> Iterator[None]:
    """Mark every model call made inside this block as DERIVED (see ``_DERIVED``)."""
    token = _DERIVED.set(True)
    try:
        yield
    finally:
        _DERIVED.reset(token)


def derived_active() -> bool:
    """Whether the current context is inside :func:`derived_scope`."""
    return _DERIVED.get()
