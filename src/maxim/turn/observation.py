"""The observation text a turn's prompt shows, and who an observation's input came from, moved out of
``agents/prompt_builder.py`` and ``runtime/loop_perception.py`` (B2 #1352) so both loops show the world's observation
the same way: what is seen (``build_observation_section``, under ``OBSERVATION_HEADER``), what was heard
(``heard_now_body``, under ``HEARD_NOW_HEADER``) and what was typed or narrated (``input_now_body``, under
``INPUT_NOW_HEADER``), each a section of its own; and the origin binding of an observation's ``cli_input``
(``bind_observation_input``, #1729), with the sim adapter's "a person typed this" key (``CLI_INPUT_TYPED_BY``).

``percept_text`` (the percept's own rendering) is not here. The old names stay importable where they were.
"""

from __future__ import annotations

from typing import Any

from maxim.utils.input_source import InputSource, as_input_source
from maxim.utils.prompt_text import sourced_line

# The sim adapter's "a person typed this" note on an observation (``sim_adapter._operator_origin``, #1944). Defined
# once, here; ``runtime.state`` re-exports it beside ``LOCAL_CLI_SLOT``, and every writer, reader and filter imports it.
CLI_INPUT_TYPED_BY = "cli_input_typed_by"

OBSERVATION_HEADER = "=== Current Observation ==="
# The current percept's words: what was heard (any speech, addressed or not) and what was typed or narrated. Private
# like the Recent Speech history. An input the loop answers reaches the model as its request (``triggering_input``, or
# a deliberation continuation's ``carried_request``), which is not a private section.
HEARD_NOW_HEADER = "=== What you heard just now ==="
INPUT_NOW_HEADER = "=== The input you just received ==="


def build_observation_section(percept: Any) -> str:
    """The body of ``OBSERVATION_HEADER`` (#1753: the header is passed apart): what is seen, or ''. The percept's
    words are private sections of their own (``heard_now_body``, ``input_now_body``). This one is private too
    (``cloud_redaction``'s ``visible_objects``): it names what is in the room."""
    if not percept.detections:
        return ""
    objects = [d.get("label", "?") for d in percept.detections[:5]]
    return f"Visible objects: {', '.join(objects)}"


def heard_now_body(percept: Any) -> str:
    """The body of ``HEARD_NOW_HEADER``: the current percept's transcript (capped at 200 characters) as one line
    tagged voice (#1943, P1: a transcript is room-mic audio, VOICE in a sim too, as ``bind_observation_input`` binds
    it), or ''."""
    if not percept.transcript_chunk:
        return ""
    return sourced_line(percept.transcript_chunk[:200], InputSource.VOICE, lead="Heard:")


def input_now_body(percept: Any) -> str:
    """The body of ``INPUT_NOW_HEADER``: the current percept's input as one line tagged by its bound origin
    (``Percept.origin``, #1943, P1), or ''."""
    if not percept.cli_input:
        return ""
    # A duck-typed percept without ``origin`` reads UNKNOWN (tagged), never None (no tag: fail-open).
    origin = as_input_source(getattr(percept, "origin", None))
    return sourced_line(percept.cli_input, origin, lead="User input:")


def bind_observation_input(observation: Any, text: Any, *, sim_mode: bool, clean_sim: bool) -> InputSource:
    """Who an observation's ``cli_input`` came from (#1729, the binding table; module docstring of
    ``take_user_input``): text merged from a transcript (``cli_input_field == "transcript_chunk"``) is VOICE whether
    or not the run is a sim (checked first, review fold Wire 4); otherwise OPERATOR outside a sim, SIM in a clean sim
    and UNKNOWN in any other (the CLI ``--sim`` scenario, game chat). A missing ``cli_input_field`` reads as
    ``"content"`` (not a transcript).

    The text's wording binds nothing (#835, owner 2026-12-18: #1943's O7 rule, which bound a line starting
    ``[ACTION_FOLLOWUP`` UNKNOWN, is dropped). The agent's own tool result rides the request typed, never as observation
    text, so no wording can claim SELF, and the slot or stamp below is the whole binding.

    A person's text typed into a sim (#1944: the operator's lines in a running sim, console talk's chat) is OPERATOR,
    in a sim too: its percept was stamped OPERATOR at injection, and ``SimulationAdapter.next_observation`` carries
    that as ``cli_input_typed_by == "operator"`` (not ``cli_input_origin``, which names the bound origin in
    ``state.data``). Text stamped UNKNOWN at injection (piped operator text, a DM player's piped answer: owner decision
    2026-12-15, #1944 PR B3) is carried as ``"unknown"`` and binds UNKNOWN, never the clean sim's SIM. No other value
    is honoured."""
    field = observation.get("cli_input_field") if hasattr(observation, "get") else None
    if field == "transcript_chunk":
        return InputSource.VOICE
    typed_by = observation.get(CLI_INPUT_TYPED_BY) if hasattr(observation, "get") else None
    if typed_by == InputSource.OPERATOR.value:
        return InputSource.OPERATOR
    if typed_by == InputSource.UNKNOWN.value:  # only tightens: never above what the stamp says (#1944 PR B3)
        return InputSource.UNKNOWN
    if not sim_mode:
        return InputSource.OPERATOR
    return InputSource.SIM if clean_sim is True else InputSource.UNKNOWN
