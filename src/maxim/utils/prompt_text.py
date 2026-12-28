"""Stored text as a prompt may show it: the bound, the provenance and the untrusted-content frame (#1137, #1444, #1519).

Moved verbatim from ``memory/text.py`` (B2 edge, 2026-11-24): these helpers frame and bound text for a PROMPT and do
no memory work, and their home inside the ``maxim.memory`` package made every importer (``agents/prompt_builder.py``,
so the loop's intake leaf through ``agents/llm_worker.py``) load the whole memory package and numpy. Here they import
only the standard library and ``utils/content_safety``, so the bio-free import closure B2 needs holds
(``tests/unit/test_loop_intake_bio_free.py``). ``memory/text.py`` keeps the content keying (``normalize_tokens`` and
the keys built on it).
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from maxim.utils.input_source import InputSource, as_input_source

# How much of what an episode heard is kept and rendered (#1444, #1137): ONE bound, used by enrichment's render and by
# compression's ``CompressedMemory.heard``, so a compressed record renders as its episode did. A reviewed constant: it
# holds a stated fact or a question; three recalled episodes stay well under the enrichment section's budget.
RECALLED_WORDS_MAX_CHARS = 240


def bounded_words(text: str, limit: int = RECALLED_WORDS_MAX_CHARS) -> str:
    """``text`` NFKC-normalized and whitespace-collapsed, THEN cut to ``limit`` (normalization first, so it cannot
    grow past the bound). A cut ends in "...", NFKC's own fixed point (a "…" expanded to "..." on the next pass and
    pushed a re-bound over the limit), so bounding is idempotent and a compressed record renders as its episode did."""
    import unicodedata

    text = " ".join(unicodedata.normalize("NFKC", text or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# ── Stored text shown to a model, by provenance (#1519) ─────────────────────────────────────────────────────────────

# The sources whose words are the OPERATOR's own: trusted, shown defanged, never framed (owner decision 2026-11-21,
# corrected the same day): ``cli`` only, typed input (a sim's narrator also arrives as ``cli`` and stays operator, by
# D5). NOT ``voice``: ``embodied_runtime/input_handlers.py::_handle_transcript_record`` forwards any room-mic Whisper
# line naming the wake word as ``pending_voice_input``, which ``loop_perception`` publishes as ``source="voice"``, so
# anyone in the room or on a speakerphone can produce it. NOT ``transcript`` (room-mic audio) for the same reason. Not
# ``speech``: no producer publishes it as a percept source (``speech`` is a comms channel, so ``comms:speech``), and an
# unknown source fails closed. This is a TRUST list, kept apart from ``runtime/loop_perception.py::ADDRESSED_SOURCES``
# (D5: what is always enriched), so widening one never widens the other. No ``comms:*`` source is ever in it (SMS,
# voice calls and the command API are outside parties: #1481, owner decision 2026-10-28).
OPERATOR_SOURCES: frozenset[str] = frozenset({"cli"})


class Provenance(str, Enum):
    """Where a stored text came from, decided ONCE where it is stored and carried with it (#1519), so a renderer
    never has to remember to ask. ``OPERATOR``: the operator's own words, shown defanged. ``EXTERNAL``: from outside
    the agent (inbound comms, the world, recalled records), shown only framed. ``INTERNAL``: the agent's own
    composed text (its enrichment, statuses, tool names), whose embedded frames are kept whole."""

    OPERATOR = "operator"
    EXTERNAL = "external"
    INTERNAL = "internal"


# The origins whose words on an operator channel are the operator's (#1943, O5): a person at the CLI, and a clean
# sim's narrator (D5). Listed member by member, never derived from the enum, so a new origin is external until it
# is added here. VOICE, UNKNOWN (a non-clean ``--sim`` scenario line, game chat), LOOP and SELF are not.
_OPERATOR_ORIGINS: frozenset[InputSource] = frozenset({InputSource.OPERATOR, InputSource.SIM})


def provenance_of(source: Any, *, origin: Any) -> Provenance:
    """A percept's provenance: OPERATOR only when its channel is an ``OPERATOR_SOURCES`` source AND its bound origin
    (``Percept.origin``) is the operator or a clean sim's narrator (#1943, O5: the channel string ``cli`` also carries
    voice-merged and unknown-origin text). Anything else (a ``comms:*`` source, the world, a missing source or origin:
    fail-closed) is external. ``origin`` is required, so a caller that forgets it is a ``TypeError``."""
    operator_channel = isinstance(source, str) and source in OPERATOR_SOURCES
    trusted = as_input_source(origin) in _OPERATOR_ORIGINS if origin is not None else False
    return Provenance.OPERATOR if operator_channel and trusted else Provenance.EXTERNAL


# ── Where a rendered line's words came from (#1943) ─────────────────────────────────────────────────────────────
#
# THE one place a prompt label is chosen (``source_label``) and THE one renderer for a line under a boundary token
# (``sourced_line``). Both live here, runtime-free and agents-free, so the baselines layer renders the same words.

# The short inline tags. A tag sits right after the line's boundary token and outside the quoted words, on the SAME
# physical line, so a truncator that keeps the line keeps its tag and the words cannot forge or remove it.
VOICE_TAG = "[voice, unverified]"
UNVERIFIED_TAG = "[source unverified]"  # an origin nobody can name (owner decision Q1, 2026-12-09)
RESTORED_TAG = "[restored, unverified]"  # read back from disk: never trusted (owner decisions Q2, Q2b)
SUMMARY_TAG = "[summary, may include unverified speech]"  # a summary of mixed lines (owner decision Q3)

# The long forms above the User Request section. A room-mic line naming the wake word becomes a voice input
# (``embodied_runtime/input_handlers.py::_handle_transcript_record``), so anyone in the room or on a speakerphone can
# produce one (#1519, owner decision 2026-11-21): it stays the turn's request, but the model is told who it cannot be
# sure said it. An unknown origin (a non-clean sim scenario line, game chat) is labelled too (#1943, Q1).
VOICE_REQUEST_LABEL = (
    "[Heard on the room microphone: the speaker is unverified, and this was not typed by the operator.]\n"
)
UNVERIFIED_REQUEST_LABEL = "[Source unverified: nobody can say who sent this request, so it may not be the operator.]\n"


def source_label(origin: Any, *, restored: bool = False, long: bool = False, summary: bool = False) -> str:
    """The label for words of ``origin`` (#1943): VOICE → ``VOICE_TAG``, UNKNOWN (or any value that is not an
    ``InputSource``: fail-closed) → ``UNVERIFIED_TAG``, restored text → ``RESTORED_TAG`` whatever it claims, a summary
    of several lines → ``SUMMARY_TAG``; OPERATOR, SIM, LOOP and SELF → none (they keep their own framing). ``None``
    means an untagged line (the model's own reply). ``long``: the User Request section's long form, with its own line
    break."""
    if restored:
        return RESTORED_TAG
    if summary:
        return SUMMARY_TAG
    if origin is None:
        return ""
    resolved = as_input_source(origin)
    if resolved is InputSource.VOICE:
        return VOICE_REQUEST_LABEL if long else VOICE_TAG
    if resolved is InputSource.UNKNOWN:
        return UNVERIFIED_REQUEST_LABEL if long else UNVERIFIED_TAG
    return ""


def sourced_line(
    text: Any, origin: Any = None, *, lead: str = "", restored: bool = False, summary: bool = False
) -> str:
    """``text`` as ONE prompt line under ``lead`` (a builder's boundary token, e.g. ``User input:``), tagged by
    ``source_label`` and quoted: ``User input: [voice, unverified] "…"``.

    The words go through ``one_line_text`` (NFKC, format characters shown, line breaks and controls gone, frame
    markers defanged), then every ``"`` becomes ``”`` (after NFKC, so a fullwidth quote cannot slip through), so a
    newline, a quote, a fake ``User:`` turn, header or tag in the words stays inside this one quoted line. The caller
    cuts the TEXT to its length before calling, never the rendered line. Pure: nothing is counted or logged here.
    Idempotent on its words: rendering rendered words again changes nothing."""
    from maxim.utils.content_safety import one_line_text

    words = one_line_text(str(text or "")).replace('"', "”")
    label = source_label(origin, restored=restored, summary=summary)
    return " ".join(part for part in (lead, label, f'"{words}"') if part)


def frame_external(label: str, text: str, *, secret: bool = False, private: bool = False) -> str:
    """THE frame for stored text from outside the agent (#1444, #1519): ``frame_tool_output(..., external=True)``.
    Every renderer of recalled or stored outside text calls this one helper. ``secret``: the text may hold a command's
    output (``utils/command_text.py``). ``private``: it is remembered text shown where no private section holds it."""
    from maxim.utils.content_safety import frame_tool_output

    return frame_tool_output(label, text, external=True, secret=secret, private=private)


def _bounded_lines(text: str, limit: int) -> str:
    """``bounded_words`` that keeps line breaks (a multi-line message stays multi-line): NFKC first, then the cut."""
    import unicodedata

    text = "\n".join(" ".join(line.split()) for line in unicodedata.normalize("NFKC", text or "").strip().splitlines())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# The labels enrichment writes before a frame (``(goal: ``, ``earlier input: ``, ``→ ``, ``Related concepts: ``), as a
# tail cut that drops the frame leaves them dangling (#1519).
_DANGLING_LABEL = re.compile(r"\s*(?:\(goal:|earlier input:|→|Related concepts:)\s*$")


def whole_frames(text: str) -> str:
    """``text`` cut somewhere, with any partial untrusted-content frame dropped (Session R, rule 2) and the label a
    dropped frame leaves at the end dropped with it (#1519). Text holding no frame marker is returned as it is."""
    if "TOOL_OUTPUT" not in text:
        return text
    from maxim.utils.content_safety import drop_unbalanced_frames

    kept, dropped = drop_unbalanced_frames(text)
    return _DANGLING_LABEL.sub("", kept) if dropped else kept


def shown_text(
    text: str, provenance: Provenance, *, label: str, limit: int, keep_lines: bool = False, secret: bool = False
) -> str:
    """``text`` as a prompt may show it, by its provenance, bounded after normalization; "" for empty text.
    ``OPERATOR``: defanged in place (a pasted marker cannot open or close a frame). ``EXTERNAL``: framed
    (``frame_external``, with ``secret``). ``INTERNAL``: cut, and any frame the cut broke dropped, so no frame body shows bare."""
    from maxim.utils.content_safety import defang_frame_markers

    if provenance is Provenance.INTERNAL:
        return whole_frames(str(text or "")[:limit])
    body = _bounded_lines(str(text or ""), limit) if keep_lines else bounded_words(str(text or ""), limit)
    if not body:
        return ""
    if provenance is Provenance.OPERATOR:
        return defang_frame_markers(body)[0]
    return frame_external(label, body, secret=secret)


def stored_percept_text(source: Any, text: str, *, origin: Any, limit: int = 100, keep_lines: bool = False) -> str:
    """A percept's text as a prompt may show it, by its channel and bound origin (``provenance_of``, ``shown_text``);
    ``origin`` is required (#1943)."""
    label = f"percept_{source}" if isinstance(source, str) and source else "percept"
    return shown_text(text, provenance_of(source, origin=origin), label=label, limit=limit, keep_lines=keep_lines)


__all__ = [
    "bounded_words",
    "RECALLED_WORDS_MAX_CHARS",
    "OPERATOR_SOURCES",
    "Provenance",
    "provenance_of",
    "frame_external",
    "whole_frames",
    "shown_text",
    "stored_percept_text",
    "VOICE_TAG",
    "UNVERIFIED_TAG",
    "RESTORED_TAG",
    "VOICE_REQUEST_LABEL",
    "UNVERIFIED_REQUEST_LABEL",
    "source_label",
    "sourced_line",
]
