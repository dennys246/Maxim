"""Which stored or replayed text may hold a command's output.

A command tool's result (``bash``, ``run_tests``, ``execute_file``, ``execute_sandbox_script``) is SECRET
(``cloud_redaction.TOOL_SENSITIVITY``): no policy sends it to a cloud model. Its text is also kept in the history
sections, in memory and in learned causal links, and tools read it back from there. Everything that shows such text
to a model asks this module, and frames what it names with ``frame_tool_output(..., secret=True)``, which the
redaction filter withholds under every policy.

Fail-closed: text whose tool is unknown counts as a command's. A tool that is merely unclassified (one generated per
entity at run time) does not: it is private, as its follow-up is (#1752).

Text a PRIVATE tool returned (a file, a memory, a message) needs a mark only where it is shown outside a private
section: ``frame_tool_output(..., private=True)`` for what ``may_hold_private_text`` names, withheld as a private
section is. ``frame_marks`` gives both answers for a frame shown there.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from maxim.utils.cloud_redaction import COMMAND_TEXT, TOOL_SENSITIVITY, DataSensitivity
from maxim.utils.content_safety import class_marks_are_whole, holds_secret_frame, without_classed_frames

# Tools whose result can repeat what an earlier call returned: a record kept under one of these names no longer says
# which tool the text came from.
REPLAYING_TOOLS: frozenset[str] = frozenset(
    {
        # the agent's own memory and learning
        "memory_recall",
        "causal_links",
        "predict_outcome",
        "concept_query",
        "think",
        "examine",
        "sense_tools",
        "explain",
        # a simulation's narrator reading the agent under test
        "inspect_aut",
        "send_message",
        "observe_actions",
        "extend_simulation",
        "spawn_sub_simulation",
        # a batch's combined result
        "batched_exploration",
    }
)

# The replaying tools that frame each stored part of their result with its own class (``frame_marks``) where they write
# it: a follow-up shows such a part in a frame of its own, so it does not give the whole result its class.
SELF_FRAMING_TOOLS: frozenset[str] = frozenset(
    {"examine", "observe_actions", "send_message", "extend_simulation", "spawn_sub_simulation"}
)

# A learned event's signature or a promoted concept's name: ``tool:bash``, ``tool:bash:x → success:…``.
_EVENT_TOOL = re.compile(r"\s*(?:tool:)?([\w.-]*)")
_EVENT_END = re.compile(r"[:→]")
# A learned link written out inside other text (``Causal: tool:bash → success:…``, a provenance trace; JSON may escape
# the arrow): what follows the arrow is what the tool returned.
_TOOL_IN_TEXT = re.compile(r"\btool:([\w.-]+)")

# How a replaying tool's structured result names the tool a record is about, and the keys of such a record that hold
# Maxim's own words or the agent's (never a tool's output). Any other text in a command's record counts as its output.
_TOOL_KEYS = ("tool", "tool_name", "event", "pattern", "name", "event_signature")
_OWN_KEYS = frozenset({*_TOOL_KEYS, "id", "goal", "mode", "valence", "category", "timestamp", "utterance", "reason"})
# Keys that hold a tool's output: text under one of them, in a record that names no tool, is of unknown origin.
_OUTPUT_KEYS = frozenset({"output", "result", "error", "reflection", "outcome", "predicted_outcome", "definition"})


def may_hold_command_text(tool: Any) -> bool:
    """Whether text recorded under the tool name *tool* may hold a command's output: a command tool, a replaying tool,
    an alternative name of either (``tools.registry.TOOL_ALIASES``, whichever tool that name ran), or no name."""
    name = str(tool or "").strip()
    if name in ("", "?", "unknown"):
        return True
    from maxim.tools.registry import TOOL_ALIASES

    names = {name, name.lower(), TOOL_ALIASES.get(name.lower(), "")}
    return any(n in REPLAYING_TOOLS or TOOL_SENSITIVITY.get(n) is DataSensitivity.SECRET for n in names)


def may_hold_private_text(tool: Any) -> bool:
    """Whether text recorded under the tool name *tool* is private: any name (an alias's target included) whose result
    is not PUBLIC or INTERNAL, a tool no table classifies, a tool that replays stored text, or no name."""
    name = str(tool or "").strip()
    from maxim.tools.registry import TOOL_ALIASES

    open_classes = (DataSensitivity.PUBLIC, DataSensitivity.INTERNAL)
    target = TOOL_ALIASES.get(name.lower())
    known = [TOOL_SENSITIVITY.get(n) for n in {name, name.lower()} if n in TOOL_SENSITIVITY]
    if target is not None:
        known.append(TOOL_SENSITIVITY.get(target))
    return may_hold_command_text(name) or not known or any(c not in open_classes for c in known)


def _event_tool(event: Any) -> str:
    """The tool a learned event's signature or a promoted concept's name is about. A name that is neither
    (``research station``) is read whole, so a word a tool shares does not withhold it."""
    text = str(event or "").strip()
    if not text.startswith("tool:") and "→" not in text:
        return _EVENT_END.split(text, maxsplit=1)[0]
    match = _EVENT_TOOL.match(text)
    return match.group(1) if match else ""


def event_may_hold_command_text(event: Any) -> bool:
    """``may_hold_command_text`` for the tool a learned event is about (``_event_tool``)."""
    return may_hold_command_text(_event_tool(event))


def frame_marks(tool: Any = None, *, event: Any = None) -> dict[str, bool]:
    """The class marks (``secret=``, ``private=``) of a frame shown outside any private section, for text recorded under
    *tool* or learned from *event*."""
    name = tool if event is None else _event_tool(event)
    return {"secret": may_hold_command_text(name), "private": may_hold_private_text(name)}


def quotes_command_text(tool: str, output: Any) -> bool:
    """Whether *output*, what the tool *tool* returned, repeats a command's output. Only a replaying tool's can; its
    structured result says which tool each record is about, and text it already framed carries the frame's class.
    What a self-framing tool framed is not counted, only what it left outside its frames, as long as the result as one
    text still reads every one of those frames: text beside a frame can break its marker."""
    if tool not in REPLAYING_TOOLS:
        return False
    if tool not in SELF_FRAMING_TOOLS:
        return _quotes(output, None)
    return _quotes(output, None, framed_apart=True) or not class_marks_are_whole(str(output))


def _writes_out_a_command_link(text: str) -> bool:
    """Whether a line of *text* names a command's event before an arrow. Every event on the line counts."""
    if "tool:" not in text:
        return False
    for line in text.replace("\\u2192", "→").split("\n"):
        before, arrow, _ = line.rpartition("→")
        if arrow and any(may_hold_command_text(tool) for tool in set(_TOOL_IN_TEXT.findall(before))):
            return True
    return False


def record_quotes_command_text(record: Any) -> bool:
    """``quotes_command_text`` for a stored record a renderer shows whole."""
    return _quotes(record, None)


# Deeper than any tool's result nests. Past it the answer is yes: unread text is of unknown origin.
_MAX_DEPTH = 32


def _quotes(value: Any, owner: bool | None, depth: int = 0, *, framed_apart: bool = False) -> bool:
    """*owner*: whether the record *value* is part of is a command's, or None when no record names a tool yet. Text no
    record owns counts as a command's only under a key that holds output (``_OUTPUT_KEYS``): elsewhere it is the
    tool's own wording (a status, a note), and withholding that would withhold every recall."""
    if value is None or isinstance(value, (bool, int, float)):
        return False
    if isinstance(value, str):
        if framed_apart:
            value = without_classed_frames(value).strip()
        return bool(value) and (owner is True or holds_secret_frame(value) or _writes_out_a_command_link(value))
    if depth >= _MAX_DEPTH:
        return True
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_quotes(item, owner, depth + 1, framed_apart=framed_apart) for item in value)
    if not isinstance(value, Mapping):
        return True  # a shape nothing here can read
    named = next((value[key] for key in _TOOL_KEYS if isinstance(value.get(key), str)), None)
    if named is not None:
        owner = owner is True or event_may_hold_command_text(named)  # a record inside a command's stays a command's
        if owner and any(key in value and "→" in str(value[key]) for key in ("pattern", "name")):
            return True  # a promoted link's name holds its outcome
    return any(
        _quotes(
            item,
            False if key in _OWN_KEYS else True if owner is None and key in _OUTPUT_KEYS else owner,
            depth + 1,
            framed_apart=framed_apart,
        )
        for key, item in value.items()
    )


__all__ = [
    "COMMAND_TEXT",
    "REPLAYING_TOOLS",
    "SELF_FRAMING_TOOLS",
    "event_may_hold_command_text",
    "frame_marks",
    "may_hold_command_text",
    "may_hold_private_text",
    "quotes_command_text",
    "record_quotes_command_text",
]
