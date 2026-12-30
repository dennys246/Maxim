"""The consecutive same-tool cap (refinement plan 1.5e) and the SYSTEM outcome note that tells the model why its call
did not run, moved out of ``runtime/loop_execute.py`` and ``runtime/loop_controller.py`` (B2 #1352).

``same_tool_cap`` reads and updates the cap's state, a ``SameToolCounters`` the caller keeps between passes, and the
caller drops its pending proposal when the cap fires (``loop_execute._same_tool_cap``, the AUT's thin wrapper, which
keeps the three counters as loop locals and builds the state from them each pass). The content digest is the
in-process builtin ``hash()`` of the params' text: compared within one run only, never persisted (a persisted value
would need ``utils/seeding.py::stable_hash_32``); ``SameToolCounters`` is not serialized anywhere.

The code LOGS on the ``maxim.runtime.agent_loop`` logger, the name its records have always had.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from maxim.turn.mode import advertisable_tools
from maxim.utils.content_safety import safe_tool_name

# The SAME logger object as ``agent_loop.logger`` (logging returns one logger per name), so records keep the
# ``maxim.runtime.agent_loop`` name.
logger = logging.getLogger("maxim.runtime.agent_loop")

#: Consecutive same-tool cap — prevents respond loops (refinement plan 1.5e): the ``MAX_CONSECUTIVE_SAME_TOOL + 1``-th
#: call in a row of one tool with identical params is dropped.
MAX_CONSECUTIVE_SAME_TOOL: int = 5


class SameToolCounters:
    """The consecutive same-tool cap's state (mutable, one per loop): the last tool called, how many times in a row
    with identical params, and the in-process digest of those params (builtin ``hash()``, never persisted)."""

    __slots__ = ("tool", "count", "content_hash")

    def __init__(self, tool: str = "", count: int = 0, content_hash: int = 0) -> None:
        self.tool: str = tool
        self.count: int = count
        self.content_hash: int = content_hash


def same_tool_cap(
    counters: SameToolCounters,
    *,
    action: Any,
    executor: Any,
    autonomy_controller: Any,
    sim: Any,
    recent_outcomes: Any,
    max_recent_outcomes: int,
    get_all_tools: Callable[[], set[str]],
) -> bool:
    """Whether this action is the ``MAX_CONSECUTIVE_SAME_TOOL + 1``-th identical call in a row; ``counters`` is
    updated to stand after it. On ``True`` a SYSTEM outcome has told the model (the roster in it filtered by
    ``advertisable_tools``, eight names at most), the counters are reset, and the caller must drop the proposal and
    end its pass. Reads ``executor.permits``, ``autonomy_controller.forbids_tool``, ``sim.log`` and
    ``get_all_tools()``; appends to ``recent_outcomes``. The body is the block moved out of the loop, its counters read
    into the locals it always used and written back to ``counters`` at each exit."""
    _get_all_tools = get_all_tools
    _consecutive_same_tool = counters.tool
    _consecutive_same_tool_count = counters.count
    _consecutive_same_content_hash = counters.content_hash
    # ── Consecutive same-tool cap (respond loop prevention) ──────
    # Content-aware: only counts consecutive calls with the SAME
    # tool AND same params hash.  Different params (e.g. varied
    # send_message text) reset the counter — the cap targets
    # hallucination loops, not legitimate varied usage.
    _this_tool = action.get("tool_name", "") if isinstance(action, dict) else ""
    _this_params = action.get("params", {}) if isinstance(action, dict) else {}
    try:
        _this_content_hash = hash(
            str(sorted(_this_params.items())) if isinstance(_this_params, dict) else str(_this_params)
        )
    except Exception:
        _this_content_hash = 0
    if _this_tool == _consecutive_same_tool and _this_content_hash == _consecutive_same_content_hash:
        _consecutive_same_tool_count += 1
    elif _this_tool == _consecutive_same_tool:
        # Same tool, different content — reset count (varied usage)
        _consecutive_same_tool_count = 1
        _consecutive_same_content_hash = _this_content_hash
    else:
        _consecutive_same_tool = _this_tool
        _consecutive_same_tool_count = 1
        _consecutive_same_content_hash = _this_content_hash

    if _consecutive_same_tool_count > MAX_CONSECUTIVE_SAME_TOOL:
        logger.warning(
            "Consecutive same-tool cap hit: %s called %d times with identical params — breaking chain",
            _this_tool,
            _consecutive_same_tool_count,
        )
        sim.log(
            "EXEC",
            f"CAPPED: {_this_tool} repeated {_consecutive_same_tool_count}x (identical params) — breaking respond loop",
        )
        # Fix 2: Tell the LLM the cap fired so it doesn't blindly
        # re-propose the same call.  Inject into recent_outcomes
        # which the prompt builder surfaces in the LLM's context.
        # NOTE: we deliberately do NOT write to pending_cli_input
        # because that's a single-slot user-input channel and
        # using it for system feedback risks silent overwrite of
        # real input (cross-confirmed by both review lenses).
        _other_tools = sorted(advertisable_tools(_get_all_tools() - {_this_tool}, executor, autonomy_controller))
        _cap_msg = (
            f"SYSTEM: '{safe_tool_name(_this_tool)}' was called {_consecutive_same_tool_count} times "
            f"with identical parameters — blocked to prevent a loop. "
            f"Try a DIFFERENT tool or different parameters. "
            f"Available tools: {', '.join([t for t in _other_tools if safe_tool_name(t) == t][:8]) if _other_tools else 'none'}"
        )
        note_system_outcome(recent_outcomes, max_recent_outcomes, _this_tool, _cap_msg, "consecutive_tool_cap")

        # The caller drops its pending proposal on the ``True`` return (``loop_execute._same_tool_cap``).
        _consecutive_same_tool_count = 0
        _consecutive_same_tool = ""
        _consecutive_same_content_hash = 0
        _capped = True
    else:
        _capped = False
    counters.tool = _consecutive_same_tool
    counters.count = _consecutive_same_tool_count
    counters.content_hash = _consecutive_same_content_hash
    return _capped


def note_system_outcome(recent_outcomes: list[Any], max_recent: int, tool: str, message: str, error: str) -> None:
    """Tell the agent, through the recent outcomes its next prompt shows, why its call did not run: the
    consecutive-same-tool cap (moved out of the loop's body) and a run-ending answer set aside (#1451). A failed outcome
    of ``tool`` carrying a ``SYSTEM:`` message; the list is trimmed to its newest ``max_recent``. Never
    ``pending_cli_input``: that single-slot user-input channel would overwrite real input.

    The note is SYSTEM-WRITTEN guidance (``system_note``), shown unframed (#1519): an instruction, so it never carries
    outside text. Callers name a tool only through ``content_safety.safe_tool_name`` (a model-proposed name is
    cleaned to ``[\\w-]``), and ``tool`` is cleaned here too. The checks below guard against a PROGRAMMER error
    only (model output cannot reach them once names are cleaned): one ``SYSTEM:`` line by the one splitter, no C0/C1
    control or format character, no frame-marker shape."""
    from maxim.utils.content_safety import defang_frame_markers, has_format_character, split_lines

    controls = any(ord(c) < 0x20 or 0x7F <= ord(c) < 0xA0 for c in message) or has_format_character(message)
    if not message.startswith("SYSTEM: ") or split_lines(message) != [message] or controls:
        raise ValueError(
            f"a system outcome note is one 'SYSTEM: ' line with no control character, got {message[:80]!r}"
        )
    if defang_frame_markers(message)[1]:
        raise ValueError(f"a system outcome note carries a frame-marker shape: {message[:80]!r}")
    tool = safe_tool_name(tool)
    recent_outcomes.append(
        {
            "tool": tool,
            "tool_name": tool,
            "success": False,
            "result": message,
            "error": error,
            "timestamp": time.time(),
            "system_note": True,
        }
    )
    if len(recent_outcomes) > max_recent:
        recent_outcomes.pop(0)
