"""The LLM stall surfacing, moved out of ``runtime/loop_intake.py::_drop_skipped_fallback`` (B2 #1352).

After ``LLM_STALL_THRESHOLD`` consecutive LLM failures in a sim, a synthetic ``_llm_unavailable`` action is recorded so
the bridge's settle loop detects activity and exits instead of spinning for 120 s. The record is built here
(``llm_unavailable_record``), so both loops write the same shape; where it goes is the caller's: the world's action
sink, injected as ``report_unavailable`` (``None`` when the run has no sink, and then nothing is recorded and the count
is carried).

The code LOGS on the ``maxim.runtime.agent_loop`` logger, the name its records have always had.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from maxim.simulation.sinks import LLM_UNAVAILABLE, ActionRecord

# The SAME logger object as ``agent_loop.logger`` (logging returns one logger per name), so records keep the
# ``maxim.runtime.agent_loop`` name.
logger = logging.getLogger("maxim.runtime.agent_loop")

LLM_STALL_THRESHOLD = 1  # Surface immediately — only one fallback per LLM request


def llm_unavailable_record(consecutive_failures: int) -> ActionRecord:
    """The synthetic ``_llm_unavailable`` action a stall is surfaced as (``sinks.LLM_UNAVAILABLE``)."""
    return ActionRecord(
        timestamp=time.time(),
        tool_name=LLM_UNAVAILABLE,
        tool_args={},
        result_success=False,
        result_output=None,
        result_error=f"LLM unavailable after {consecutive_failures} consecutive failures",
    )


def surface_llm_stall(
    consecutive_failures: int, *, report_unavailable: Callable[[ActionRecord], Any] | None, sim: Any
) -> int:
    """Stall detection: at ``LLM_STALL_THRESHOLD`` consecutive failures, with an action sink to report to, record the
    ``_llm_unavailable`` action, tell the operator (``sim.log``) and return 0 (reset, so the sink is not flooded);
    otherwise return the count unchanged."""
    if consecutive_failures >= LLM_STALL_THRESHOLD and report_unavailable is not None:
        report_unavailable(llm_unavailable_record(consecutive_failures))
        sim.log(
            "EXEC",
            f"LLM stall detected ({consecutive_failures} failures) — surfacing to bridge",
        )
        logger.warning(
            "LLM stall: %d consecutive fallbacks dropped, surfacing _llm_unavailable to bridge",
            consecutive_failures,
        )
        consecutive_failures = 0  # Reset so we don't flood
    return consecutive_failures
