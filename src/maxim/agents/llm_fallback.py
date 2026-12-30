"""Fallback behavior for the LLM worker.

Contains:
- ReasoningCarryover buffer for decision+outcome tracking
- FallbackBehavior class for when LLM is unavailable
- Re-exported from ``maxim.turn.fallback`` (B2 #1352): the regex patterns and functions for arithmetic/math
  evaluation, and the standalone fallback generation for a missing or unparseable model reply (delegated from
  LLMWorker). The pre-model canned answers (``generate_simple_answer``) were deleted by #1689: a keyword match is not
  a decision.
"""

from __future__ import annotations

import threading
import time
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from maxim.agents.llm_types import LLMProposal

# The math evaluators and the fallback text live in ``maxim.turn.fallback`` (B2 #1352: both loops answer a lost reply
# the same way); re-exported here under their old names.
from maxim.turn.fallback import (  # noqa: F401
    _ARITHMETIC_PATTERN,
    _SIMPLE_OPS,
    _TRAILING_OP_PATTERN,
    _UNARY_MATH_PATTERNS,
    evaluate_simple_arithmetic,
    evaluate_unary_math,
    generate_llm_fallback,
)
from maxim.utils.command_text import may_hold_command_text
from maxim.utils.content_safety import one_line_text
from maxim.utils.prompt_text import frame_external
from maxim.utils.prompts import get_fallback_responses

if TYPE_CHECKING:
    from maxim.agents.bus import Percept

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reasoning Carryover
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ReasoningEntry:
    """A single decision+outcome record for carryover."""

    action_tool: str
    reasoning: str
    success: bool
    result_summary: str
    timestamp: float = field(default_factory=time.time)

    def to_prompt_line(self) -> str:
        """Compact one-liner for prompt injection."""
        status = "OK" if self.success else "FAIL"
        reason = self.reasoning[:80] if self.reasoning else ""
        summary = self.result_summary[:100] if self.result_summary else ""
        if "TOOL_OUTPUT" in summary:  # a cut through a recalled frame never shows its body bare (Session R, rule 2)
            from maxim.utils.content_safety import drop_unbalanced_frames

            summary = drop_unbalanced_frames(summary)[0]
        if summary and may_hold_command_text(self.action_tool):  # framed on one line, so no truncator can cut it open
            summary = frame_external(self.action_tool, one_line_text(summary), secret=True).replace("\n", " ")
        return f"- {self.action_tool}: {reason} [{status}: {summary}]"


class ReasoningCarryover:
    """Rolling buffer of recent decision+outcome summaries.

    Thread-safe. Injected into the next LLM prompt as working memory
    so the model can reason about its own prior decisions.
    """

    # The section's header. The prompt builder adds the body header-separate (a private section).
    PROMPT_HEADER = "=== Recent Decisions (Working Memory) ==="

    def __init__(self, max_entries: int = 5) -> None:
        self._max_entries = max_entries
        self._entries: list[ReasoningEntry] = []
        self._lock = threading.Lock()

    def record(
        self,
        tool_name: str,
        reasoning: str,
        success: bool,
        result_summary: str,
    ) -> None:
        """Record a decision+outcome. Evicts oldest if over max."""
        entry = ReasoningEntry(
            action_tool=tool_name,
            reasoning=reasoning,
            success=success,
            result_summary=result_summary,
        )
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]

    def get_prompt_body(self) -> str:
        """The entries, one line each, without the header ("" when there are none)."""
        with self._lock:
            return "\n".join(entry.to_prompt_line() for entry in self._entries)

    def clear(self) -> None:
        """Wipe the buffer."""
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


# ─────────────────────────────────────────────────────────────────────────────
# Fallback Behavior
# ─────────────────────────────────────────────────────────────────────────────


class FallbackBehavior:
    """Default behaviors when LLM is unavailable."""

    @staticmethod
    def get_fallback_action(
        mode_name: str,
        percept: Percept | None,
        internet_access: bool = False,
    ) -> dict[str, Any] | None:
        """Return safe default action for mode."""
        if percept is None:
            return None

        # Hard overrides always work
        if percept.hard_override:
            return {
                "tool_name": "maxim_command",
                "params": {"command": percept.hard_override},
            }

        # Mode-specific fallbacks
        if mode_name == "observe":
            # In observe mode, just focus on interests (passive)
            return {"tool_name": "focus_interests", "params": {}}

        if not percept.has_maxim_keyword:
            return None

        fallback_config = get_fallback_responses()
        if not isinstance(fallback_config, dict):
            fallback_config = {}
        llm_unavailable = fallback_config.get("llm_unavailable")
        if not isinstance(llm_unavailable, dict):
            llm_unavailable = {}

        normalized_mode = mode_name.replace("_", "-")
        default_messages = {
            "reflection": "I heard you. I'm in reflection mode - give me a moment to gather my thoughts.",
            "active-assistance": "I'm here but processing is delayed. One moment.",
        }
        message = llm_unavailable.get(normalized_mode)
        if message is None:
            message = default_messages.get(normalized_mode)

        if message:
            return {
                "tool_name": "speak",
                "params": {"text": str(message)},
            }

        # Default: do nothing safely
        return None

    @staticmethod
    def get_fallback_proposal(
        mode_name: str,
        percept: Percept | None,
        internet_access: bool = False,
    ) -> LLMProposal:
        """Create a fallback proposal when LLM is unavailable."""
        action = FallbackBehavior.get_fallback_action(mode_name, percept, internet_access)

        return LLMProposal(
            request_id=f"fallback-{time.time_ns()}",
            action=action,
            reasoning="LLM unavailable, using fallback behavior",
            strategy_used="fallback",
            degraded=True,
            confidence=0.5 if action else 0.0,
            mode_goal_achieved=False,
            citations=[],
            latency_ms=0.0,
            error="LLM unavailable",
        )
