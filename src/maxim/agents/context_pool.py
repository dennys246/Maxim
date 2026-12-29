"""Context pool for managing growing LLM context with summarization.

The context pool accumulates observations, agent states, and outcomes,
automatically summarizing when the pool exceeds a configurable size.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from maxim.time.agent_time import HOST_PERCEIVED_TIME, PerceivedTime
from maxim.utils.command_text import may_hold_command_text
from maxim.utils.input_source import InputSource, as_input_source
from maxim.utils.net import redact_urls
from maxim.utils.prompt_text import frame_external, sourced_line

if TYPE_CHECKING:
    from maxim.agents.bus import Percept

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ContextPoolConfig:
    """Configuration for the context pool."""

    # Maximum tokens before triggering summarization
    max_tokens: int = 2000

    # How many tokens the summary should target
    summary_target_tokens: int = 500

    # Maximum number of entries before forced summarization
    max_entries: int = 50

    # How many recent entries to always keep unsummarized
    keep_recent: int = 5

    # Whether to include agent states in context
    include_agent_states: bool = True

    # Whether to include tool outcomes in context
    include_outcomes: bool = True

    # Whether to include abstraction stream
    include_abstractions: bool = True

    # Persistence path (None = no persistence)
    persistence_path: str | None = None

    @classmethod
    def from_env(cls) -> ContextPoolConfig:
        """Load configuration from environment variables."""
        return cls(
            max_tokens=int(os.getenv("MAXIM_CONTEXT_POOL_MAX_TOKENS", "2000")),
            summary_target_tokens=int(os.getenv("MAXIM_CONTEXT_POOL_SUMMARY_TOKENS", "500")),
            max_entries=int(os.getenv("MAXIM_CONTEXT_POOL_MAX_ENTRIES", "50")),
            keep_recent=int(os.getenv("MAXIM_CONTEXT_POOL_KEEP_RECENT", "5")),
            include_agent_states=os.getenv("MAXIM_CONTEXT_POOL_AGENT_STATES", "true").lower() == "true",
            include_outcomes=os.getenv("MAXIM_CONTEXT_POOL_OUTCOMES", "true").lower() == "true",
            include_abstractions=os.getenv("MAXIM_CONTEXT_POOL_ABSTRACTIONS", "true").lower() == "true",
            persistence_path=os.getenv("MAXIM_CONTEXT_POOL_PATH"),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Entry Types
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class ContextEntry:
    """A single entry in the context pool.

    How it renders into a prompt (#1943 PR B, point 6) is decided at READ time (``render_entry``), never from the
    stored ``content``'s shape: ``live`` holds the raw words, their origin and a tool's raw result for an entry made
    in THIS process, and ``restored`` marks one read back from disk. Neither is written by ``to_dict``, so nothing on
    disk can claim an origin or a frame: ``from_dict`` always yields a restored entry with no live data."""

    timestamp: float
    entry_type: str  # "percept", "outcome", "agent_state", "abstraction", "summary"
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    live: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)  # never persisted
    restored: bool = field(default=False, compare=False)  # never persisted

    # Estimated token count (rough: ~4 chars per token). Counts the stored ``content``, not the rendered line (tags,
    # quotes, an outcome's frame): summarization triggers a little later than the prompt text's size suggests; the
    # prompt itself is cut by ``get_context_text(max_tokens=...)`` on what is rendered.
    @property
    def estimated_tokens(self) -> int:
        return max(1, len(self.content) // 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "type": self.entry_type,
            "content": self.content,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextEntry:
        """An entry read back from a file: restored, whatever type or metadata the file claims (#1943, Q2)."""
        return cls(
            timestamp=float(data.get("timestamp", 0)),
            entry_type=str(data.get("type", "unknown")),
            content=str(data.get("content", "")),
            metadata=dict(data.get("metadata", {})),
            restored=True,
        )


@dataclass
class AgentStateEntry:
    """Snapshot of an agent's state."""

    agent_name: str
    state: str
    goal: str | None
    last_action: str | None
    success: bool | None
    timestamp: float = field(default_factory=time.time)

    def to_context_entry(self) -> ContextEntry:
        parts = [f"Agent '{self.agent_name}' in state '{self.state}'"]
        if self.goal:
            parts.append(f"Goal: {self.goal}")
        if self.last_action:
            outcome = "succeeded" if self.success else "failed" if self.success is False else "pending"
            parts.append(f"Last action: {self.last_action} ({outcome})")
        return ContextEntry(
            timestamp=self.timestamp,
            entry_type="agent_state",
            content=" | ".join(parts),
            metadata={
                "agent": self.agent_name,
                "state": self.state,
                "success": self.success,
            },
            live={"kind": "builder"},  # the agent's own state line (#1943 PR B: rendered defanged, untagged)
        )


@dataclass
class AbstractionEntry:
    """High-level abstraction or insight."""

    category: str  # "pattern", "insight", "summary", "novelty"
    content: str
    confidence: float = 1.0
    source: str = "system"
    timestamp: float = field(default_factory=time.time)

    def to_context_entry(self) -> ContextEntry:
        return ContextEntry(
            timestamp=self.timestamp,
            entry_type="abstraction",
            content=f"[{self.category.upper()}] {self.content}",
            metadata={
                "category": self.category,
                "confidence": self.confidence,
                "source": self.source,
            },
            live={"kind": "builder"},  # an insight the agent formed (#1943 PR B: rendered defanged, untagged)
        )


@dataclass
class ConversationTurn:
    """A single turn in the conversation history. ``user_origin`` (who said ``user_input``, #1943 PR B) and
    ``restored`` are never persisted: a turn read back from disk is restored, its origin UNKNOWN (owner decision Q2)."""

    user_input: str
    assistant_response: str
    timestamp: float = field(default_factory=time.time)
    tool_used: str | None = None  # e.g., "respond", "speak"
    user_origin: InputSource = InputSource.UNKNOWN
    restored: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "user": self.user_input,
            "assistant": self.assistant_response,
            "timestamp": self.timestamp,
            "tool": self.tool_used,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConversationTurn":
        return cls(
            user_input=str(data.get("user", "")),
            assistant_response=str(data.get("assistant", "")),
            timestamp=float(data.get("timestamp", time.time())),
            tool_used=data.get("tool"),
            restored=True,
        )

    def to_context_entry(self) -> ContextEntry:
        return ContextEntry(
            timestamp=self.timestamp,
            entry_type="conversation",
            content=f'User: "{self.user_input[:100]}" → Maxim: "{self.assistant_response[:100]}"',
            metadata={
                "user": self.user_input,
                "assistant": self.assistant_response,
                "tool": self.tool_used,
            },
            live=(
                {}
                if self.restored
                else {
                    "kind": "conversation",
                    "user": self.user_input,
                    "assistant": self.assistant_response,
                    "user_origin": self.user_origin,
                }
            ),
            restored=self.restored,
        )

    def lines(self) -> list[str]:
        """The turn as the two prompt lines of Conversation History, each ONE quoted line (``sourced_line``): the
        user's tagged by who said it, the reply untagged; both ``[restored, unverified]`` when read back from disk."""
        return [
            sourced_line(self.user_input, self.user_origin, lead="User:", restored=self.restored),
            sourced_line(self.assistant_response, None, lead="Maxim:", restored=self.restored),
        ]


def render_entry(entry: ContextEntry, *, framed: bool = True) -> str:
    """THE prompt text of one context-pool entry, built at read time (#1943 PR B, point 6), always ONE line.

    A restored entry is its stored ``content`` defanged whole and tagged ``[restored, unverified]``, whatever it
    claims to be. A live entry renders from its raw words: a percept's ``Heard:`` (voice) and ``User input:`` (its
    origin) lines tagged, a conversation's ``User:`` tagged and ``Maxim:`` not, an ``add_raw`` entry
    ``[source unverified]``, a summary with the summary tag, and an outcome's raw result framed as data on the spot
    (``framed``; a fresh nonce on every read, never stored) or, for a summarizer's input, collapsed unframed. An agent
    state or an abstraction (``kind`` "builder") is the agent's own text, defanged and collapsed to its line. Any other
    entry (no ``kind``: an embedder's ``ContextEntry``) is FAIL-CLOSED: ``[source unverified]``, like ``add_raw``."""
    from maxim.utils.content_safety import one_line_text

    if entry.restored:
        line = sourced_line(entry.content, InputSource.UNKNOWN, restored=True)
        return _secret_line("restored", line) if framed and _holds_command_text(entry) else line
    live = entry.live
    kind = live.get("kind")
    if kind == "percept":
        return _render_percept(live)
    if kind == "conversation":
        user = sourced_line(str(live["user"])[:100], live["user_origin"], lead="User:")
        return f"{user} → {sourced_line(str(live['assistant'])[:100], None, lead='Maxim:')}"
    if kind == "outcome":
        return _render_outcome(live, framed=framed)
    if kind == "raw":
        return sourced_line(entry.content, InputSource.UNKNOWN)
    if kind == "summary":
        line = sourced_line(live["summary"], lead="[Previous context summary]", summary=True)
        return _secret_line("summary", line) if framed and _holds_command_text(entry) else line
    if kind == "builder":
        return one_line_text(entry.content)
    return sourced_line(entry.content, InputSource.UNKNOWN)


def _holds_command_text(entry: ContextEntry) -> bool:
    """Whether *entry*'s text may hold a command's output (``utils/command_text.py``): an outcome by its tool, a
    summary by what it summarized. An entry read back from disk no longer says what a summary was made of, so a
    restored summary, and any type but the three that never hold a tool's text, counts as one that may."""
    if entry.entry_type == "outcome":
        return may_hold_command_text(entry.metadata.get("tool"))
    if entry.restored:
        return entry.entry_type not in ("percept", "agent_state", "conversation")
    return bool(entry.live.get("secret"))


def _secret_line(label: str, line: str) -> str:
    """*line* inside a frame marked secret, still one physical line."""
    return frame_external(f"context_{label}", line, secret=True).replace("\n", " ")


def _render_percept(live: dict[str, Any]) -> str:
    from maxim.utils.content_safety import one_line_text

    parts = []
    if live.get("transcript"):
        parts.append(sourced_line(str(live["transcript"])[:100], InputSource.VOICE, lead="Heard:"))
    if live.get("saw"):
        parts.append(f"Saw: {one_line_text(', '.join(str(label) for label in live['saw']))}")
    if live.get("cli_input"):
        parts.append(sourced_line(str(live["cli_input"])[:100], live.get("origin"), lead="User input:"))
    parts.extend(live.get("notes", ()))
    return " | ".join(parts)


def _render_outcome(live: dict[str, Any], *, framed: bool) -> str:
    """``Tool 'x' succeeded: <frame>``: the raw result (or error) cut to 100 characters, collapsed, then framed on ONE
    physical line, so the line truncators can never orphan a frame body and the words cannot forge a line (B7)."""
    from maxim.modes.definitions import output_is_external
    from maxim.utils.content_safety import frame_tool_output, one_line_text, safe_tool_name

    tool = str(live.get("tool", ""))
    head = f"Tool '{safe_tool_name(tool)}' {'succeeded' if live.get('success') else 'failed'}"
    raw = str(live.get("raw") or "")
    if not raw:
        return head
    text = one_line_text(raw[:100])
    if not framed:
        return f"{head}: {text}"
    external = output_is_external(tool, untrusted_output=bool(live.get("untrusted_output")))
    frame = frame_tool_output(tool, text, external=external, secret=may_hold_command_text(tool))
    return f"{head}: {frame.replace(chr(10), ' ')}"


# ─────────────────────────────────────────────────────────────────────────────
# Context Pool
# ─────────────────────────────────────────────────────────────────────────────


class ContextPool:
    """
    Growing context pool with automatic summarization.

    The pool accumulates:
    - Percept summaries (what Maxim observed)
    - Agent states (what agents are doing)
    - Tool outcomes (what happened)
    - Abstractions (high-level insights)

    When the pool exceeds max_tokens or max_entries, older entries
    are summarized into a compact summary, keeping recent entries intact.
    """

    def __init__(
        self,
        config: ContextPoolConfig | None = None,
        summarizer: Callable[[str], str] | None = None,
        *,
        port: PerceivedTime = HOST_PERCEIVED_TIME,
    ):
        # The calendar an entry's stamp renders in (I1, world clock A-pre PR 2). Only the render moves: the stamps
        # themselves stay on the wall until the stamp half (D-WC6).
        self._port = port
        self.config = config or ContextPoolConfig()
        self._summarizer = summarizer
        self._entries: list[ContextEntry] = []
        self._summaries: list[str] = []  # Accumulated summaries
        self._restored_summaries = 0  # how many of ``_summaries`` (the first ones) were read back from disk (#1943 Q2)
        self._secret_summaries: set[int] = set()  # which of ``_summaries`` may hold a command's output (this process)
        self._conversation_history: list[ConversationTurn] = []  # Conversation turns
        self._lock = threading.RLock()  # RLock for reentrant safety
        self._total_observations = 0

        # Performance: running token total (O(1) instead of O(n) per add)
        self._total_tokens = 0

        # Load from persistence if configured
        if self.config.persistence_path:
            self._load()

    def set_summarizer(self, summarizer: Callable[[str], str]) -> None:
        """Set the LLM summarizer function."""
        self._summarizer = summarizer

    # ─────────────────────────────────────────────────────────────────────────
    # Adding Entries
    # ─────────────────────────────────────────────────────────────────────────

    def add_percept(self, percept: Percept) -> None:
        """Add a percept observation to the pool."""
        # Convert percept to compact string representation
        parts = []

        if percept.transcript_chunk:
            parts.append(f'Heard: "{percept.transcript_chunk[:100]}"')

        if percept.detections:
            objects = [d.get("label", "object") for d in percept.detections[:5]]
            parts.append(f"Saw: {', '.join(objects)}")

        if percept.cli_input:
            parts.append(f'User input: "{percept.cli_input[:100]}"')

        notes = []  # the builder's own markers, rendered as they are
        if percept.has_maxim_keyword:
            notes.append("(addressed directly)")

        if percept.novelty > 0.5:
            notes.append(f"[novelty: {percept.novelty:.1f}]")
        parts.extend(notes)

        if not parts:
            return  # Nothing notable to record

        content = " | ".join(parts)
        entry = ContextEntry(
            timestamp=percept.timestamp,
            entry_type="percept",
            content=content,
            metadata={
                "source": percept.source,
                "salience": percept.salience,
                "novelty": percept.novelty,
            },
            live={  # the raw words and who said them, rendered at read time (#1943 PR B; never persisted)
                "kind": "percept",
                "transcript": percept.transcript_chunk or "",
                "saw": [d.get("label", "object") for d in (percept.detections or [])[:5]],
                "cli_input": percept.cli_input or "",
                "origin": as_input_source(getattr(percept, "origin", None)),
                "notes": notes,
            },
        )

        self._add_entry(entry)
        self._total_observations += 1

    def add_outcome(
        self,
        tool_name: str,
        success: bool,
        result_summary: str | None = None,
        error: str | None = None,
        *,
        untrusted_output: bool = False,
    ) -> None:
        """Add a tool execution outcome. The prompt shows its result framed as data, built at read time from the raw
        text kept here (``render_entry``, #1943 B7): ``untrusted_output`` frames it external, like a follow-up."""
        if not self.config.include_outcomes:
            return

        status = "succeeded" if success else "failed"
        parts = [f"Tool '{tool_name}' {status}"]
        if result_summary:
            raw = result_summary
        elif error:
            raw = redact_urls(error)[:100]  # reduce, then cut: this text reaches the prompt (#1801)
        else:
            raw = ""
        if raw:
            parts.append(f": {raw[:100]}")
        content = "".join(parts)

        entry = ContextEntry(
            timestamp=time.time(),
            entry_type="outcome",
            content=content,
            metadata={
                "tool": tool_name,
                "success": success,
            },
            live={
                "kind": "outcome",
                "tool": tool_name,
                "success": success,
                "raw": raw,
                "untrusted_output": untrusted_output,
            },
        )
        self._add_entry(entry)

    def add_agent_state(self, state: AgentStateEntry) -> None:
        """Add an agent state snapshot."""
        if not self.config.include_agent_states:
            return
        self._add_entry(state.to_context_entry())

    def add_abstraction(self, abstraction: AbstractionEntry) -> None:
        """Add a high-level abstraction."""
        if not self.config.include_abstractions:
            return
        self._add_entry(abstraction.to_context_entry())

    def add_raw(self, entry_type: str, content: str, **metadata: Any) -> None:
        """Add a raw entry (embedder API). Nobody can say who wrote it, so it renders ``[source unverified]``."""
        entry = ContextEntry(
            timestamp=time.time(),
            entry_type=entry_type,
            content=content,
            metadata=metadata,
            live={"kind": "raw"},
        )
        self._add_entry(entry)

    def add_conversation_turn(
        self,
        user_input: str,
        assistant_response: str,
        tool_used: str | None = None,
        *,
        user_origin: InputSource = InputSource.UNKNOWN,
    ) -> None:
        """Add a conversation turn (user input + assistant response pair), with who said the input (#1943 PR B;
        UNKNOWN, rendered unverified, unless the caller says)."""
        turn = ConversationTurn(
            user_input=user_input,
            assistant_response=assistant_response,
            tool_used=tool_used,
            user_origin=as_input_source(user_origin),
        )
        with self._lock:
            self._conversation_history.append(turn)
            # Keep only recent conversation history (last 20 turns)
            if len(self._conversation_history) > 20:
                self._conversation_history = self._conversation_history[-20:]

        # Also add as context entry for the general pool
        self._add_entry(turn.to_context_entry())

    def get_conversation_history(self, max_turns: int = 10) -> list[dict[str, Any]]:
        """Get recent conversation history as list of dicts."""
        with self._lock:
            turns = self._conversation_history[-max_turns:]
            return [turn.to_dict() for turn in turns]

    def get_conversation_text(self, max_turns: int = 10) -> str:
        """Get conversation history formatted as text for prompts: two ONE-line, tagged lines per turn
        (``ConversationTurn.lines``, #1943 PR B), so a line break in either cannot forge a ``User:`` turn."""
        with self._lock:
            turns = self._conversation_history[-max_turns:]
            return "\n".join(line for turn in turns for line in turn.lines())

    def _add_entry(self, entry: ContextEntry) -> None:
        """Add entry and trigger summarization if needed."""
        with self._lock:
            self._entries.append(entry)

            # O(1) token update instead of O(n) sum
            self._total_tokens += entry.estimated_tokens

            # Check if summarization is needed (now O(1))
            if self._total_tokens > self.config.max_tokens or len(self._entries) > self.config.max_entries:
                self._summarize_old_entries()

    # ─────────────────────────────────────────────────────────────────────────
    # Summarization
    # ─────────────────────────────────────────────────────────────────────────

    def _summarize_old_entries(self) -> None:
        """Summarize older entries to reduce context size."""
        if len(self._entries) <= self.config.keep_recent:
            return

        # Split into old (to summarize) and recent (to keep)
        old_entries = self._entries[: -self.config.keep_recent]
        recent_entries = self._entries[-self.config.keep_recent :]

        # Build text to summarize
        text_to_summarize = self._entries_to_text(old_entries)

        # Get summary from LLM or use fallback
        if self._summarizer:
            try:
                summary = self._summarizer(text_to_summarize)
            except Exception as e:
                logger.warning(f"Summarization failed: {e}")
                summary = self._fallback_summarize(old_entries)
        else:
            summary = self._fallback_summarize(old_entries)

        # Store summary and replace entries
        secret = any(_holds_command_text(e) for e in old_entries)
        if secret:
            self._secret_summaries.add(len(self._summaries))
        self._summaries.append(summary)

        # Create summary entry
        summary_entry = ContextEntry(
            timestamp=time.time(),
            entry_type="summary",
            content=f"[Previous context summary] {summary}",
            metadata={"entries_summarized": len(old_entries)},
            live={"kind": "summary", "summary": summary, "secret": secret},
        )

        self._entries = [summary_entry] + recent_entries

        # Recalculate token total after major modification
        self._total_tokens = sum(e.estimated_tokens for e in self._entries)

        logger.debug(f"Summarized {len(old_entries)} entries into {summary_entry.estimated_tokens} tokens")

    def _fallback_summarize(self, entries: list[ContextEntry]) -> str:
        """Create a simple summary without LLM, from each entry's tagged, unframed render (#1943 PR B: a summary never
        holds a frame, and the tags of the lines it summarizes ride into it)."""
        # Group by type
        by_type: dict[str, list[str]] = {}
        for entry in entries:
            by_type.setdefault(entry.entry_type, []).append(render_entry(entry, framed=False))

        parts = []
        for entry_type, contents in by_type.items():
            if len(contents) <= 2:
                parts.append(f"{entry_type}: {'; '.join(contents)}")
            else:
                parts.append(f'{entry_type}: {len(contents)} events including "{contents[-1][:50]}..."')

        return " | ".join(parts)

    def _stamp_prefix(self, entry: ContextEntry) -> str:
        """``[HH:MM:SS] `` for *entry*'s stamp as the port perceives it; nothing when the port declares no calendar."""
        perceived = self._port.perceive(entry.timestamp)
        return "" if perceived is None else f"[{perceived.strftime('%H:%M:%S')}] "

    def _entries_to_text(self, entries: list[ContextEntry]) -> str:
        """Convert entries to plain text for summarization: each entry's tagged, unframed render (#1943 PR B, Q3)."""
        lines = []
        for entry in entries:
            lines.append(f"{self._stamp_prefix(entry)}{render_entry(entry, framed=False)}")
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────────
    # Context Retrieval
    # ─────────────────────────────────────────────────────────────────────────

    def _summary_line(self, i: int) -> str:
        """The *i*-th kept summary as one line, framed when it may hold a command's output (a restored one may)."""
        restored = i < self._restored_summaries
        line = sourced_line(self._summaries[i], summary=True, restored=restored)
        return _secret_line("summary", line) if restored or i in self._secret_summaries else line

    def get_context_text(self, max_tokens: int | None = None) -> str:
        """Get the full context as text for LLM prompts, rendered at read time (``render_entry``, #1943 PR B): every
        line is one entry, tagged by its origin; a summary line carries the summary tag. Never cached: an outcome's
        frame takes a fresh nonce on every read (B7). ``max_tokens`` keeps the NEWEST whole lines that fit, never a
        cut through a line: a section header may go while lines under it stay (each carries its own tag), and a single
        line longer than the whole budget gives an empty text."""
        with self._lock:
            parts = []
            if self._summaries:
                parts.append("=== Historical Context ===")
                start = max(0, len(self._summaries) - 3)  # Keep last 3 summaries; a restored one is tagged so
                parts.extend(self._summary_line(i) for i in range(start, len(self._summaries)))

            # Add current entries
            if self._entries:
                parts.append("=== Recent Observations ===")
                for entry in self._entries:
                    parts.append(f"{self._stamp_prefix(entry)}{render_entry(entry)}")

            if max_tokens is not None:
                max_chars, kept, size = max_tokens * 4, [], 0
                for line in reversed(parts):
                    if size + len(line) + 1 > max_chars:
                        break
                    kept.append(line)
                    size += len(line) + 1
                parts = kept[::-1]
            return "\n".join(parts)

    def get_recent_entries(self, count: int = 10) -> list[ContextEntry]:
        """Get the most recent entries."""
        with self._lock:
            return self._entries[-count:]

    def get_entries_by_type(self, entry_type: str) -> list[ContextEntry]:
        """Get all entries of a specific type."""
        with self._lock:
            return [e for e in self._entries if e.entry_type == entry_type]

    @property
    def stats(self) -> dict[str, Any]:
        """Get pool statistics."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "summaries": len(self._summaries),
                "conversation_turns": len(self._conversation_history),
                "estimated_tokens": self._total_tokens,  # Use cached total (O(1))
                "total_observations": self._total_observations,
                "types": list(set(e.entry_type for e in self._entries)),
            }

    # ─────────────────────────────────────────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Load from persistence file."""
        if not self.config.persistence_path:
            return

        try:
            if os.path.exists(self.config.persistence_path):
                with open(self.config.persistence_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                from maxim.utils.format_version import check_format_version

                check_format_version(data, "context_pool", log=logger)
                self._entries = [ContextEntry.from_dict(e) for e in data.get("entries", [])]
                self._summaries = [str(s) for s in data.get("summaries", [])]
                self._restored_summaries = len(self._summaries)  # nothing on disk is trusted (#1943 Q2)
                self._conversation_history = [
                    ConversationTurn.from_dict(t) for t in data.get("conversation_history", [])
                ]
                self._total_observations = data.get("total_observations", 0)

                # Initialize token count from loaded entries
                self._total_tokens = sum(e.estimated_tokens for e in self._entries)

                logger.info(
                    f"Loaded context pool: {len(self._entries)} entries, "
                    f"{len(self._summaries)} summaries, {len(self._conversation_history)} conversation turns"
                )
        except Exception as e:
            logger.warning(f"Failed to load context pool: {e}")

    def save(self) -> None:
        """Save to persistence file."""
        if not self.config.persistence_path:
            return

        try:
            with self._lock:
                data = {
                    "entries": [e.to_dict() for e in self._entries],
                    "summaries": self._summaries,
                    "conversation_history": [t.to_dict() for t in self._conversation_history],
                    "total_observations": self._total_observations,
                    "saved_at": time.time(),
                }

            from maxim.utils.atomic_io import atomic_write_json
            from maxim.utils.format_version import with_format_version

            atomic_write_json(self.config.persistence_path, with_format_version(data))

        except Exception as e:
            logger.warning(f"Failed to save context pool: {e}")

    def clear(self) -> None:
        """Clear all entries, summaries, and conversation history."""
        with self._lock:
            self._entries.clear()
            self._summaries.clear()
            self._restored_summaries = 0
            self._secret_summaries.clear()
            self._conversation_history.clear()
            self._total_observations = 0


# ─────────────────────────────────────────────────────────────────────────────
# Summarization Prompt Builder
# ─────────────────────────────────────────────────────────────────────────────


def build_summarization_prompt(context_text: str, target_tokens: int = 500) -> str:
    """Build a prompt for LLM summarization of context."""
    return f"""Summarize the following observations into a compact summary.
Keep the most important information: what was observed, what happened, and key outcomes.
Target length: approximately {target_tokens} tokens.

Context to summarize:
{context_text}

Summary:"""
