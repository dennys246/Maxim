"""Typed dataclasses for agentic loop state (Phase 1 of loop modularization).

Replaces stringly-typed ``state.data["pending_*"]`` dicts with typed structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from maxim.utils.input_source import InputSource, as_input_source

if TYPE_CHECKING:
    from maxim.agents.llm_types import LLMProposal


@dataclass(frozen=True)
class PendingConfirmation:
    """A tool action awaiting the user's yes/no/modify, held on ``LoopController.pending_confirmation``.

    Built ONLY by ``from_proposal`` (#1133): ``source`` is the ``LLMProposal`` the action came from, so the
    confirmed action is credited to the situation it was PROPOSED in (``source.clusters``, the #1083
    rule), and ``tool_name`` is normalized once (``"unknown"`` when the action names none). Until #1133
    this lived in ``state.data["pending_confirmation"]`` as a dict and the proposal was dropped when the
    confirmation was asked, so the situation was lost.

    Runtime-ephemeral: lives on the controller for the ticks between the question and the answer, never
    persisted (``state.data``, which is snapshotted to disk, no longer carries it) and never crossing a
    wire, so CC3 forward-compat is out of scope.
    """

    action: dict[str, Any]
    reasoning: str
    confidence: float
    tool_name: str
    source: LLMProposal
    # Where the parked action came from (#1729): ``source.origin``, copied by ``from_proposal``, never recomputed;
    # the confirmation's ``approved_action_denial(origin=)`` reads it. UNKNOWN (gated like voice) by default.
    origin: InputSource = InputSource.UNKNOWN

    @classmethod
    def from_proposal(cls, proposal: LLMProposal) -> PendingConfirmation:
        """The one producer: the proposal the autonomy check parked for confirmation."""
        action = proposal.action or {}
        return cls(
            action=action,
            reasoning=proposal.reasoning,
            confidence=proposal.confidence,
            tool_name=action.get("tool_name") or "unknown",
            source=proposal,
            origin=as_input_source(getattr(proposal, "origin", InputSource.UNKNOWN)),
        )

    @property
    def params(self) -> dict[str, Any]:
        """The action's params; a non-dict value reads as ``{}`` (the executor's own guard)."""
        raw = self.action.get("params")
        return raw if isinstance(raw, dict) else {}

    def policy_view(self) -> dict[str, Any]:
        """The dict ``sim.resolve_confirmation`` (a ``ResponsePolicy``) has always read.

        A compatibility shape: ``ResponsePolicy.resolve_confirmation(confirmation: dict)`` is public and may be
        overridden by a user's subclass, so it keeps receiving the dict it always did, not this record."""
        return {
            "action": self.action,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "tool_name": self.tool_name,
        }


@dataclass
class PendingModification:
    """User requested changes to a proposed action."""

    original_action: dict[str, Any]
    original_reasoning: str
    original_tool_name: str
    user_modification: str
    timestamp: float


@dataclass
class TimeoutRetry:
    """LLM timed out; awaiting user decision on retry."""

    original_request: Any
    timeout_s: float


@dataclass
class PlanModificationContext:
    """Context for revising a rejected/modified plan."""

    original_plan: str | None
    original_action: dict[str, Any] | None
    user_modification: str | None


@dataclass
class ActionFollowup:
    """Pending follow-up after a tool with followup_type completes."""

    tool: str
    result: str | None
    original_query: str
    followup_type: str  # "process" | "respond" | "engage"
    mode: str
    timestamp: float
    # The EXECUTED tool declares its output untrusted (``Tool.untrusted_output``: it carries recalled or stored text
    # from outside the agent), stamped at dispatch after alias resolution, so the result is framed as external.
    untrusted_output: bool = False
    # Where the action it follows came from (#1729, O4): the parent proposal's origin, copied at construction; the
    # follow-up request inherits it. UNKNOWN (gated like voice) by default.
    origin: InputSource = InputSource.UNKNOWN
    # Who ``original_query``'s words came from (#1943, P3): the SHOWN query's own origin, read from the same request
    # as the text (``tool_dispatch._parent_of``), so the follow-up prompt's ``=== Original Request ===`` section is
    # labelled.
    # Not ``origin`` above, which is the least-trusted composite the voice gate reads. Required and keyword-only: a
    # construction site that forgets it is a ``TypeError``, never an unlabelled line.
    query_origin: InputSource = field(kw_only=True)
