"""Autonomy system for graduated agent control.

Provides three autonomy levels (PLANNING, SUPERVISED, AUTONOMOUS) with
associated policies, safety constraints, and transition management.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Protocol

from maxim.utils.input_source import (
    HUMAN_APPROVERS,
    PLANNING_GATE_APPROVERS,
    VOICE_CEILING_APPROVERS,
    VOICE_GATED_ORIGINS,
    InputSource,
    gated_origin_label,
    needs_person_detail,
)

if TYPE_CHECKING:  # llm_types imports this module at runtime: a runtime import here would be circular
    from maxim.agents.llm_types import LLMProposal

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────


class AutonomyLevel(Enum):
    """Graduated autonomy levels for agent operation."""

    PLANNING = "planning"  # Propose only, human approves all
    SUPERVISED = "supervised"  # Act within bounds, escalate edge cases
    AUTONOMOUS = "autonomous"  # Full agency within safety constraints


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Violation:
    """A safety constraint violation."""

    constraint_name: str
    description: str
    severity: str  # "warning", "error", "critical"
    timestamp: float = field(default_factory=time.time)
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApprovalPattern:
    """A pattern of previously approved actions for pattern matching."""

    tool_name: str
    param_patterns: dict[str, Any] = field(default_factory=dict)
    approved_at: float = field(default_factory=time.time)
    approved_count: int = 1
    description: str = ""

    def matches(self, proposal: Proposal) -> bool:
        """Check if this pattern matches a proposal."""
        if proposal.action is None:
            return False

        action_tool = proposal.action.get("tool_name", "")
        if action_tool != self.tool_name:
            return False

        # Check param patterns (simple prefix/exact matching)
        action_params = proposal.action.get("params", {})
        for key, pattern in self.param_patterns.items():
            if key not in action_params:
                return False
            if pattern != "*" and action_params[key] != pattern:
                return False

        return True


# The typed outcome of an autonomy check (#1185 corrected decision A, 2026-11-21): ``allow`` runs; ``confirm`` is a
# reason a HUMAN approval satisfies (the tool is outside ``allowed_tools``, it requires confirmation, a CWD write,
# a sandbox execute, the PLANNING level); ``refuse`` is a reason no approval lifts (the pause, a forbid, the
# confidence floor). Replaces the substring match on "requires confirmation" / "requires approval".
class VerdictKind(str, Enum):
    """An autonomy check's kind (``ActionVerdict.kind``)."""

    ALLOW = "allow"
    CONFIRM = "confirm"
    REFUSE = "refuse"


VERDICT_ALLOW = VerdictKind.ALLOW
VERDICT_CONFIRM = VerdictKind.CONFIRM
VERDICT_REFUSE = VerdictKind.REFUSE

# Why an APPROVED action is still refused (``AutonomyController.approved_action_denial``), the typed
# ``plan_refused`` reasons: the safety blocker, the confidence floor, and a reason only a person may satisfy when the
# approval was a machine's (the non-interactive auto-approve).
APPROVAL_BLOCKED = "blocked"
APPROVAL_NOT_PERMITTED = "not_permitted"
APPROVAL_NEEDS_PERSON = "needs_person"

# The voice-turn gate (#1729): the rate cap's refusal reason, and its default (owner-decided, open to objection):
# the cap itself is a REQUIRED constructor keyword (no silent default): production builders pass the configured
# value (``config_loader.resolve_voice_max_actions_per_minute``, default 6).
VOICE_RATE_CAP_REASON = "voice rate cap"
_VOICE_RATE_WINDOW_S = 60.0


class ToolResolverLike(Protocol):
    """What the controller asks about a call's tool (#1729): ``runtime/tool_policy.py::ToolResolver`` (built from the
    run's registry) or its fail-closed ``UNBOUND_TOOL_RESOLVER``. ``agents/`` may import neither ``tools/`` nor
    ``runtime/`` (LAYER_RULES), so the effect check itself (``exceeds(call_effect, VOICE_CEILING)`` and ``bounded_actuation``) lives in the
    resolver and the controller reads only its answer."""

    def within_voice_ceiling(self, tool_name: str, params: Any) -> bool: ...


@dataclass(frozen=True)
class ActionVerdict:
    """One autonomy check's outcome: ``kind`` (``VERDICT_*``), the reason (``None`` when allowed) and, for a
    ``confirm``, who may satisfy it (``satisfied_by``: the approver sources whose "yes" lifts it; the level's
    confirmable reasons are ``HUMAN_APPROVERS``, and the voice ceiling's is ``VOICE_CEILING_APPROVERS``, #1729).

    Runtime-ephemeral (returned and read in one call), so CC3 does not apply."""

    kind: VerdictKind
    reason: str | None = None
    satisfied_by: frozenset[InputSource] = frozenset()
    # For a ``confirm``: what needs the approval, in plain words for the person ("a tool outside the allow-list").
    cause: str = ""
    # The voice ceiling's confirm (#1729): only a typed operator satisfies it, and with no typed channel it is
    # refused at once instead of parked (``loop_execute.gate_voice_confirm``).
    voice_ceiling: bool = False
    # The voice rate cap's refusal (#1729): booked as a machine refusal (no NAc) and spoken, never a hard rejection.
    voice_rate_cap: bool = False

    @property
    def voice_gated(self) -> bool:
        """Whether the voice gate (its ceiling or its rate cap) decided this verdict (#1729)."""
        return self.voice_ceiling or self.voice_rate_cap

    def __post_init__(self) -> None:
        """A ``confirm`` names who may satisfy it; ``allow`` and ``refuse`` name no one (#1185)."""
        if (self.kind is VerdictKind.CONFIRM) != bool(self.satisfied_by):
            raise ValueError(f"ActionVerdict {self.kind.value}: satisfied_by {sorted(self.satisfied_by)}")

    @property
    def allowed(self) -> bool:
        return self.kind == VERDICT_ALLOW

    @property
    def needs_confirmation(self) -> bool:
        return self.kind == VERDICT_CONFIRM


@dataclass
class Proposal:
    """A proposed action awaiting approval."""

    id: str
    action: dict[str, Any] | None
    reasoning: str
    confidence: float
    strategy_used: str | None = None
    mode_goal_achieved: bool = False
    citations: list[dict[str, str]] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    status: str = "pending"  # "pending", "approved", "rejected", "expired"
    approved_by: str | None = None
    rejected_reason: str | None = None
    # The ``LLMProposal`` this was queued from (#1083, owner decision 2026-10-04: credit keys to
    # PROPOSAL time). The approved path reads the situation (``cluster_id``/``clusters``, and
    # ``cluster_margins`` for #1085) from it, so nothing is copied and nothing can drift.
    # ``None`` for a Proposal built outside the loop. Not persisted (``to_dict`` omits the queue).
    source: LLMProposal | None = None
    # Who approved it (#1185): an embedder's ``approve`` is a person's; the non-interactive auto-approve is the
    # loop's own, which lifts only the PLANNING gate (``approved_action_denial(approver=)``).
    approver: InputSource = InputSource.OPERATOR
    # Where the action came from (#1729): copied from ``source.origin`` (the ``LLMProposal`` it was queued from),
    # never recomputed; the drain's ``approved_action_denial(origin=)`` reads it. UNKNOWN (gated like voice) when built
    # outside the loop.
    origin: InputSource = InputSource.UNKNOWN


@dataclass
class AutonomyRequest:
    """Agent request for higher autonomy level."""

    current: AutonomyLevel
    requested: AutonomyLevel
    duration: float | None = None  # seconds, None = indefinite
    justification: str = ""
    timestamp: float = field(default_factory=time.time)
    status: str = "pending"  # "pending", "approved", "rejected", "unavailable" (no approver attached)


@dataclass
class AuditEntry:
    """Audit log entry for all actions and decisions."""

    timestamp: float
    autonomy_level: AutonomyLevel
    mode: str
    action_type: str  # "proposed", "approved", "executed", "rejected", "escalated"
    action: dict[str, Any] | None
    reasoning: str
    confidence: float = 0.0
    citations: list[dict[str, str]] = field(default_factory=list)
    source_urls: list[str] = field(default_factory=list)
    salient_extracts: list[str] = field(default_factory=list)
    outcome: str | None = None
    human_involved: bool = False
    error: str | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Safety Constraints
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class SafetyConstraints:
    """Hard limits that apply even in AUTONOMOUS mode."""

    # Absolute forbidden actions (cannot be overridden)
    forbidden_tools: frozenset[str] = frozenset(
        {
            "execute_file",  # Unless explicitly enabled
            "delete_file",
            "system_shutdown",
        }
    )

    # Rate limits
    max_actions_per_second: float = 5.0
    max_mode_switches_per_hour: int = 20
    max_consecutive_failures: int = 5

    # Resource limits
    max_memory_mb: int = 1000
    max_cpu_percent: float = 80.0

    # Self-preservation
    min_battery_for_autonomous: float = 0.2
    require_network_for_autonomous: bool = False

    # Anomaly detection
    abort_on_unexpected_state: bool = True
    abort_on_safety_violation: bool = True

    def check_constraints(self, context: RuntimeContext) -> list[Violation]:
        """Check all safety constraints, return violations."""
        violations = []

        # Check forbidden tools
        if context.pending_tool and context.pending_tool in self.forbidden_tools:
            violations.append(
                Violation(
                    constraint_name="forbidden_tool",
                    description=f"Tool '{context.pending_tool}' is forbidden",
                    severity="critical",
                    context={"tool": context.pending_tool},
                )
            )

        # Check action rate
        if context.actions_last_second > self.max_actions_per_second:
            violations.append(
                Violation(
                    constraint_name="action_rate",
                    description=f"Action rate {context.actions_last_second:.1f}/s exceeds limit",
                    severity="warning",
                    context={"rate": context.actions_last_second},
                )
            )

        # Check consecutive failures
        if context.consecutive_failures >= self.max_consecutive_failures:
            violations.append(
                Violation(
                    constraint_name="consecutive_failures",
                    description=f"{context.consecutive_failures} consecutive failures",
                    severity="error",
                    context={"failures": context.consecutive_failures},
                )
            )

        # Check mode switch rate
        if context.mode_switches_last_hour > self.max_mode_switches_per_hour:
            violations.append(
                Violation(
                    constraint_name="mode_switch_rate",
                    description=f"{context.mode_switches_last_hour} mode switches in last hour",
                    severity="warning",
                    context={"switches": context.mode_switches_last_hour},
                )
            )

        # Check battery for autonomous
        if (
            context.autonomy_level == AutonomyLevel.AUTONOMOUS
            and context.battery_level is not None
            and context.battery_level < self.min_battery_for_autonomous
        ):
            violations.append(
                Violation(
                    constraint_name="low_battery",
                    description=f"Battery {context.battery_level:.0%} too low for autonomous",
                    severity="error",
                    context={"battery": context.battery_level},
                )
            )

        return violations


@dataclass
class RuntimeContext:
    """Context for safety constraint checking."""

    autonomy_level: AutonomyLevel
    pending_tool: str | None = None
    actions_last_second: float = 0.0
    consecutive_failures: int = 0
    mode_switches_last_hour: int = 0
    battery_level: float | None = None
    memory_usage_mb: float = 0.0
    cpu_percent: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Supervision Policy
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PermissionDenial:
    """First-class denial record — inspectable and loggable."""

    tool_name: str
    reason: str
    rule: str  # "forbidden_tool", "forbidden_prefix", "forbidden_category", "autonomy_level"


@dataclass
class SupervisionPolicy:
    """Defines what the agent can do autonomously in SUPERVISED mode."""

    # Tool permissions
    allowed_tools: set[str] = field(default_factory=set)
    forbidden_tools: set[str] = field(default_factory=set)

    # Confidence thresholds
    # 0.7 (#1185, 2026-11-21; was 0.8 with no recorded reason): the router's default proposal confidence
    # (``router.py`` fills a missing one with 0.7) and the value the CLI and the embodied runtime already pass, so
    # the default policy does not refuse the default proposal at the confidence floor.
    min_confidence_autonomous: float = 0.7
    min_confidence_with_explanation: float = 0.5

    # Impact limits
    max_actions_per_minute: int = 10
    requires_confirmation: set[str] = field(default_factory=set)  # Tool names

    # Deny-prefix and deny-category rules
    forbidden_prefixes: tuple[str, ...] = ()
    forbidden_categories: frozenset[str] = frozenset()

    # Escalation triggers
    escalate_on_repeated_failure: int = 3
    escalate_on_novel_situation: bool = True

    # Sandbox and filesystem policies
    sandbox_write_auto_approve: bool = True  # Sandbox writes don't need approval
    sandbox_execute_requires_approval: bool = True  # Sandbox execution needs approval
    cwd_write_requires_approval: bool = True  # CWD writes need approval in supervised

    def hard_deny(self, action: dict[str, Any]) -> str | None:
        """The policy's HARD denials, or ``None`` (#1085, owner decisions S7 and 2026-10-09): the forbidden
        prefixes, the forbidden categories and the forbidden tools. An approval does not lift these (it lifts only
        the level), so every approval is checked against them; ``verdict`` calls this first. Of its other checks the
        confidence floor also refuses an approved action, while the ``confirm`` reasons (``allowed_tools``,
        ``requires_confirmation``, the CWD-write and sandbox-execute rules) are what a person's approval satisfies
        (#1185 corrected owner decision A, ``AutonomyController.approved_action_denial``)."""
        tool_name = str(action.get("tool_name", "") or "")

        # Check forbidden prefixes
        for prefix in self.forbidden_prefixes:
            if tool_name.startswith(prefix):
                return f"Tool '{tool_name}' blocked by prefix rule: {prefix}"

        # Check forbidden categories
        tool_category = str(action.get("category", "") or "")
        if tool_category and tool_category in self.forbidden_categories:
            return f"Tool '{tool_name}' blocked by category: {tool_category}"

        if tool_name in self.forbidden_tools:
            return f"Tool '{tool_name}' is forbidden"
        return None

    def verdict(self, action: dict[str, Any], *, confidence: float | None = None) -> ActionVerdict:
        """The SUPERVISED policy's typed verdict (#1185 corrected decision A): ``refuse`` for the hard denials
        (``hard_deny``) and the confidence floor, which no approval lifts; ``confirm`` for the reasons a person's
        approval satisfies (outside ``allowed_tools``, ``requires_confirmation``, a CWD write, a sandbox execute);
        else ``allow``."""
        tool_name = str(action.get("tool_name", "") or "")

        denied = self.hard_deny(action)
        if denied is not None:
            return ActionVerdict(VERDICT_REFUSE, denied)

        if confidence is not None and confidence < self.min_confidence_autonomous:
            return ActionVerdict(VERDICT_REFUSE, f"Confidence {confidence:.2f} below threshold")

        if self.allowed_tools and tool_name not in self.allowed_tools:
            return ActionVerdict(
                VERDICT_CONFIRM,
                f"Tool '{tool_name}' requires approval",
                HUMAN_APPROVERS,
                "A tool outside the allow-list",
            )

        if tool_name in self.requires_confirmation:
            return ActionVerdict(
                VERDICT_CONFIRM, f"Tool '{tool_name}' requires confirmation", HUMAN_APPROVERS, f"{tool_name}"
            )

        # Check sandbox/filesystem-specific policies
        params = action.get("params", {})

        if tool_name in ("write_file", "edit_file"):  # both write a file (#1806 PR 0)
            path = str(params.get("path", ""))
            # Check if writing to sandbox (auto-approve) or CWD (requires approval)
            from maxim.utils.filesystem_policy import is_path_in_workspace

            if is_path_in_workspace(path):
                if self.sandbox_write_auto_approve:
                    return ActionVerdict(VERDICT_ALLOW)
            elif self.cwd_write_requires_approval:
                return ActionVerdict(
                    VERDICT_CONFIRM,
                    "CWD write requires approval in supervised mode",
                    HUMAN_APPROVERS,
                    "A write outside the workspace",
                )

        if tool_name == "execute_file":
            if self.sandbox_execute_requires_approval:
                return ActionVerdict(
                    VERDICT_CONFIRM, "Sandbox execution requires approval", HUMAN_APPROVERS, "Running a file"
                )

        return ActionVerdict(VERDICT_ALLOW)

    def can_execute(self, action: dict[str, Any], *, confidence: float | None = None) -> tuple[bool, str | None]:
        """Check if action can be executed autonomously: ``verdict``, as ``(allowed, reason)``."""
        v = self.verdict(action, confidence=confidence)
        return v.allowed, v.reason


# ─────────────────────────────────────────────────────────────────────────────
# Proposal Queue
# ─────────────────────────────────────────────────────────────────────────────


class ProposalQueue:
    """Holds proposals awaiting human approval in PLANNING mode."""

    def __init__(self, max_size: int = 100, expiry_seconds: float = 300.0):
        self._pending: deque[Proposal] = deque(maxlen=max_size)
        self._approved_patterns: list[ApprovalPattern] = []
        self._lock = threading.Lock()
        self._expiry_seconds = expiry_seconds

    def submit(self, proposal: Proposal) -> None:
        """Queue proposal for human review."""
        with self._lock:
            self._prune_expired()
            self._pending.append(proposal)

    def get_pending(self) -> list[Proposal]:
        """Get all pending proposals."""
        with self._lock:
            self._prune_expired()
            return [p for p in self._pending if p.status == "pending"]

    def approve(
        self, proposal_id: str, approved_by: str = "human", *, source: InputSource = InputSource.OPERATOR
    ) -> bool:
        """Approve a proposal. ``source``: who approved it (#1185); the non-interactive auto-approve passes
        ``InputSource.LOOP``, which lifts only the PLANNING gate (``Proposal.approver``)."""
        with self._lock:
            for proposal in self._pending:
                if proposal.id == proposal_id and proposal.status == "pending":
                    proposal.status = "approved"
                    proposal.approved_by = approved_by
                    proposal.approver = source
                    return True
            return False

    def reject(self, proposal_id: str, reason: str = "") -> bool:
        """Reject a proposal."""
        with self._lock:
            for proposal in self._pending:
                if proposal.id == proposal_id and proposal.status == "pending":
                    proposal.status = "rejected"
                    proposal.rejected_reason = reason
                    return True
            return False

    def get_approved(self) -> list[Proposal]:
        """Take EVERY approved proposal out of the queue at once (public API; kept for embedders).

        Warning: a bulk take bypasses the agent loop's drain and its blocker (``AutonomyController
        .approved_action_blocker``), and an entry taken here and not executed is lost. The loop itself uses
        ``pop_approved``, one entry at a time (#1085).
        """
        with self._lock:
            approved = [p for p in self._pending if p.status == "approved"]
            # Remove approved from queue
            for p in approved:
                self._pending.remove(p)
            return approved

    def pop_approved(self) -> Proposal | None:
        """Remove and return the OLDEST approved proposal, or ``None`` when none is approved (#1085).

        One at a time, so a caller that executes each before taking the next never holds approved entries
        outside the queue: if one execution raises, the rest are still here to be refused, not lost.
        """
        with self._lock:
            for proposal in self._pending:
                if proposal.status == "approved":
                    self._pending.remove(proposal)
                    return proposal
            return None

    def add_approval_pattern(self, pattern: ApprovalPattern) -> None:
        """Add a pattern for auto-approval in SUPERVISED mode."""
        with self._lock:
            self._approved_patterns.append(pattern)

    def matches_approved_pattern(self, proposal: Proposal) -> bool:
        """Check if proposal matches previously approved patterns."""
        with self._lock:
            for pattern in self._approved_patterns:
                if pattern.matches(proposal):
                    pattern.approved_count += 1
                    return True
            return False

    def _prune_expired(self) -> None:
        """Remove expired proposals (must hold lock)."""
        now = time.time()
        expired = [p for p in self._pending if p.status == "pending" and (now - p.timestamp) > self._expiry_seconds]
        for p in expired:
            p.status = "expired"


# ─────────────────────────────────────────────────────────────────────────────
# Autonomy Controller
# ─────────────────────────────────────────────────────────────────────────────


class AutonomyController:
    """Manages transitions between autonomy levels."""

    def __init__(
        self,
        initial_level: AutonomyLevel = AutonomyLevel.PLANNING,
        safety_constraints: SafetyConstraints | None = None,
        supervision_policy: SupervisionPolicy | None = None,
        on_level_change: Callable[[AutonomyLevel, AutonomyLevel, str], None] | None = None,
        *,
        tool_resolver: ToolResolverLike,
        voice_max_actions_per_minute: int,
    ):
        """``tool_resolver`` is REQUIRED (#1729): the voice ceiling asks it what each call can cause. Build it from the
        run's ``ToolRegistry`` (``runtime/tool_policy.py::ToolResolver``), or pass ``UNBOUND_TOOL_RESOLVER`` where no
        registry exists, which answers ``Effect.ALL`` for every tool (fail-closed). There is no later setter.
        ``voice_max_actions_per_minute`` (REQUIRED, at least 1) is the voice rate cap
        (``voice.max_actions_per_minute``)."""
        if not callable(getattr(tool_resolver, "within_voice_ceiling", None)):
            raise TypeError(
                "AutonomyController(tool_resolver=) needs a ToolResolver (runtime/tool_policy.py), or "
                f"UNBOUND_TOOL_RESOLVER where no registry exists; got {tool_resolver!r}"
            )
        if isinstance(voice_max_actions_per_minute, bool) or int(voice_max_actions_per_minute) < 1:
            raise ValueError(f"voice_max_actions_per_minute must be at least 1, got {voice_max_actions_per_minute!r}")
        self._tool_resolver = tool_resolver
        self._voice_max_per_minute = int(voice_max_actions_per_minute)
        # Monotonic dispatch times of voice-origin actions, newest last (the rate cap's window, #1729).
        self._voice_dispatches: deque[float] = deque()
        self._current_level = initial_level
        self._level_history: list[tuple[float, AutonomyLevel, str]] = [(time.time(), initial_level, "initialization")]
        self._autonomous_until: float | None = None
        self._paused = False
        # Monotonic paused time, so the experience clock (memory-strength Phase 2) never counts a
        # pause as lived time: the open pause's start, plus every closed pause's length.
        self._paused_since: float | None = None
        self._paused_total_s = 0.0
        self._lock = threading.Lock()

        self.safety_constraints = safety_constraints or SafetyConstraints()
        self.supervision_policy = supervision_policy or SupervisionPolicy()
        self.proposal_queue = ProposalQueue()
        self.audit_log: deque[AuditEntry] = deque(maxlen=1000)

        self._on_level_change = on_level_change
        self._pending_requests: list[AutonomyRequest] = []
        # The human surface that shows a request and later calls approve/reject_autonomy_request.
        # None today in every runtime (#827; the surface itself is #922): a request then FAILS CLOSED as "unavailable" instead of
        # sitting "pending" forever with no one who can ever grant it.
        self._approval_surface: Callable[[AutonomyRequest], None] | None = None

    @property
    def current_level(self) -> AutonomyLevel:
        """Get current autonomy level."""
        with self._lock:
            # Check if timed autonomy has expired
            if self._autonomous_until is not None and time.time() > self._autonomous_until:
                self._autonomous_until = None
                if self._current_level == AutonomyLevel.AUTONOMOUS:
                    self._transition_to(AutonomyLevel.SUPERVISED, "timed autonomy expired")
            return self._current_level

    @property
    def is_paused(self) -> bool:
        """Check if execution is paused."""
        with self._lock:
            return self._paused

    def paused_seconds_total(self) -> float:
        """Monotonic seconds this controller has spent paused, the open pause included."""
        with self._lock:
            open_s = time.monotonic() - self._paused_since if self._paused_since is not None else 0.0
            return self._paused_total_s + open_s

    def _set_paused(self, paused: bool) -> None:
        """Caller holds ``self._lock``. The one writer of ``_paused``, so paused time is exact."""
        if paused and self._paused_since is None:
            self._paused_since = time.monotonic()
        elif not paused and self._paused_since is not None:
            self._paused_total_s += time.monotonic() - self._paused_since
            self._paused_since = None
        self._paused = paused

    def escalate(self, reason: str) -> None:
        """Move to more restrictive level."""
        with self._lock:
            if self._current_level == AutonomyLevel.AUTONOMOUS:
                self._transition_to(AutonomyLevel.SUPERVISED, reason)
            elif self._current_level == AutonomyLevel.SUPERVISED:
                self._transition_to(AutonomyLevel.PLANNING, reason)

    def emergency_halt(self, reason: str) -> None:
        """Immediately drop to PLANNING and pause execution."""
        with self._lock:
            self._transition_to(AutonomyLevel.PLANNING, f"EMERGENCY: {reason}")
            self._set_paused(True)
            self._autonomous_until = None

    def resume(self) -> None:
        """Resume from paused state."""
        with self._lock:
            self._set_paused(False)
            logger.info("Autonomy controller resumed")

    def set_approval_surface(self, surface: Callable[[AutonomyRequest], None] | None) -> None:
        """Attach the human surface that presents requests (and resolves them through
        ``approve_autonomy_request`` / ``reject_autonomy_request``); None detaches it."""
        with self._lock:
            self._approval_surface = surface

    def request_autonomy(
        self,
        target_level: AutonomyLevel,
        duration_seconds: float | None = None,
        justification: str = "",
    ) -> AutonomyRequest:
        """Agent requests higher autonomy level (requires human approval).

        With no approval surface attached the request is NOT queued: its status is ``"unavailable"``,
        so the caller can say so -- a request nobody can see can never be granted (#827).
        """
        request = AutonomyRequest(
            current=self._current_level,
            requested=target_level,
            duration=duration_seconds,
            justification=justification,
        )
        with self._lock:
            surface = self._approval_surface
            if surface is None:
                request.status = "unavailable"
                logger.info("Autonomy request to %s not queued: no approval surface attached", target_level.value)
                return request
            self._pending_requests.append(request)
        surface(request)
        return request

    def approve_autonomy_request(self, request: AutonomyRequest) -> bool:
        """Human approves autonomy request."""
        with self._lock:
            if request not in self._pending_requests:
                return False

            request.status = "approved"
            self._pending_requests.remove(request)

            self._transition_to(request.requested, f"approved: {request.justification}")

            if request.duration is not None:
                self._autonomous_until = time.time() + request.duration

            return True

    def reject_autonomy_request(self, request: AutonomyRequest, reason: str = "") -> bool:
        """Human rejects autonomy request."""
        with self._lock:
            if request not in self._pending_requests:
                return False

            request.status = "rejected"
            self._pending_requests.remove(request)
            logger.info(f"Autonomy request rejected: {reason}")
            return True

    def set_level(
        self,
        level: AutonomyLevel,
        reason: str,
        duration_seconds: float | None = None,
    ) -> None:
        """Directly set autonomy level (human command)."""
        with self._lock:
            self._transition_to(level, reason)
            if duration_seconds is not None and level == AutonomyLevel.AUTONOMOUS:
                self._autonomous_until = time.time() + duration_seconds
            else:
                self._autonomous_until = None

    # Tools that bypass the LEVEL checks (PLANNING approval, SUPERVISED
    # policy) — deemed safe for immediate execution without approval.
    # They do NOT bypass SafetyConstraints: a tool in `forbidden_tools`
    # is refused even when it is listed here (see can_execute_action).
    ALWAYS_ALLOWED_TOOLS: frozenset[str] = frozenset(
        {
            # Visual control (responsive, no side effects)
            "move",  # Direct head movement
            "track_target",  # Visual tracking
            "focus_interests",  # Vision focus
            "focus_on_sound",  # Closed-loop audio orienting (head pose only)
            # Read-only operations (cannot modify state)
            "glob",  # File pattern search
            "read_file",  # Read file contents
            "list_directory",  # List directory contents
            "search_code",  # Regex search file contents (read-only)
            "git_diff",  # Show git differences (read-only)
            "respond",  # Send text response to user
        }
    )

    def forbids_tool(self, tool_name: str) -> bool:
        """True when ``SafetyConstraints.forbidden_tools`` hard-forbids ``tool_name``: the static half of
        :meth:`approval_blocker`, which never depends on the moment (a pause, an action rate). The prompt roster
        asks it before advertising a tool, so the model is never offered one that can only be refused (#1412)."""
        return tool_name in self.safety_constraints.forbidden_tools

    def approval_blocker(self, action: dict[str, Any], *, level: AutonomyLevel | None = None) -> str | None:
        """Why ``action`` may not run whatever its approval, or ``None`` (#1085).

        Every check ``can_execute_action`` makes that is NOT about the autonomy level: the pause, then the
        CRITICAL safety constraints (``SafetyConstraints.forbidden_tools``, a hard forbid that "applies even in
        AUTONOMOUS mode"). ``can_execute_action`` calls it first, so the two cannot drift. A drained PLANNING
        approval is checked against ``approved_action_blocker``: this, plus ``SupervisionPolicy.hard_deny``.
        ``level`` is the level the safety context is built for (``current_level`` when ``None``);
        ``can_execute_action`` passes the one it read, so both checks see the same level.
        """
        if level is None:
            level = self.current_level
        tool_name = str(action.get("tool_name", "") or "")

        if self.is_paused:
            return "Execution is paused"

        # Build runtime context for safety check
        context = RuntimeContext(
            autonomy_level=level,
            pending_tool=tool_name,
            actions_last_second=self._get_recent_action_rate(),
            consecutive_failures=self._get_consecutive_failures(),
            mode_switches_last_hour=self._get_mode_switches_last_hour(),
        )

        # Safety constraints come FIRST — before the always-allowed
        # shortcut. `SafetyConstraints.forbidden_tools` is a hard forbid
        # ("applies even in AUTONOMOUS mode") and callers such as the
        # console's Talk path derive it from the live registry to deny
        # everything non-conversational. The always-allowed set only
        # skips the approval / supervision machinery below; letting it
        # out-rank a forbid meant a forbidden read-only tool (search_code,
        # git_diff, glob) executed anyway.
        violations = self.safety_constraints.check_constraints(context)
        critical_violations = [v for v in violations if v.severity == "critical"]
        if critical_violations:
            return critical_violations[0].description
        return None

    def approved_action_blocker(self, action: dict[str, Any]) -> str | None:
        """Why an action a human APPROVED may still not run, or ``None`` (#1085; owner decision S7).

        Approval lifts only the level: the pause and the critical safety constraints (``approval_blocker``) and the
        supervision policy's hard denials (``SupervisionPolicy.hard_deny``: forbidden prefixes, categories and
        tools) still refuse. ``approved_action_denial``, the one check every approval takes, starts with this;
        ``can_execute_action`` is untouched by it.
        """
        return self.approval_blocker(action) or self.supervision_policy.hard_deny(action)

    def approved_action_denial(
        self, action: dict[str, Any], *, confidence: float | None, approver: InputSource, origin: InputSource
    ) -> tuple[str, str] | None:
        """Why an APPROVED action may still not run, as ``(reason, detail)``, or ``None`` (#1185, corrected owner
        decision A, 2026-11-21). The one check every approval takes: a drained PLANNING entry, a plan approved at
        the plan-approval prompt, and a SUPERVISED confirmation's "yes".

        - ``approved_action_blocker`` (the pause, the critical safety constraints, the policy's hard denials):
          ``APPROVAL_BLOCKED``.
        - The level's verdict, the PLANNING gate lifted (``_level_verdict(approved=True)``): a ``refuse`` (the
          confidence floor) is ``APPROVAL_NOT_PERMITTED``; a ``confirm`` reason is satisfied when ``approver`` is in
          its ``satisfied_by`` (a person or the sim's policy, as a SUPERVISED confirm-yes is), and otherwise (the
          loop's own reply, the non-interactive auto-approve: it lifts the PLANNING gate only) is
          ``APPROVAL_NEEDS_PERSON``.
        - Between the two, the voice ceiling (#1729, ``origin``: where the action came from): the rate cap is
          ``APPROVAL_NOT_PERMITTED``, and its confirm is satisfied only by ``VOICE_CEILING_APPROVERS`` (a typed
          operator): a voice "yes", the loop's, and a sim's are ``APPROVAL_NEEDS_PERSON``.
        """
        blocker = self.approved_action_blocker(action)
        if blocker is not None:
            return APPROVAL_BLOCKED, blocker
        ceiling = self._voice_ceiling_verdict(action, origin)
        if ceiling is not None:
            if ceiling.kind == VERDICT_REFUSE:
                return APPROVAL_NOT_PERMITTED, str(ceiling.reason)
            if approver not in ceiling.satisfied_by:
                return APPROVAL_NEEDS_PERSON, needs_person_detail(ceiling.cause, approver)
        verdict = self._level_verdict(action, confidence=confidence, approved=True)
        if verdict.kind == VERDICT_REFUSE:
            return APPROVAL_NOT_PERMITTED, str(verdict.reason)
        if verdict.kind == VERDICT_CONFIRM and approver not in verdict.satisfied_by:
            return APPROVAL_NEEDS_PERSON, needs_person_detail(verdict.cause or "This action", approver)
        return None

    def _level_verdict(self, action: dict[str, Any], *, confidence: float | None, approved: bool) -> ActionVerdict:
        """The level checks after ``approval_blocker``: an always-allowed tool runs; PLANNING needs approval (an
        approved action is then judged by the SUPERVISED policy, the PLANNING gate being what it lifted);
        SUPERVISED is the policy's verdict; AUTONOMOUS runs."""
        level = self.current_level
        tool_name = str(action.get("tool_name", "") or "")
        if tool_name in self.ALWAYS_ALLOWED_TOOLS:
            return ActionVerdict(VERDICT_ALLOW)
        if level == AutonomyLevel.PLANNING and not approved:
            return ActionVerdict(
                VERDICT_CONFIRM,
                "PLANNING mode requires human approval for all actions",
                PLANNING_GATE_APPROVERS,  # the PLANNING gate: any approval lifts it, a machine's included
                "Any action at PLANNING",
            )
        if level in (AutonomyLevel.PLANNING, AutonomyLevel.SUPERVISED):
            return self.supervision_policy.verdict(action, confidence=confidence)
        return ActionVerdict(VERDICT_ALLOW)

    def action_verdict(
        self, action: dict[str, Any], confidence: float | None = None, *, origin: InputSource
    ) -> ActionVerdict:
        """The typed autonomy check at the current level (#1185): ``approval_blocker`` (pause, critical safety
        constraints) refuses first, then the voice ceiling (#1729: ``_voice_ceiling_verdict``, before
        ``ALWAYS_ALLOWED_TOOLS`` and the level, so neither bypasses it), then ``_level_verdict``.
        ``can_execute_action`` is its ``(allowed, reason)``. ``origin`` (required) is where the action came from: the
        least-trusted human input rendered as an instruction in the request that proposed it."""
        blocker = self.approval_blocker(action, level=self.current_level)
        if blocker is not None:
            return ActionVerdict(VERDICT_REFUSE, blocker)
        ceiling = self._voice_ceiling_verdict(action, origin)
        if ceiling is not None:
            return ceiling
        return self._level_verdict(action, confidence=confidence, approved=False)

    def can_execute_action(
        self, action: dict[str, Any], confidence: float | None = None, *, origin: InputSource
    ) -> tuple[bool, str | None]:
        """Check if an action can be executed at current autonomy level: ``action_verdict`` as
        ``(allowed, reason)``. The non-level checks are ``approval_blocker``'s (pause, critical safety
        constraints) and the voice ceiling's (``origin``, required, #1729); the level checks follow them."""
        v = self.action_verdict(action, confidence=confidence, origin=origin)
        return v.allowed, v.reason

    # ── The voice-turn gate (#1729) ─────────────────────────────────────

    def _voice_ceiling_verdict(self, action: dict[str, Any], origin: InputSource) -> ActionVerdict | None:
        """The voice ceiling (#1729, owner decisions O1-O4 and 2026-12-06): ``None`` (no opinion) unless ``origin``
        is VOICE or UNKNOWN; then the rate cap refuses ("voice rate cap"), a call within the ceiling (the resolver's
        ``within_voice_ceiling``: READ / SELF_SCOPE / bounded ACTUATE) has no opinion, and anything else is a confirm
        only ``VOICE_CEILING_APPROVERS`` (a typed operator) satisfies. It reads only the origin: the sim exemption is
        granted where the input is bound (``loop_perception.take_user_input``), never here."""
        if origin not in VOICE_GATED_ORIGINS:
            return None
        if self._voice_rate_capped():
            return ActionVerdict(VERDICT_REFUSE, VOICE_RATE_CAP_REASON, voice_rate_cap=True)
        tool_name = str(action.get("tool_name", "") or "")
        params = action.get("params")
        if self._tool_resolver.within_voice_ceiling(tool_name, params if isinstance(params, dict) else {}):
            return None
        label = gated_origin_label(origin)  # "a voice turn" / "an unverified request": the real origin
        return ActionVerdict(
            VERDICT_CONFIRM,
            f"{label.split(' ', 1)[1]}: {tool_name or 'unknown'} above the voice ceiling",
            VOICE_CEILING_APPROVERS,
            f"Running {tool_name or 'this action'} from {label}",
            voice_ceiling=True,
        )

    def _voice_rate_capped(self) -> bool:
        """Whether this controller dispatched ``voice_max_actions_per_minute`` voice-origin actions in the last 60 s
        (monotonic clock; booked only at dispatch, ``book_voice_dispatch``)."""
        now = time.monotonic()
        with self._lock:
            while self._voice_dispatches and now - self._voice_dispatches[0] >= _VOICE_RATE_WINDOW_S:
                self._voice_dispatches.popleft()
            return len(self._voice_dispatches) >= self._voice_max_per_minute

    def book_voice_dispatch(self, origin: InputSource) -> None:
        """Count one DISPATCHED action toward the voice rate cap when its origin is VOICE or UNKNOWN (#1729). Called
        where an action runs (the run's ``execute_and_learn``, the parallel batch, the agent fallback), never at
        verdict time: a confirm that parks and is later refused never dispatched, so it is never counted."""
        if origin not in VOICE_GATED_ORIGINS:
            return
        with self._lock:
            self._voice_dispatches.append(time.monotonic())

    def log_action(
        self,
        action_type: str,
        action: dict[str, Any] | None,
        reasoning: str,
        mode: str,
        confidence: float = 0.0,
        citations: list[dict[str, str]] | None = None,
        outcome: str | None = None,
        human_involved: bool = False,
        error: str | None = None,
    ) -> None:
        """Log an action to the audit trail."""
        entry = AuditEntry(
            timestamp=time.time(),
            autonomy_level=self.current_level,
            mode=mode,
            action_type=action_type,
            action=action,
            reasoning=reasoning,
            confidence=confidence,
            citations=citations or [],
            outcome=outcome,
            human_involved=human_involved,
            error=error,
        )
        with self._lock:
            self.audit_log.append(entry)

    def get_audit_log(self, limit: int = 100) -> list[AuditEntry]:
        """Get recent audit log entries."""
        with self._lock:
            return list(self.audit_log)[-limit:]

    def get_level_history(self, limit: int = 50) -> list[tuple[float, AutonomyLevel, str]]:
        """Get autonomy level transition history."""
        with self._lock:
            return self._level_history[-limit:]

    def get_pending_requests(self) -> list[AutonomyRequest]:
        """Get pending autonomy requests."""
        with self._lock:
            return list(self._pending_requests)

    def _transition_to(self, level: AutonomyLevel, reason: str) -> None:
        """Internal: transition to new level (must hold lock)."""
        old_level = self._current_level
        if old_level == level:
            return

        self._current_level = level
        self._level_history.append((time.time(), level, reason))

        logger.info(f"Autonomy level: {old_level.value} -> {level.value} ({reason})")

        if self._on_level_change:
            try:
                self._on_level_change(old_level, level, reason)
            except Exception as e:
                logger.error(f"Error in level change callback: {e}")

    def _get_recent_action_rate(self) -> float:
        """Get actions per second in the last second."""
        now = time.time()
        with self._lock:
            recent = [e for e in self.audit_log if e.action_type == "executed" and (now - e.timestamp) < 1.0]
            return len(recent)

    def _get_consecutive_failures(self) -> int:
        """Get count of consecutive failures."""
        with self._lock:
            count = 0
            for entry in reversed(list(self.audit_log)):
                if entry.action_type == "executed":
                    if entry.error:
                        count += 1
                    else:
                        break
            return count

    def _get_mode_switches_last_hour(self) -> int:
        """Get mode switch count in the last hour."""
        one_hour_ago = time.time() - 3600
        with self._lock:
            return len(
                [
                    e
                    for e in self.audit_log
                    if e.action_type == "executed"
                    and e.action
                    and e.action.get("tool_name") == "mode_switch"
                    and e.timestamp > one_hour_ago
                ]
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize state for persistence."""
        with self._lock:
            return {
                "current_level": self._current_level.value,
                "paused": self._paused,
                "autonomous_until": self._autonomous_until,
                "level_history": [
                    {"timestamp": ts, "level": lvl.value, "reason": reason}
                    for ts, lvl, reason in self._level_history[-50:]
                ],
            }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        safety_constraints: SafetyConstraints | None = None,
        supervision_policy: SupervisionPolicy | None = None,
        *,
        tool_resolver: ToolResolverLike,
        voice_max_actions_per_minute: int,
    ) -> AutonomyController:
        """Restore from persisted state. ``tool_resolver`` is required, as for the constructor (#1729)."""
        level = AutonomyLevel(data.get("current_level", "planning"))
        controller = cls(
            initial_level=level,
            safety_constraints=safety_constraints,
            supervision_policy=supervision_policy,
            tool_resolver=tool_resolver,
            voice_max_actions_per_minute=voice_max_actions_per_minute,
        )
        with controller._lock:
            controller._set_paused(bool(data.get("paused", False)))
        controller._autonomous_until = data.get("autonomous_until")

        # Restore history
        for entry in data.get("level_history", []):
            controller._level_history.append(
                (
                    entry["timestamp"],
                    AutonomyLevel(entry["level"]),
                    entry["reason"],
                )
            )

        return controller


# ─────────────────────────────────────────────────────────────────────────────
# Hard Stops (Always Enforced)
# ─────────────────────────────────────────────────────────────────────────────


HARD_STOP_TRIGGERS: dict[str, str] = {
    # Verbal triggers
    "stop": "User said stop",
    "halt": "User said halt",
    "maxim stop": "Direct stop command",
    "maxim halt": "Direct halt command",
    "emergency stop": "Emergency stop command",
    # Physical triggers (detected by perception)
    "emergency_button": "Physical emergency button",
}


def check_hard_stop(transcript: str | None, percept_override: str | None) -> str | None:
    """Check for hard stop triggers in transcript or percept.

    Returns the reason if a hard stop is triggered, None otherwise.
    """
    if percept_override in HARD_STOP_TRIGGERS:
        return HARD_STOP_TRIGGERS[percept_override]

    if transcript:
        transcript_lower = transcript.lower().strip()
        for trigger, reason in HARD_STOP_TRIGGERS.items():
            if trigger in transcript_lower:
                return reason

    return None
