"""Data types and protocols for the LLM worker subsystem.

Pure data classes with zero behavioral coupling. Other modules can import
types without pulling in the full LLM machinery.
"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from maxim.agents.autonomy import AutonomyLevel
from maxim.utils.input_source import InputSource

# The agent-level LLM call timeout (moved from ``agents/llm_worker.py`` by #1150, which re-exports it; the
# shared dispatch path reads it without loading the worker).
#
# The pre-Plan-3.5 default was 60s, a mesh-era value that was smaller
# than the HTTP layer's read timeout. That inverted ordering meant the
# agent-level timeout fired routinely on normal 14B inference (63-64s
# observed with Qwen-14B through Cloudflare), abandoning the in-flight
# call via ``future.cancel()`` which only sets a flag and does NOT stop
# the running thread. The orphan kept ``_inference_lock`` held until
# the underlying HTTP call eventually errored, blocking every
# subsequent request and stacking 60s timeouts back-to-back.
#
# The new default (300s) is strictly larger than the HTTP layer's
# timeout so the HTTP layer always errors first. Override via
# ``MAXIM_LLM_CALL_TIMEOUT_S`` for edge cases (clamped 10s-1800s).

DEFAULT_LLM_CALL_TIMEOUT_S: float = 300.0

# The lane every planning call (the narrator's and the agent-under-test's) is dispatched on, and the lane the
# simulation's stall detector asks the in-flight call registry about: ONE constant, so the two can never drift apart
# again (#1042). Lives in the agents layer because agents may not import runtime; runtime and simulation import it.
PLANNING_LANE = "large"

if TYPE_CHECKING:
    from maxim.agents.bus import StructuredContext


# ─────────────────────────────────────────────────────────────────────────────
# Protocols
# ─────────────────────────────────────────────────────────────────────────────


class LLMBackend(Protocol):
    """Protocol for LLM backends that can generate JSON responses.

    A call that ANSWERED also calls ``cloud_redaction.note_dispatch`` (``LLMRouter`` does), so a ``None`` reply the
    caller could not use is told apart from no call (#1750); a backend that does not reads as no call, the safe side."""

    def generate_json(
        self,
        prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        *,
        provider_hint: str | None = None,
        request_context: dict[str, Any] | None = None,
        system_override: str | None = None,
    ) -> dict[str, Any] | None:
        """Generate a JSON response from the LLM."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────


class LLMAttemptState(str, Enum):
    """Lifecycle of the most recently submitted LLM worker job.

    This state is scoped to one ``LLMWorker``. It remains ``RUNNING`` through
    response parsing, then ``COMPLETED`` from result publication until the
    loop consumes that result. It is therefore safe for deciding whether one
    planning turn is still alive; the process-global provider-call registry
    is not.
    """

    NONE = "none"
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CONSUMED = "consumed"
    MISSING = "missing"


@dataclass
class ModeInfo:
    """Minimal mode information for LLM prompts."""

    name: str
    goal: str
    context_prompt: str
    forbidden_tools: set[str] = field(default_factory=set)
    allowed_tools: set[str] = field(default_factory=set)  # Empty = all non-forbidden
    max_initiative: float = 1.0

    # Capability flags
    can_access_filesystem: bool = True
    can_access_network: bool = True

    # Response configuration for dynamic context windows
    max_response_tokens: int = 512
    context_window_tokens: int = 2048
    response_format: str = "conversational"

    # Prompt-assembly hint copied from ModeDefinition. When False, prompt
    # assembly emits the full tool manifest with descriptions (autonomous
    # modes). When True, the learned-relevance filter trims the manifest
    # (interactive passive mode).
    uses_tool_relevance_filter: bool = False

    def get_available_tools(self, all_tools: set[str]) -> set[str]:
        """Get tools available in this mode."""
        if self.allowed_tools:
            available = self.allowed_tools - self.forbidden_tools
        else:
            available = all_tools - self.forbidden_tools

        # The capability sets are defined once, with the modes (#826).
        from maxim.modes.definitions import FILESYSTEM_CAPABILITY_TOOLS, NETWORK_CAPABILITY_TOOLS  # noqa: PLC0415

        if not self.can_access_filesystem:
            available -= FILESYSTEM_CAPABILITY_TOOLS
        if not self.can_access_network:
            available -= NETWORK_CAPABILITY_TOOLS

        return available


class InboundFeed(Protocol):
    """Held inbound comms, as the prompt builder and dispatch see them (#1481). Implemented in ``runtime`` by
    ``loop_external.ExternalInbox``; ``agents`` depends only on this shape."""

    def held(
        self, *, evict: bool = True
    ) -> list[Any]: ...  # entries with ``id``, ``alias``, ``channel``, ``content``, oldest first

    def note_rendered(self, ids: list[int]) -> None: ...

    def ack(self, ids: list[int]) -> None: ...


@dataclass(frozen=True)
class FollowupView:
    """A tool follow-up as a prompt renders it (#1943, P3): built ONCE by ``runtime.loop_submit.followup_view``, the
    only producer, through the one framing step (``_framed_followup``; #835 deleted the synthetic ``[ACTION_FOLLOWUP``
    input line, so the result never travels as an input). It carries the
    ALREADY-FRAMED result and the SAFE tool name (``content_safety.safe_tool_name``), never the raw result or the raw
    tool name, plus the query the follow-up answers and that query's bound origin, so the follow-up prompt's
    ``=== Original Request ===`` section is labelled by who said it.

    Runtime-ephemeral: built and consumed within one submit (and its deliberation continuations), never persisted
    and never sent on a wire, so the CC3 forward-compat rule for frozen dataclasses does not apply."""

    followup_type: str  # "process" | "respond" | "engage" | "refused"
    tool: str  # safe_tool_name(...) of the tool that ran
    mode: str
    framed_result: str  # frame_tool_output(...) of the result
    query: str
    query_origin: InputSource


@dataclass(order=True)
class LLMRequest:
    """Request for LLM processing."""

    # Fields used for ordering (priority queue)
    sort_index: tuple = field(init=False, repr=False)

    request_id: str = field(compare=False)
    context: StructuredContext = field(compare=False)
    mode: ModeInfo = field(compare=False)
    autonomy_level: AutonomyLevel = field(compare=False)
    internet_access: bool = field(compare=False)
    internet_policy_summary: str = field(compare=False)
    timestamp: float = field(default_factory=time.time, compare=False)
    priority: int = field(default=0, compare=False)  # Higher = more urgent

    # Tool information for tool-aware prompts
    available_tools: Collection[str] = field(default_factory=set, compare=False)  # a set or the loop's filtered list
    tool_descriptions: dict[str, str] = field(default_factory=dict, compare=False)
    surfaced_tools: list[str] = field(
        default_factory=list, compare=False
    )  # Tools shown in prompt (for learned index decay signal)

    # Context pool summary for accumulated observations
    context_pool_text: str = field(default="", compare=False)

    # Agent states for multi-agent awareness
    agent_states: list[dict[str, Any]] = field(default_factory=list, compare=False)

    # Recent action outcomes for learning
    recent_outcomes: list[dict[str, Any]] = field(default_factory=list, compare=False)

    # Whether to use tool-aware prompting (vs simple answer-only)
    use_tool_prompting: bool = field(default=False, compare=False)

    # The user input that triggered this request (for conversation history)
    triggering_input: str = field(default="", compare=False)
    # The channel that input arrived on, as the loop stored it (``pending_user_input_source``: "CLI" or "voice"), ""
    # when unknown. A channel, not a trust: since #1943 ``src/`` reads it for no trust (the label reads
    # ``triggering_input_origin`` below; a continuation only copies it through). It stays as embedder-visible data.
    triggering_input_source: str = field(default="", compare=False)
    # A deliberation continuation's task: cycle 1's triggering input and its source, shown as the request but never a
    # fresh input (no conversation turn, no ``answers_a_fresh_input``). Without it a continuation under strict cloud
    # redaction saw no task: the current percept's words are a private section, the request is not.
    carried_request: str = field(default="", compare=False)
    carried_request_source: str = field(default="", compare=False)
    # Who the shown request's words came from (#1943): the BOUND origin, never the channel strings above (read for no
    # trust). The User Request label is chosen from these. UNKNOWN
    # (labelled unverified) by default, so a path that forgets to set one fails closed.
    triggering_input_origin: InputSource = field(default=InputSource.UNKNOWN, compare=False)
    carried_request_origin: InputSource = field(default=InputSource.UNKNOWN, compare=False)
    # The tool follow-up this request answers (#1943, P3), carried structurally: the prompt renders the follow-up from
    # it and never re-finds one by a text prefix in ``context.cli_inputs``. None: the request answers no follow-up.
    followup: FollowupView | None = field(default=None, compare=False)
    # A tool follow-up riding a request that answers a NEW input of the same tick (#835, #1721; owner 2026-12-18): the
    # prompt shows its result as a typed ``Tool Result`` section, never as an input. Never set with ``followup``.
    accompanying_followup: FollowupView | None = field(default=None, compare=False)
    # Where the request's instructions came from (#1729, owner decision 2): the LEAST-trusted human input it renders
    # as an instruction (the triggering input, every held and deferred input, the context's inputs, a riding
    # follow-up's parent, #835). Copied onto every proposal built from it, never recomputed. UNKNOWN (gated like voice) by
    # default.
    origin: InputSource = field(default=InputSource.UNKNOWN, compare=False)

    # Lane hint for WorkerPool routing
    lane: str = field(default="", compare=False)

    # Conversation history text for context
    conversation_history_text: str = field(default="", compare=False)

    # Pending modification request (action that user wants to revise)
    pending_modification: dict[str, Any] | None = field(default=None, compare=False)

    # Processing state (awake or sleep)
    is_sleeping: bool = field(default=False, compare=False)

    # Pre-fetched context from speculative pre-fetcher
    prefetch_context: str = field(default="", compare=False)
    skip_exploration: bool = field(default=False, compare=False)

    # Per-request timeout override (seconds); None means use worker default
    timeout_override: float | None = field(default=None, compare=False)

    # Active protocol context (re-injected each submission, never summarized)
    protocol_context: str = field(default="", compare=False)

    # Acting Coach config for affordance exploration meta-prompting (B3)
    acting_coach: Any | None = field(default=None, compare=False)

    # SEM entity spec dict for entity context injection (E2)
    entity_spec: dict[str, Any] | None = field(default=None, compare=False)

    # When True, the agent owns a SEM body and is running in an embodied arc.
    # Gates prompt sections that would otherwise tell the LLM to call the
    # conversational ``respond`` / ``speak`` tools — those are deregistered
    # for embodied arcs (the body exposes its own ``<body>_respond`` /
    # ``<body>_use`` tools), so emitting the conversational guidance produces
    # the silent `Tool not registered: 'respond'` loop documented in
    # docs/plans/archive/cradle_activation_fixes.md (Finding B). Set by the producer
    # (LLMWorker) at construction; consumers (prompt_builder) read it.
    is_embodied: bool = field(default=False, compare=False)

    # Whether this turn of the loop that submitted the request can DELIBERATE: continue a ``ready_to_act: false``
    # answer with another enrichment cycle (#1052). Set by the planning loop from "has a bio-enrichment pipeline and
    # this turn's PFC gate passed" (per loop 2026-10-02, per turn since #1054, owner 2026-11-29). False: the
    # prompt neither offers "keep thinking" nor carries the PFC preamble, since such an answer could only be
    # dropped (as a planning failure for the sim narrator). None (any other caller): today's behaviour.
    deliberation_available: bool | None = field(default=None, compare=False)

    # Names of tools the model called that don't exist for this agent. TWO producers:
    # (1) D13 planning liveness (LLMWorker.requeue_request): the rejected name on THIS
    #     request's retry. Invariant tier (apparatus liveness): only the sim orchestrator
    #     opts in, so only the narrator gets it; MAXIM_SIM_PLANNING_LIVENESS=0 removes it.
    # (2) EXPERIMENTAL OPT-IN env MAXIM_TOOL_FAILURE_HINTS (agent_loop.submit): the
    #     session-long hallucinated list on EVERY new request — a pretrained-LLM crutch,
    #     default OFF after E4 validation 2026-05-09 (no benefit, possible backfire on
    #     qwen2.5-14B; n=6 per arm). Must remain OFF for grounded language acquisition
    #     Phase 0/1 — see docs/plans/grounded_language_acquisition.md.
    failed_tools: list[str] = field(default_factory=list, compare=False)

    # Why the previous attempt at THIS request was rejected, when the model itself erred (narrator reliability,
    # 2026-10-02): reason codes from D13's planning-failure handler (`prompt_builder.PLANNING_CORRECTIONS`), set on
    # the retry only (`LLMWorker.requeue_request(reason=)`), so a retry is never byte-identical to the answer that
    # failed. Only loops that opt into planning liveness (the sim narrator) requeue, so no other agent sees it.
    planning_corrections: list[str] = field(default_factory=list, compare=False)

    # Inputs that arrived while this loop's previous planning request was in flight (one request in flight per
    # narrator, #1048): a follow-up prompt renders them after the result, so they are not lost to the follow-up
    # branch. Empty for every loop without planning liveness.
    deferred_inputs: list[str] = field(default_factory=list, compare=False)
    # Who said each of ``deferred_inputs``, by POSITION (#1943, point 5). The prompt pairs them with ``with_origins``,
    # so a missing or short list leaves the tail UNKNOWN (labelled), never trusted.
    deferred_input_origins: list[InputSource] = field(default_factory=list, compare=False)

    # Inbound comms (#1481): the run's held messages, read when the prompt is BUILT (``InboundFeed.held``). The prompt
    # builder records the nonce of each message frame it rendered; the worker keeps the ids whose frame survived the
    # fit WHOLE in the text sent, replaced on every build (a retry never keeps a stale id). None: no inbound comms.
    inbound_feed: InboundFeed | None = field(default=None, compare=False)
    inbound_frame_ids: dict[str, int] = field(default_factory=dict, compare=False)
    inbound_rendered_ids: list[int] = field(default_factory=list, compare=False)
    inbound_counted: bool = field(default=False, compare=False)

    # #1227: the RequestContext bound on the submitting thread (``LLMWorker.submit_context``), re-entered by the pool
    # job (``LLMWorker._process_request``). A value, never a ``contextvars.Context``: a D13 requeue racing a hung
    # original runs it twice at once, which a Context cannot do. None: nothing was bound (the call is unattributed).
    identity: Any = field(default=None, compare=False)

    def __post_init__(self):
        # Sort by negative priority (higher priority first), then by timestamp
        self.sort_index = (-self.priority, self.timestamp)


@dataclass(frozen=True)
class LLMProposal:
    """Result from LLM processing."""

    request_id: str
    action: dict[str, Any] | None
    reasoning: str
    strategy_used: str | None
    confidence: float
    mode_goal_achieved: bool
    citations: list[dict[str, str]] = field(default_factory=list)
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    error: str | None = None

    # Multi-step action support (sequential - one after another)
    next_actions: list[dict[str, Any]] = field(default_factory=list)

    # Parallel actions - execute ALL together before next LLM call
    # Used for batched exploration: glob + read_file calls run together
    parallel_actions: list[dict[str, Any]] = field(default_factory=list)

    # The user input that triggered this response (for conversation history)
    triggering_input: str = ""
    # Where its request's instructions came from (#1729): ``LLMRequest.origin``, copied at construction, never
    # recomputed; the autonomy check's ``origin=``. UNKNOWN (gated like voice) by default; substrate picks are SELF.
    origin: InputSource = InputSource.UNKNOWN

    # Planning liveness (bugs ledger D13): the original LLMRequest so the
    # agent loop can retry the exact turn after any non-executable outcome.
    # Parse failures are resubmitted byte-identically; a well-formed proposal
    # naming an unavailable tool adds explicit corrective feedback first.
    # Runtime-ephemeral — never persisted, never crosses a wire.
    original_request: Any | None = None

    # Planning mode: human-readable plan (shown to user for approval)
    plan_text: str | None = None
    # Whether this proposal requires user approval before execution
    requires_approval: bool = False

    # Inbound comms (#1481): set ONLY on the proposal built from a successfully parsed model reply, so a fallback
    # (timeout, no response) never acknowledges a message the model did not answer. Dispatch acknowledges these ids
    # through the feed when the turn is acted on (``tool_dispatch.execute_and_learn``). Runtime-ephemeral.
    inbound_rendered_ids: tuple[int, ...] = field(default=(), compare=False)
    inbound_feed: Any | None = field(default=None, compare=False)

    # Degraded-mode reply (#1691): set ONLY by the fallback builders (the worker's timeout and parse-failure
    # branches, ``FallbackBehavior.get_fallback_proposal``), never from the model's JSON. ``strategy_used`` cannot
    # carry this: the parsed proposal copies it from the model's own ``"strategy"`` key. Dispatch runs a degraded
    # reply but books no learning from it (``tool_dispatch.is_fallback_proposal``). Runtime-ephemeral.
    degraded: bool = field(default=False, compare=False)

    # PFC deliberation: whether the LLM is ready to act.
    # True (default) = one-shot / backward compatible.
    # False = LLM wants more context; cycle feeds reasoning back through
    # bio-enrichment for another round.
    ready_to_act: bool = True

    # Substrate-primary: EC interoception cluster id active at proposal
    # time. Captured by ``propose_via_substrate`` (Phase 0 / Track 2 of
    # grounded_language_acquisition.md) so the outcome-recording path
    # can credit/penalise the right ``(agent, cluster, tool)`` triple
    # in ``NAc._cluster_reward_bias`` after the action executes.
    # ``None`` for every LLM-primary proposal and for substrate-primary
    # ticks where no cluster was active (no sensors / no encoder).
    # Closes G4 from Roy-0: Track 2 wired ``current_cluster_id`` into
    # ``recommend_action`` for *selection* but deliberately deferred the
    # ``record_outcome`` plumbing for *learning*. Without this field the
    # cluster_id is captured at proposal time and lost before outcome.
    # LEGACY single-cluster alias since the extero/intero seam: equals
    # ``clusters["interoception"]`` when that channel encoded. Kept
    # through 1.x for single-cluster consumers.
    cluster_id: str | None = None

    # Extero/intero seam: the FULL per-modality active-cluster set at
    # proposal time, ``{modality_tag: ec_cluster_id}`` (e.g.
    # ``{"interoception": I, "audio": A}``) — one entry per ModalityChannel
    # that encoded this tick. The outcome path routes credit by source
    # across this set (drive-relief → interoception, operant/direction →
    # the exteroceptive cluster, generic tool-success → interoception
    # ONLY). ``None`` for LLM-primary proposals and pre-seam producers —
    # consumers fold ``cluster_id`` in as the interoception entry.
    clusters: dict[str, str] | None = None
    # The EC match margin each of those clusters was encoded with, ``{modality_tag: best comparable
    # similarity}`` (memory-strength Phase 2S-c): read right after each encode, because the
    # encoder's per-(agent, modality) stash is overwritten by the next tick's encode long before the
    # capture. ``-1.0`` = nothing comparable; a modality is absent when its encode ran no scan
    # (the min-delta gate) -- so an UNCHANGED, i.e. familiar, tick records no novelty rather than a
    # low one (harmless to the tag: None and ~0.05 contribute about the same). The capture turns it
    # into the trace's novelty. ``None`` = not recorded.
    cluster_margins: dict[str, float] | None = None

    def get_all_actions(self) -> list[dict[str, Any]]:
        """Get the primary action followed by any next_actions."""
        actions = []
        if self.action:
            actions.append(self.action)
        actions.extend(self.next_actions)
        return actions

    def get_parallel_actions(self) -> list[dict[str, Any]]:
        """Get all parallel actions to execute together."""
        actions = []
        if self.action:
            actions.append(self.action)
        actions.extend(self.parallel_actions)
        return actions
