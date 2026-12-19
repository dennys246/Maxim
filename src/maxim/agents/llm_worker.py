"""Dedicated LLM worker thread for non-blocking inference.

The LLMWorker processes LLM requests asynchronously, ensuring the main control
loop never blocks on LLM latency. Includes fallback behaviors for when the
LLM is slow or unavailable.
"""

from __future__ import annotations

import concurrent.futures
import itertools
import json
import logging
import os
import queue
import threading
import time
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from maxim.agents.autonomy import AutonomyLevel
from maxim.models.language.token_counter import CharEstimateCounter
from maxim.utils.cancellation import register_stop_event
from maxim.utils.cloud_redaction import RedactionResult, record_dispatches
from maxim.utils.input_source import InputSource
from maxim.utils.optional_deps import OptionalDependencyError

# ─────────────────────────────────────────────────────────────────────────────
# Re-exports for backward compatibility
# ─────────────────────────────────────────────────────────────────────────────

from maxim.agents.llm_types import (  # noqa: F401
    FollowupView,
    LLMAttemptState,
    LLMBackend,
    LLMProposal,
    LLMRequest,
    ModeInfo,
    PLANNING_LANE,
)
from maxim.agents.llm_context import (  # noqa: F401
    _COST_BRIDGE_DEFAULTS,
    _CLOUD_PROVIDER_TYPES,
    _is_cloud_provider_type,
    _load_cost_bridge_config,
    _load_foundational_context,
)
from maxim.agents.prompt_budgeter import (  # noqa: F401
    PromptBudgeter,
    PromptSection,
    SectionPriority,
    _truncate_context_pool,
    _truncate_conversation,
    _truncate_manifest,
    _truncate_reasoning_carryover,
    _truncate_tool_guidance,
)
from maxim.agents.llm_fallback import (  # noqa: F401
    FallbackBehavior,
    ReasoningCarryover,
    ReasoningEntry,
    _ARITHMETIC_PATTERN,
    _SIMPLE_OPS,
    _TRAILING_OP_PATTERN,
    _UNARY_MATH_PATTERNS,
    evaluate_simple_arithmetic,
    evaluate_unary_math,
    generate_llm_fallback,
)
from maxim.time.agent_time import HOST_PERCEIVED_TIME, PerceivedTime
from maxim.agents.prompt_builder import (  # noqa: F401
    PLANNING_CORRECTIONS,
    PromptBuilder,
    build_datetime_section,
    build_identity_section,
    build_instructions_section,
    build_modification_section,
    build_observation_section,
    build_planning_banner,
    build_tool_guidance_core,
    build_tool_guidance_extended,
    build_tools_section,
    compute_budget_tier,
    cost_energy_divergence,
    estimate_hours_until_limit,
    format_spend_rate,
    format_usd,
    is_realtime_request,
    scan_workspace_entries,
)

# Optional energy tracking import
try:
    from maxim.energy.llm_tracker import LLMEnergyTracker

    _HAS_ENERGY_TRACKING = True
except ImportError:
    _HAS_ENERGY_TRACKING = False
    LLMEnergyTracker = None  # type: ignore


if TYPE_CHECKING:
    from maxim.utils.call_identity import CallRole
    from maxim.agents.bus import StructuredContext
    from maxim.runtime.worker_pool import WorkerPool


logger = logging.getLogger(__name__)

_call_thread_ids = itertools.count()


def _start_call_thread(fn: Any, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
    """Run ``fn(*args, **kwargs)`` on a thread of its own and return its Future.

    A daemon thread, never a ``ThreadPoolExecutor`` worker: ``concurrent.futures`` joins every executor worker at
    interpreter exit, daemon or not, so a call this worker had already abandoned (a stop, its own timeout) and whose
    backend was still blocked held the process until the backend returned: a robot killed at its 20 s grace (#1902).
    An abandoned call still unwinds through its cancel event (``utils/http.py`` ends its read); a backend that never
    checks one (an in-process model) no longer keeps the process alive past its stop. Same shape as the router's
    abandonable helper (``LLMRouter._complete_text_abandonable``)."""
    future: concurrent.futures.Future[Any] = concurrent.futures.Future()

    def _run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = fn(*args, **kwargs)
        except BaseException as e:  # re-raised to the waiter by future.result(), as the executor did
            future.set_exception(e)
        else:
            future.set_result(result)

    threading.Thread(target=_run, name=f"LLMCall_{next(_call_thread_ids)}", daemon=True).start()
    return future


# ─────────────────────────────────────────────────────────────────────────────
# Plan 3.5 R2 — agent-level LLM call timeout
# ─────────────────────────────────────────────────────────────────────────────
#
# The agent-level timeout is a STRICT safety net above the HTTP-layer
# timeout in ``utils/http.py`` / ``runtime/leader_proxy.py`` (300s via
# ``_INFERENCE_PROXY_TIMEOUT_S``). Under normal operation the HTTP layer
# fires first with a typed ``HTTPTimeout`` → ``BackendTimeout`` → router
# records the attempt and releases ``_inference_lock`` cleanly. The
# agent-level timeout only fires if the HTTP layer is wedged (deadlock,
# stuck thread, genuine bug) — when it fires, it's a LOUD bug signal.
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

# Plan 3.5 R6 review (architecture lens 2a): the agent-level safety net
# is meaningful ONLY if it is strictly larger than the HTTP layer's
# inference timeout. The HTTP layer's authoritative timeout is
# ``runtime.leader_proxy._INFERENCE_PROXY_TIMEOUT_S`` (300s). If an
# operator overrides the agent-level value below this floor, the
# agent-level timeout fires first and we re-introduce the orphan-thread
# behavior Plan 3.5 was designed to eliminate. The clamp floor is set
# to match _INFERENCE_PROXY_TIMEOUT_S so the contract cannot be
# violated silently — and we log a loud WARN if a parsed value is
# clamped up so operators see why their override didn't take effect.
_HTTP_LAYER_TIMEOUT_FLOOR_S: float = 300.0
_LLM_CALL_TIMEOUT_MAX_S: float = 1800.0


def _read_llm_call_timeout_env(fallback: float = DEFAULT_LLM_CALL_TIMEOUT_S) -> float:
    """Read ``MAXIM_LLM_CALL_TIMEOUT_S`` with clamping to a sane range.

    Returns ``fallback`` if the env var is unset or unparseable.
    Clamps the parsed value to ``[300.0, 1800.0]`` — the floor matches
    the HTTP layer's ``_INFERENCE_PROXY_TIMEOUT_S`` so the agent-level
    safety net cannot be configured below the HTTP layer (which would
    re-introduce the Plan 3.5 stacked-timeout cascade). Operators who
    want a tighter cap should adjust the HTTP layer instead.
    """
    raw = os.environ.get("MAXIM_LLM_CALL_TIMEOUT_S", "").strip()
    if not raw:
        return fallback
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "MAXIM_LLM_CALL_TIMEOUT_S=%r is not a valid float; using fallback %.1fs",
            raw,
            fallback,
        )
        return fallback
    clamped = max(_HTTP_LAYER_TIMEOUT_FLOOR_S, min(value, _LLM_CALL_TIMEOUT_MAX_S))
    if clamped != value:
        if value < _HTTP_LAYER_TIMEOUT_FLOOR_S:
            # Loud warning: operator tried to put the agent-level timeout
            # below the HTTP layer, which would violate the Plan 3.5
            # 'HTTP fires first' contract. Tell them why we ignored it.
            logger.warning(
                "MAXIM_LLM_CALL_TIMEOUT_S=%.1f is below the HTTP layer floor "
                "(%.1fs = _INFERENCE_PROXY_TIMEOUT_S). Clamped to %.1fs to "
                "preserve the 'HTTP fires first' contract from Plan 3.5. To "
                "use a tighter timeout, lower _INFERENCE_PROXY_TIMEOUT_S in "
                "runtime/leader_proxy.py first.",
                value,
                _HTTP_LAYER_TIMEOUT_FLOOR_S,
                clamped,
            )
        else:
            logger.warning(
                "MAXIM_LLM_CALL_TIMEOUT_S=%.1f clamped to %.1f (range %.1f-%.1f)",
                value,
                clamped,
                _HTTP_LAYER_TIMEOUT_FLOOR_S,
                _LLM_CALL_TIMEOUT_MAX_S,
            )
    return clamped


# ─────────────────────────────────────────────────────────────────────────────
# Plan 2 R2b — canonical request context normalization
# ─────────────────────────────────────────────────────────────────────────────


def _normalize_request_context(ctx: dict[str, Any] | None) -> Any:
    """The call's typed ``RequestContext``: the BOUND identity, with only the request dict's routing fields layered
    on (#1227, owner decision I1).

    ``agent_id`` comes only from the boundary-bound contextvar (``http.context_scope``), ``UNATTRIBUTED_AGENT_ID``
    when none is bound; ``role`` only from the router's per-dispatch claim (``call_identity.dispatch_role``). A request
    dict can never set either: its legacy ``"agent"`` / ``"agent_id"`` keys (and ``"component"``) name the CODE
    PATH, ``component``. Before #1227 any non-None dict won outright, so an AUT planning call inside a correctly
    bound scope reported ``llm_worker``, and a dict with no agent key blanked a bound scope.

    Only the dict's non-None ``request_id`` / ``session_id`` / ``lane`` layer over the bound ones, so a sub-call's
    ``session_id=None`` cannot blank the bound session; the bound ``parent_request_id`` is kept. This is the ONLY
    bridge from the dict shape; the peer backend and the router delegate to it. Lazy-imports ``utils.http`` to
    avoid a bootstrap circular dependency.
    """
    from maxim.utils.call_identity import UNATTRIBUTED_AGENT_ID, dispatch_role
    from maxim.utils.http import RequestContext, current_context, generate_request_id

    bound = current_context()
    d = ctx or {}
    component = d.get("component") or d.get("agent") or d.get("agent_id") or (bound.component if bound else None)
    return RequestContext(
        request_id=d.get("request_id") or (bound.request_id if bound else None) or generate_request_id(),
        agent_id=(bound.agent_id if bound and bound.agent_id else UNATTRIBUTED_AGENT_ID),
        session_id=d.get("session_id") or (bound.session_id if bound else None),
        lane=d.get("lane") or (bound.lane if bound else None),
        parent_request_id=bound.parent_request_id if bound else None,
        role=dispatch_role().value,
        component=str(component) if component else None,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LLM Worker
# ─────────────────────────────────────────────────────────────────────────────


def _record_inbound_rendered(request: LLMRequest, prompt: str, sent: Sequence[RedactionResult | None] = ()) -> bool:
    """Which held inbound messages this call showed the model WHOLE (#1481, delta1 N1, delta2 P2/P4): a frame the
    budgeter dropped, or ``drop_unbalanced_frames`` cut, is not complete in the text sent and does not count; nor does
    any frame when a cloud call (``sent``, from ``cloud_redaction.record_dispatches``) redacted the inbound section, so
    a message the model never saw is neither acknowledged nor counted toward its eviction. Replaced on every call;
    the render is counted once per request, so a retry of the same turn is not a second turn. Returns whether a
    redaction withheld frames that the prompt held."""
    from maxim.utils.content_safety import frame_is_whole

    rendered = [entry_id for nonce, entry_id in request.inbound_frame_ids.items() if frame_is_whole(prompt, nonce)]
    withheld = bool(rendered) and any(r is not None and "inbound_messages" in r.categories_redacted for r in sent)
    if withheld:
        rendered = []
    request.inbound_rendered_ids = rendered
    if rendered and request.inbound_feed is not None and not request.inbound_counted:
        request.inbound_counted = True
        request.inbound_feed.note_rendered(rendered)
    return withheld


def _no_model_read_it(response: Any, sent: Sequence[RedactionResult | None]) -> bool:
    """Whether no model read the planning prompt, so its held messages were not shown (#1750). A timeout says nothing
    certain (its abandoned call may still answer), so it counts as unread. A reply the router could not use (JSON it
    could not salvage) still came from a backend that answered, ``sent`` has its entry, and the turn showed the
    messages without acting on them. An empty answer is a failed attempt to the router, never recorded, so unread; a
    whitespace-only one is text to the router, recorded, so it counts (a model did read the prompt)."""
    if isinstance(response, dict):
        return bool(response.get("_timeout"))
    return not sent


def _sim_log_raw_response(response: Any) -> None:
    """Trace the parsed reply's tool for sim debugging (moved verbatim out of ``LLMWorker._process_request``, #1691)."""
    try:
        from maxim.simulation.sim_logger import sim_log

        _action = response.get("action") if isinstance(response, dict) else None
        _tool = _action.get("tool_name") if isinstance(_action, dict) else None
        sim_log("EXEC", f"LLM raw response parsed: tool={_tool}, type={type(response).__name__}")
    except Exception:
        pass


def _sim_log_proposal_built(proposal: LLMProposal, request: LLMRequest) -> None:
    try:
        from maxim.simulation.sim_logger import sim_log

        _tool = proposal.action.get("tool_name") if isinstance(proposal.action, dict) else None
        sim_log(
            "EXEC",
            f"LLMProposal built: tool={_tool}, action_is_dict={isinstance(proposal.action, dict)}, req_id={request.request_id[:20]}",
        )
    except Exception:
        pass


def _timeout_retry_message(triggering_input: str | None, timeout_s: float) -> str:
    """The timeout-retry prompt (moved out of ``LLMWorker._process_request``, rule T for #1185). It offers only the
    answers ``LoopController.handle_timeout_retry`` reads (owner decision C): yes, minutes 1-10, or no."""
    question = (triggering_input or "your request")[:50]
    return (
        f"I ran out of time processing '{question}' "
        f"(took longer than {int(timeout_s)}s). "
        f"Would you like me to try again with more time? "
        f"Type 'yes' to double my time limit, a number of minutes "
        f"from 1 to 10 (e.g. '2'), or 'no'."
    )


class LLMWorker:
    """
    Dedicated thread for LLM inference.

    Design principles:
    - Main loop NEVER waits on LLM
    - Stale contexts are dropped (only latest matters)
    - Results are non-blocking to consume
    - Graceful degradation if LLM is slow/unavailable
    """

    def __init__(
        self,
        llm: LLMBackend,
        max_queue_size: int = 5,
        stale_threshold_s: float = 5.0,
        llm_timeout_s: float | None = None,
        energy_tracker: "LLMEnergyTracker | None" = None,
        n_ctx: int = 4096,
        token_counter: Any | None = None,
        pool: "WorkerPool | None" = None,
        tool_index: Any = None,
        session_id: str | None = None,
        *,
        role: "CallRole",
        port: PerceivedTime = HOST_PERCEIVED_TIME,
    ):
        """``port`` is the perceived-time port every prompt this worker builds renders its date and time from (I1); the
        default is the host's, today's local calendar (world clock A-pre PR 2, D-WC7)."""
        from maxim.utils.call_identity import CallRole

        if not isinstance(role, CallRole):
            raise TypeError(f"LLMWorker: role= must be a CallRole, got {role!r} (#1227)")
        # Whose cognition this worker's calls are (#1227, owner decision I6/I10): bound around each dispatch's
        # context copy in ``_call_llm_with_timeout``. The worker holds a router; it is the component that thinks
        # only on behalf of its owner, so B0b cross-checks this role against the boundary-bound agent_id.
        self._role = role
        self._llm = llm
        self._stale_threshold = stale_threshold_s
        # Plan 4 follow-up (2026-04-14): the owning sim/session passes
        # session_id at LLMWorker construction time so every
        # request_context dict this worker builds carries it. This
        # populates session_id on peer_backend_call/peer_backend_failed
        # structured log events AND on outbound X-Maxim-Session-Id
        # headers via the Plan 4 A.2 set_context boundary binding.
        # Callers that don't track sessions (internal sub-workers,
        # exec_agent, api.py) pass session_id=None and their logs
        # continue to emit session_id=null — that's the correct
        # semantic for non-session contexts.
        self._session_id = session_id
        self._inbound_withheld_logged = False  # the held-inbound notice is said once per worker
        # Plan 3.5 R2: agent-level timeout is a strict safety net above
        # the HTTP layer (default 300s, was 60s pre-plan). Explicit caller
        # value wins; otherwise read MAXIM_LLM_CALL_TIMEOUT_S (clamped);
        # otherwise fall back to DEFAULT_LLM_CALL_TIMEOUT_S. See module
        # docstring for the "HTTP layer fires first" contract.
        if llm_timeout_s is None:
            self._llm_timeout = _read_llm_call_timeout_env()
        else:
            self._llm_timeout = llm_timeout_s
        self._energy_tracker = energy_tracker
        self._n_ctx = n_ctx
        self._tool_index = tool_index
        self._token_counter = token_counter or CharEstimateCounter()
        self._reasoning_carryover = ReasoningCarryover(max_entries=5)
        self._cost_energy_scale = _load_cost_bridge_config().get("cost_energy_scale", 100.0)
        self._provider_semaphores: dict[str, threading.Semaphore] = {}

        # Clamp the prompt budget to the SMALLEST declared provider context
        # (1.1 cut-line item 3; the CLAUDE.md "run-config single source"
        # known bug). The pre-fix code took max() across providers — and
        # only when a CLOUD provider was configured — so a mixed lane
        # (local primary 16k + cloud fallback 200k) budgeted prompts at
        # 200k that the local server rejects with a raw HTTP 500
        # (down_500 → provider cooldown → every subsequent call
        # _llm_unavailable → the agent silently takes 0 real actions).
        # A budget smaller than a provider's true window costs headroom;
        # a budget larger than the smallest served window costs the whole
        # session. Providers that declare no n_ctx are skipped (unknown ≠
        # small); the clamp only ever LOWERS the budget, so a cloud-only
        # worker whose constructor n_ctx already matches its profile is
        # unchanged. The auto-spawn half of the known bug is PARTIALLY
        # closed (n_ctx leg 3, 2026-08-09): same-process fresh spawns and
        # owned-server reuse stamp LaneConfig.served_n_ctx, which
        # _build_remote_backend declares on the lane provider entry — so
        # this clamp sees the real served window. Cross-process reuse (a
        # sub-sim on the leader's server: _active_spawner is per-process)
        # still budgets from the profile default, so `maxim config set
        # llm.n_ctx` remains the alignment mechanism for harness
        # topologies.
        #
        # ACCEPTED TRADE (review fold — do NOT re-add max() to "restore
        # cloud routing"): in a mixed lane (local 16k + cloud 200k) the
        # min() budget means prompts never exceed 16k, so the router's
        # context_window_routing can no longer route a long-context burst
        # to the cloud fallback — that window is unreachable by
        # construction. That routing only helped when the local provider's
        # DECLARED n_ctx was truthful; when it lied high (the unfixed
        # auto-spawn leg), the "route away" never fired and the local
        # server 500'd. One conservative budget for all providers is the
        # 1.1 semantics; PER-PROVIDER budgets are the eventual right
        # design and belong with the auto-spawn leg.
        if hasattr(self._llm, "get_provider_configs"):
            try:
                # Positive-only (review fold): with min(), a bogus declared
                # value like -5 or 0 would poison the WHOLE budget — the
                # pre-fix max() made bogus-small harmless, min() inverts the
                # blast radius, so nonpositive declarations are skipped as
                # malformed rather than believed (bool too: True is int 1).
                # The scan is best-effort — ANY failure degrades to a
                # warning + unclamped budget, never a constructor crash
                # (handle-and-log, not a silent swallow).
                declared = [
                    n
                    for cfg in self._llm.get_provider_configs().values()
                    if (raw := cfg.get("n_ctx")) is not None and not isinstance(raw, bool) and (n := int(raw)) > 0
                ]
            except Exception as e:
                logger.warning("provider n_ctx scan failed (%s); keeping n_ctx=%d", e, self._n_ctx)
                declared = []
            if declared:
                smallest = min(declared)
                if smallest < self._n_ctx:
                    logger.warning(
                        "n_ctx clamped %d -> %d: the smallest declared provider context wins "
                        "(a larger budget composes prompts that provider rejects with HTTP 500)",
                        self._n_ctx,
                        smallest,
                    )
                    self._n_ctx = smallest

        # WorkerPool integration
        self._pool: WorkerPool | None = pool
        self._owns_pool = pool is None  # create internal pool in start()

        self._stop_event = threading.Event()

        # Timeout-wrapped LLM calls run on threads of their own (``_start_call_thread``, #1902) while the worker is
        # started; each in-flight call's cancel event is held so ``stop()`` abandons it at once.
        self._calls_open = False
        self._inflight_lock = threading.Lock()
        self._inflight_cancels: set[threading.Event] = set()

        # Metrics
        self._requests_processed = 0
        self._requests_dropped = 0
        self._avg_latency_ms = 0.0

        # Planning liveness (bugs ledger D13): the most recently queued
        # request, so the agent loop's await-window-expiry backstop can
        # requeue a planning turn whose response was silently lost (the
        # loop itself never holds the LLMRequest — submit_context builds it).
        self._last_request: LLMRequest | None = None
        self._last_job_id: str | None = None
        self._last_attempt_rejected = False
        self._last_attempt_consumed = False
        self._last_attempt_started_at: float | None = None  # monotonic; the stall rule's age (#1268 producer 1)
        self._resubmit_seq = 0

        # Acting Coach config (B3): set after construction to inject
        # affordance exploration meta-prompting into LLMRequests.
        self.acting_coach: Any | None = None

        # Entity spec (E2): set after construction to inject entity context
        # (sensors, affordances, failure triggers) into AUT prompts.
        self.entity_spec: dict[str, Any] | None = None

        # When True, the agent owns a SEM body and is running in an embodied
        # arc. Producers (cli.py, simulation/orchestrator.py) set this
        # alongside ``acting_coach`` / ``entity_spec``. Propagated onto every
        # ``LLMRequest`` so prompt_builder can suppress conversational
        # ``respond`` / ``speak`` guidance that the deregistered tools would
        # silently reject. See docs/plans/archive/cradle_activation_fixes.md (B).
        self.is_embodied: bool = False

        # PromptBuilder for prompt construction
        self._prompt_builder = PromptBuilder(
            llm=self._llm,
            reasoning_carryover=self._reasoning_carryover,
            n_ctx=self._n_ctx,
            token_counter=self._token_counter,
            tool_index=self._tool_index,
            port=port,
        )

    def _get_provider_hint(
        self,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str | None, bool]:
        """Preview which provider would handle a request.

        Returns (provider_name, is_cloud) or (None, False) on failure.
        """
        if not hasattr(self._llm, "preview_provider"):
            return None, False
        try:
            preview = self._llm.preview_provider(
                system=system,
                user=user,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if isinstance(preview, dict):
                return preview.get("provider"), bool(preview.get("is_cloud"))
        except Exception:
            pass
        return None, False

    def record_outcome(
        self,
        tool_name: str,
        reasoning: str,
        success: bool,
        result_summary: str,
    ) -> None:
        """Record a decision+outcome into the reasoning carryover buffer."""
        self._reasoning_carryover.record(tool_name, reasoning, success, result_summary)

    def _init_provider_semaphores(self) -> int:
        """Initialize per-provider concurrency semaphores for cloud backends."""
        self._provider_semaphores.clear()
        max_workers = 1
        if hasattr(self._llm, "get_provider_configs"):
            providers = self._llm.get_provider_configs()
            for key, cfg in providers.items():
                provider_type = cfg.get("type", "")
                if not _is_cloud_provider_type(provider_type):
                    continue
                try:
                    limit = int(cfg.get("max_concurrent_requests", 1) or 1)
                except Exception:
                    limit = 1
                limit = max(1, limit)
                self._provider_semaphores[key] = threading.Semaphore(limit)
                max_workers = max(max_workers, limit)
        return max_workers

    def retry_with_timeout(self, request: LLMRequest, timeout_s: float) -> bool:
        """Resubmit a request with a per-request timeout override.

        Used when the user asks for more processing time after a timeout.
        The override applies only to this request and does not affect
        the worker's default timeout for other requests.

        Returns True if queued, False if queue full.
        """
        old_timeout = self._llm_timeout
        request.timeout_override = timeout_s
        logger.info("Retrying LLM request with timeout=%.0fs (was %.0fs)", timeout_s, old_timeout)
        return self._resubmit(request, job_suffix="retry")

    def requeue_request(
        self, request: LLMRequest, *, failed_tool: str | None = None, reason: str | None = None
    ) -> bool:
        """Requeue a planning turn whose response was invalid or lost
        (bugs ledger D13). Parse-failure retries are byte-identical apart from
        freshness metadata. When ``failed_tool`` is supplied, the exact
        rejected name is added to this request's corrective prompt context so
        a responsive model is not asked the same question byte-identically.

        Returns True if queued, False if queue full or the pool is gone.
        """
        self._add_failed_tool_feedback(request, failed_tool)
        self._add_planning_correction(request, reason)
        return self._resubmit(request, job_suffix="liveness-retry")

    def requeue_last_request(self, *, failed_tool: str | None = None, reason: str | None = None) -> bool:
        """Requeue the most recently submitted request (D13 await-window
        backstop — the loop holds no LLMRequest of its own). False when
        nothing was ever submitted."""
        request = self._last_request
        if request is None:
            return False
        return self.requeue_request(request, failed_tool=failed_tool, reason=reason)

    @staticmethod
    def _add_planning_correction(request: LLMRequest, reason: str | None) -> None:
        """Record why the model's last answer to THIS request was rejected, when the reason has a correction
        (``prompt_builder.PLANNING_CORRECTIONS``); infrastructure faults add nothing, so their retry is unchanged."""
        if reason in PLANNING_CORRECTIONS and request.planning_corrections[-1:] != [reason]:
            request.planning_corrections.append(reason)

    @staticmethod
    def _add_failed_tool_feedback(request: LLMRequest, failed_tool: str | None) -> None:
        """Attach turn-local corrective feedback for an unavailable tool."""
        if failed_tool and failed_tool not in request.failed_tools:
            request.failed_tools.append(failed_tool)

    def latest_attempt_state(self) -> LLMAttemptState:
        """Return the exact WorkerPool state for this worker's latest job.

        ``COMPLETED`` remains observable until ``get_latest_proposal`` pops
        the result, closing the provider-return/result-publication race that a
        wall-clock delay cannot close. A rejected submit is reported as
        ``FAILED`` even when no pool exists to hold a registry entry.
        """
        if self._last_job_id is None:
            return LLMAttemptState.NONE
        if self._last_attempt_rejected:
            return LLMAttemptState.FAILED
        if self._last_attempt_consumed:
            return LLMAttemptState.CONSUMED
        if self._pool is None:
            return LLMAttemptState.MISSING

        from maxim.runtime.worker_pool import JobStatus

        status = self._pool.registry.get_status(self._last_job_id)
        if status is None:
            return LLMAttemptState.MISSING
        return {
            JobStatus.PENDING: LLMAttemptState.PENDING,
            JobStatus.RUNNING: LLMAttemptState.RUNNING,
            JobStatus.COMPLETED: LLMAttemptState.COMPLETED,
            JobStatus.FAILED: LLMAttemptState.FAILED,
            JobStatus.CANCELLED: LLMAttemptState.CANCELLED,
        }.get(status, LLMAttemptState.MISSING)

    def outstanding_attempt_s(self) -> float | None:
        """Seconds the latest planning attempt has been waiting on the provider (queued or running), or ``None``. The
        heartbeat's stall rule reads it: a turn stuck past the threshold with no live call is a stall (owner decision
        2026-10-14). A COMPLETED result the loop has not consumed yet is NOT outstanding: the provider answered, and a
        paused loop or one running a long tool consumes it later (D13's active set keeps COMPLETED for a different
        reason, the publication race). The state is read before the stamp, and ``_begin_attempt`` stamps first, so a
        new job is never paired with the previous attempt's start."""
        if self.latest_attempt_state() not in (LLMAttemptState.PENDING, LLMAttemptState.RUNNING):
            return None
        started = self._last_attempt_started_at
        return None if started is None else time.monotonic() - started

    def _begin_attempt(self, job_id: str) -> None:
        """Install one exact job as the lifecycle source of truth."""
        self._last_attempt_started_at = time.monotonic()  # first: a concurrent reader never pairs old start + new job
        self._last_job_id = job_id
        self._last_attempt_rejected = False
        self._last_attempt_consumed = False

    def _reject_attempt(self) -> None:
        self._last_attempt_rejected = True

    def _consume_attempt(self, job_id: str) -> None:
        if job_id == self._last_job_id:
            self._last_attempt_consumed = True

    def _resubmit(self, request: LLMRequest, *, job_suffix: str) -> bool:
        """Shared requeue body: refresh the timestamp so the staleness guard
        doesn't drop the retry, then submit to the large lane."""
        request.timestamp = time.time()
        request.sort_index = (-request.priority, request.timestamp)

        # Distinct job_id per attempt: JobRegistry.register overwrites the
        # status entry and replaces the completion Event for a repeated id,
        # so a retry colliding with a still-queued earlier retry would lose
        # one of them (pre-merge review, architecture lens N3).
        self._resubmit_seq += 1
        job_suffix = f"{job_suffix}-{self._resubmit_seq}"
        job_id = f"{request.request_id}-{job_suffix}"
        self._begin_attempt(job_id)

        if self._pool is None:
            self._reject_attempt()
            return False

        def _retry_fn(prefetched=None):
            if self._stop_event.is_set():
                return None
            proposal = self._run_request(request)
            self._requests_processed += 1
            return proposal

        from maxim.runtime.worker_pool import LaneStopped  # the stopped-lane refusal (accepted client scope)

        try:
            self._pool.submit(
                lane=PLANNING_LANE,
                job_id=job_id,
                fn=_retry_fn,
                priority=-request.priority,
            )
            return True
        except (queue.Full, LaneStopped):  # LaneStopped: a requeue that raced stop()
            self._reject_attempt()
            self._requests_dropped += 1
            return False

    def start(self) -> None:
        """Start the LLM worker via WorkerPool."""
        self._stop_event.clear()
        # The process stop request sets this event, so an in-flight call is abandoned at its next 0.5 s poll
        # (``_call_llm_with_timeout``); registered AFTER the clear, so a worker started under a request is born stopped
        # (#1438 PR 1b).
        register_stop_event(self._stop_event)

        # Initialize provider semaphores for concurrency control
        self._init_provider_semaphores()

        self._calls_open = True  # _call_llm_with_timeout runs calls from here until stop()

        # Create internal WorkerPool if none was provided
        if self._owns_pool:
            from maxim.runtime.worker_pool import LaneConfig, WorkerPool

            self._pool = WorkerPool(
                lane_configs={
                    "large": LaneConfig(name="large", max_workers=1, requires_gpu=True),
                }
            )

        if self._pool is not None:
            self._pool.start()
        logger.info("LLM worker started")

    def stop(self) -> None:
        """Stop the LLM worker."""
        self._stop_event.set()

        # Abandon every call in flight now, before the pool's stop and not at its waiter's next 0.5 s poll: its read
        # ends on the cancel event (utils/http.py), so its thread, its connection and the router's lock do not
        # outlive this stop (#1902).
        self._calls_open = False
        with self._inflight_lock:
            inflight = list(self._inflight_cancels)
        for cancel_event in inflight:
            cancel_event.set()

        if self._pool is not None and self._owns_pool:
            self._pool.stop()
        logger.info("LLM worker stopped")

    def _call_llm_with_timeout(
        self,
        prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        provider_hint: str | None = None,
        request_context: dict[str, Any] | None = None,
        system_override: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking: dict[str, Any] | None = None,
        stream: bool = False,
        timeout_override: float | None = None,
    ) -> dict[str, Any] | None:
        """Call LLM with timeout to allow graceful shutdown.

        Plan 3.5 R4: wires a cooperative cancellation Event into the
        submitted work via ``contextvars.copy_context().run``. When the
        agent-level timeout fires (or ``_stop_event`` is set), we call
        ``cancel_event.set()`` so the orphan thread's next checkpoint
        check sees it and raises ``BackendDown``, unwinding the
        ``router._inference_lock`` context manager cleanly. Without this,
        ``future.cancel()`` only sets a flag and the orphan keeps the
        lock held until the underlying HTTP call naturally errors —
        which was the 125s stacked-timeout cascade exposed by trace2.

        Returns:
            LLM response dict or None if timeout/error/shutdown.
        """
        import contextvars

        from maxim.utils.cancellation import (
            mark_abandons_on_stop,
            reset_abandons_on_stop,
            reset_cancel_event,
            set_cancel_event,
        )
        from maxim.utils.call_identity import role_scope

        if self._stop_event.is_set() or not self._calls_open:
            return None

        # Plan 3.5 R4: bind a cancellation Event in the current context
        # BEFORE capturing the context for the worker thread. The Event
        # is shared by reference — mutations in this thread are visible
        # in the worker thread on its next checkpoint check.
        cancel_event = threading.Event()
        cancel_token = set_cancel_event(cancel_event)
        with self._inflight_lock:
            self._inflight_cancels.add(cancel_event)
        # #1227: the call's identity is the BOUND one (the boundary's context_scope, re-entered by the pool job from
        # the request's capture, ``_process_request``). Before #1227 this re-bound the contextvar from the request
        # dict, so every AUT planning call reported ``llm_worker``; the dict now names only the code path.
        try:
            # This worker abandons its own call when the process stop is requested (its stop event is registered
            # with it, #1438 PR 1b), so the router runs the call inline rather than abandoning it a second time. Set
            # inside the try, so the finally always resets it: a leaked marker would exempt this thread's later
            # direct router calls from the stop's abandon.
            abandons_token = mark_abandons_on_stop()
            # copy_context() snapshots the current context (including the
            # cancellation binding we just set). ctx.run(worker_fn, *args)
            # executes worker_fn inside that captured context in the
            # worker thread. Without this wrapper, ContextVars don't
            # propagate across ThreadPoolExecutor boundaries — see the
            # regression test in tests/unit/test_cancellation.py.
            with role_scope(self._role):  # the ONE dispatch this copy carries claims the worker's role (#1227)
                ctx = contextvars.copy_context()
            # The time this call is allowed, stamped for the in-flight registry so the simulation stall detector
            # judges a non-streaming call by the time IT was given (a timeout-retry's doubled allowance included).
            if isinstance(request_context, dict):
                request_context = {**request_context, "allowed_s": timeout_override or self._llm_timeout}
            future = _start_call_thread(
                ctx.run,
                self._llm.generate_json,
                prompt,
                temperature,
                max_tokens,
                provider_hint=provider_hint,
                request_context=request_context,
                system_override=system_override,
                tools=tools,
                thinking=thinking,
                stream=stream,
            )
            # Wait with timeout, checking stop_event periodically
            timeout_remaining = timeout_override or self._llm_timeout
            poll_interval = 0.5
            while timeout_remaining > 0:
                if self._stop_event.is_set():
                    # Signal the orphan to unwind, then drop the future.
                    cancel_event.set()
                    future.cancel()
                    return None
                try:
                    result = future.result(timeout=min(poll_interval, timeout_remaining))
                    return result
                except concurrent.futures.TimeoutError:
                    timeout_remaining -= poll_interval
                    continue
            # Final timeout exceeded
            logger.warning("LLM call timed out after %.1fs", self._llm_timeout)
            # Plan 3.5 R4: set the cancellation Event BEFORE future.cancel().
            # The orphan thread's next checkpoint check (inside the backend)
            # will see is_cancelled() → True and raise BackendDown, which
            # unwinds router._inference_lock cleanly via the with-block.
            cancel_event.set()
            future.cancel()
            # Each call has its own thread (#1902), so an orphan wedged before its next checkpoint never queues the
            # next call behind it; the cancellation Event is what unwinds it.
            return {"_timeout": True, "_timeout_s": self._llm_timeout}
        except concurrent.futures.CancelledError:
            return None
        except OptionalDependencyError as e:
            # A requested backend's optional dependency is not installed. This
            # is a SETUP error: the agent loop runs inference in a worker
            # thread, so the exception can't hard-abort the main process from
            # here, but it MUST be unmistakable in the logs (the 2026-06-05
            # incident degraded silently into _llm_unavailable). Log at ERROR
            # with the actionable pip-install hint, distinct from the generic
            # call-failure path below. The synchronous CLI/API validation
            # (models/language/config.py::cloud_profile_refusal, asked by the CLI and api._validate_model) is
            # what actually aborts the run before reaching here.
            logger.error(
                "LLM backend dependency missing — inference cannot run: %s. %s",
                e,
                getattr(e, "fix_hint", ""),
            )
            return None
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            return None
        finally:
            # Always restore the prior cancellation binding to avoid
            # leaking this request's Event into any later context.
            reset_cancel_event(cancel_token)
            with self._inflight_lock:
                self._inflight_cancels.discard(cancel_event)
            reset_abandons_on_stop(abandons_token)

    def _record_usage(
        self,
        *,
        prompt: str,
        response: dict[str, Any] | None,
        latency_ms: float,
        request_id: str,
        lane: str,
        mode_name: str = "unknown",
    ) -> None:
        """Book one call's tokens, latency and cost into the energy tracker and registry.

        ``mode_name`` is a CODE-PATH label (the request's mode, or ``generate_json_direct``'s caller label such as
        ``"exec_agent"``): it lands as the energy record's ``mode`` and is never the call's identity (#1227). Who
        made the call and whose cognition it was are the bound ``agent_id`` and the router's claimed ``role``,
        which ``call_accounting`` counts per dispatch; nothing reads ``mode`` as an agent."""
        if not response or not isinstance(response, dict):
            return

        usage = response.get("usage") if isinstance(response.get("usage"), dict) else None
        if usage is None:
            usage = response.get("_usage") if isinstance(response.get("_usage"), dict) else {}
        if not isinstance(usage, dict):
            usage = {}

        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))

        if self._energy_tracker is not None:
            # Estimate tokens if missing from usage payload
            if input_tokens == 0:
                input_tokens = len(prompt) // 4
            if output_tokens == 0:
                try:
                    response_str = json.dumps(response)
                    output_tokens = len(response_str) // 4
                except Exception:
                    output_tokens = 50

            try:
                self._energy_tracker.record(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    model=getattr(self._llm, "model_name", "unknown"),
                    latency_ms=latency_ms,
                    context={
                        "request_id": request_id,
                        "mode": mode_name or "unknown",
                        "lane": lane,
                    },
                )
            except Exception as e:
                logger.debug("Failed to record LLM energy: %s", e)

        cost_usd = usage.get("cost_usd", 0) if isinstance(usage, dict) else 0
        if cost_usd:
            try:
                from maxim.energy.signal import EnergySignal, EnergyType
                from maxim.energy.registry import get_global_registry

                registry = get_global_registry()
                signal = EnergySignal(
                    energy_type=EnergyType.LLM_COST,
                    amount=float(cost_usd) * float(self._cost_energy_scale or 100.0),
                    source="llm_cost",
                    duration_ms=latency_ms,
                    context={
                        "usd": float(cost_usd),
                        "model": usage.get("model") if isinstance(usage, dict) else "",
                        "provider": usage.get("provider") if isinstance(usage, dict) else "",
                        "lane": lane,
                    },
                )
                registry.record_signal(signal)
            except Exception as e:
                logger.debug("Failed to record LLM cost energy: %s", e)

    def generate_json_direct(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        request_id: str,
        agent_name: str = "exec_agent",
        lane: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> dict[str, Any] | None:
        """Direct JSON generation path for specialized prompts (ExecAgent)."""
        if self._stop_event.is_set():
            return None

        start_time = time.time()
        provider_hint = None
        provider_semaphore = None
        is_cloud = False

        provider_hint, is_cloud = self._get_provider_hint(
            system,
            user,
            temperature,
            max_tokens,
        )

        lane_name = lane or PLANNING_LANE
        if provider_hint and provider_hint in self._provider_semaphores:
            provider_semaphore = self._provider_semaphores[provider_hint]

        request_context = {
            "request_id": request_id,
            "agent": agent_name,
            "lane": lane_name,
            "provider_hint": provider_hint or "",
            "session_id": self._session_id,
        }

        call_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "provider_hint": provider_hint,
            "request_context": request_context,
            "system_override": system,
        }
        if tools:
            call_kwargs["tools"] = tools
        if thinking:
            call_kwargs["thinking"] = thinking
        if stream:
            call_kwargs["stream"] = True

        if provider_semaphore:
            with provider_semaphore:
                response = self._call_llm_with_timeout(user, **call_kwargs)
        else:
            response = self._call_llm_with_timeout(user, **call_kwargs)

        latency_ms = (time.time() - start_time) * 1000
        self._update_avg_latency(latency_ms)
        self._record_usage(
            prompt=f"{system}\n\n{user}".strip(),
            response=response if isinstance(response, dict) else None,
            latency_ms=latency_ms,
            request_id=request_id,
            lane=lane_name,
            mode_name=agent_name,  # the caller's code-path label (the request's ``component``), not its identity (#1227)
        )
        self._requests_processed += 1
        return response

    def get_budget_context(self) -> str:
        """Expose budget context for external prompt builders."""
        try:
            return self._build_budget_context()
        except Exception as e:
            logger.debug("Failed to build budget context: %s", e)
            return ""

    def submit_context(
        self,
        context: StructuredContext,
        mode: ModeInfo,
        autonomy_level: AutonomyLevel,
        internet_access: bool,
        internet_policy_summary: str,
        priority: int = 0,
        *,
        available_tools: Collection[str] | None = None,
        tool_descriptions: dict[str, str] | None = None,
        context_pool_text: str = "",
        agent_states: list[dict[str, Any]] | None = None,
        recent_outcomes: list[dict[str, Any]] | None = None,
        use_tool_prompting: bool = False,
        triggering_input: str = "",
        triggering_input_source: str = "",
        carried_request: str = "",
        carried_request_source: str = "",
        triggering_input_origin: InputSource = InputSource.UNKNOWN,
        carried_request_origin: InputSource = InputSource.UNKNOWN,
        followup: FollowupView | None = None,
        accompanying_followup: FollowupView | None = None,
        conversation_history_text: str = "",
        pending_modification: dict[str, Any] | None = None,
        prefetch_context: str = "",
        skip_exploration: bool = False,
        is_sleeping: bool = False,
        protocol_context: str = "",
        failed_tools: list[str] | None = None,
        deliberation_available: bool,
        deferred_inputs: list[str],
        deferred_input_origins: list[InputSource] | None = None,
        inbound_feed: Any = None,
        origin: InputSource = InputSource.UNKNOWN,
    ) -> bool:
        """
        Submit context for LLM processing (non-blocking).

        Returns True if queued, False if dropped (queue full).
        Main loop should call this frequently; stale requests are pruned.

        Args:
            context: Structured context from memory agent
            mode: Current mode information
            autonomy_level: Current autonomy level
            internet_access: Whether internet is available
            internet_policy_summary: Summary of internet policy
            priority: Request priority (higher = more urgent)
            available_tools: Tool names available in current mode (the loop passes a set or a list)
            tool_descriptions: Dict of tool name -> description for prompts
            context_pool_text: Accumulated context/observations summary
            agent_states: List of agent state snapshots
            recent_outcomes: List of recent action outcomes for learning
            use_tool_prompting: Whether to use full tool-aware prompts
            triggering_input: The user input that triggered this request
            triggering_input_source: Its channel ("CLI", "voice"; "" unknown): request data only, never a trust
            triggering_input_origin: Who said it (#1943): the prompt's label reads this; UNKNOWN (labelled) unsaid
            carried_request_origin: A deliberation continuation's carried request's origin, likewise
            followup: The tool follow-up the request answers (#1943), or None
            accompanying_followup: A tool follow-up riding a request that answers a new input (#835), or None
            deferred_input_origins: Who said each of ``deferred_inputs``, by position (#1943, point 5); a missing or
                short list leaves the rest UNKNOWN (labelled unverified), never trusted
            origin: The least-trusted human input the request renders as an instruction (#1729); UNKNOWN unsaid
            conversation_history_text: Formatted conversation history for context
        """
        from maxim.utils.http import current_context

        request = LLMRequest(
            request_id=f"req-{time.time_ns()}",
            context=context,
            mode=mode,
            autonomy_level=autonomy_level,
            internet_access=internet_access,
            internet_policy_summary=internet_policy_summary,
            priority=priority,
            available_tools=available_tools or set(),
            tool_descriptions=tool_descriptions or {},
            context_pool_text=context_pool_text,
            agent_states=agent_states or [],
            recent_outcomes=recent_outcomes or [],
            use_tool_prompting=use_tool_prompting,
            triggering_input=triggering_input,
            triggering_input_source=triggering_input_source,
            carried_request=carried_request,
            carried_request_source=carried_request_source,
            triggering_input_origin=triggering_input_origin,
            carried_request_origin=carried_request_origin,
            followup=followup,
            accompanying_followup=accompanying_followup,
            conversation_history_text=conversation_history_text,
            pending_modification=pending_modification,
            prefetch_context=prefetch_context,
            skip_exploration=skip_exploration,
            is_sleeping=is_sleeping,
            protocol_context=protocol_context,
            acting_coach=self.acting_coach,
            entity_spec=self.entity_spec,
            is_embodied=self.is_embodied,
            failed_tools=failed_tools or [],
            deliberation_available=deliberation_available,
            deferred_inputs=list(deferred_inputs),
            deferred_input_origins=list(deferred_input_origins or []),
            inbound_feed=inbound_feed,
            identity=current_context(),  # #1227: the loop thread's bound identity, re-entered by the pool job
            origin=origin,  # #1729: the loop's least-trusted rendered instruction; UNKNOWN when unsaid
        )

        if self._pool is not None:
            lane = PLANNING_LANE
            request.lane = lane
            # D13: stash BEFORE the submit attempt. A submit rejected on
            # queue.Full is itself a lost planning turn, and the loop's
            # backstop recovers it via requeue_last_request() — which must
            # hand back THIS request, not the previous (already answered)
            # one (pre-merge review, executor lens F6).
            self._last_request = request
            self._begin_attempt(request.request_id)

            # WorkerPool mode: wrap _process_request in a job
            def _infer_job(prefetched=None):
                # Staleness guard inside the job
                age = time.time() - request.timestamp
                if age > self._stale_threshold:
                    self._requests_dropped += 1
                    logger.debug("Dropped stale LLM request (age=%.2fs)", age)
                    return None
                if self._stop_event.is_set():
                    return None
                proposal = self._run_request(request)
                self._requests_processed += 1
                return proposal

            from maxim.runtime.worker_pool import LaneStopped  # the stopped-lane refusal (accepted client scope)

            try:
                # Negate priority: higher caller priority -> lower queue value
                self._pool.submit(
                    lane=lane,
                    job_id=request.request_id,
                    fn=_infer_job,
                    priority=-priority,
                )
                return True
            except (queue.Full, LaneStopped) as exc:  # LaneStopped: a request that raced stop()
                self._reject_attempt()
                self._requests_dropped += 1
                logger.warning(
                    "LLM request dropped (%s): %s (total dropped: %d)",
                    "lane stopped" if isinstance(exc, LaneStopped) else "queue full",
                    request.request_id if hasattr(request, "request_id") else "unknown",
                    self._requests_dropped,
                )
                return False

    # Tier lanes the LLM worker dispatches to. Cloud/local dispatch is
    # handled internally by the tier's backend (LaneBackendManager).
    _INFER_LANES = ("large",)

    def get_latest_proposal(self) -> LLMProposal | None:
        """
        Get the most recent proposal (non-blocking).

        Main loop calls this each iteration to check for LLM output.
        Returns None if no proposal available.
        """
        if self._pool is None:
            return None
        for lane in self._INFER_LANES:
            completed = self._pool.get_completed(lane)
            if completed is not None:
                self._consume_attempt(completed.job_id)
                if completed.result is not None:
                    return completed.result
        return None

    def get_all_proposals(self) -> list[LLMProposal]:
        """Get all pending proposals (non-blocking) from the large tier."""
        if self._pool is None:
            return []
        proposals = []
        for lane in self._INFER_LANES:
            while True:
                completed = self._pool.get_completed(lane)
                if completed is None:
                    break
                self._consume_attempt(completed.job_id)
                if completed.result is not None:
                    proposals.append(completed.result)
        return proposals

    def _run_request(self, request: LLMRequest) -> LLMProposal | None:
        """Run ``_process_request`` inside the identity its submitter's thread had bound (#1227): the pool's
        executor and dispatcher threads copy no context, so the capture made at ``submit_context`` is re-entered
        here, fresh per run (a requeue reuses the same capture and never re-captures). No capture: no binding, so
        the call is ``unattributed``, which fails a B0b claim closed."""
        from maxim.utils.http import context_scope

        if request.identity is None:
            return self._process_request(request)
        with context_scope(request.identity):
            return self._process_request(request)

    def _process_request(self, request: LLMRequest) -> LLMProposal | None:
        """Process a single LLM request."""
        start_time = time.time()

        try:
            prompt = self._build_prompt(request)

            # Skip LLM call if no meaningful prompt (idle observation).
            # Return None — callers already handle None from get_latest_proposal.
            if not prompt or not prompt.strip():
                logger.debug("Empty prompt for request %s — skipping LLM call", request.request_id)
                return None

            # Check for shutdown before LLM call
            if self._stop_event.is_set():
                return LLMProposal(
                    request_id=request.request_id,
                    action=None,
                    reasoning="Shutdown requested",
                    strategy_used=None,
                    confidence=0.0,
                    mode_goal_achieved=False,
                    citations=[],
                    latency_ms=(time.time() - start_time) * 1000,
                    error="shutdown",
                    triggering_input=request.triggering_input,
                    origin=request.origin,  # copied, never recomputed (#1729)
                    original_request=request,
                )

            response = self._call_planning_llm(request, prompt)

            # Check for timeout -- ask user if they want to wait longer
            if isinstance(response, dict) and response.get("_timeout"):
                timeout_s = response.get("_timeout_s", self._llm_timeout)
                timeout_msg = _timeout_retry_message(request.triggering_input, timeout_s)
                return LLMProposal(
                    request_id=request.request_id,
                    action={
                        "tool_name": "respond",
                        "params": {"message": timeout_msg},
                        "_timeout_retry": True,
                        "_original_request": request,
                        "_timeout_s": timeout_s,
                    },
                    reasoning="llm_timeout",
                    strategy_used="fallback",
                    degraded=True,
                    confidence=0.7,
                    mode_goal_achieved=False,
                    citations=[],
                    latency_ms=(time.time() - start_time) * 1000,
                    triggering_input=request.triggering_input,
                    origin=request.origin,  # copied, never recomputed (#1729)
                    original_request=request,
                )

            # Check for shutdown after LLM call
            if self._stop_event.is_set():
                return LLMProposal(
                    request_id=request.request_id,
                    action=None,
                    reasoning="Shutdown requested",
                    strategy_used=None,
                    confidence=0.0,
                    mode_goal_achieved=False,
                    citations=[],
                    latency_ms=(time.time() - start_time) * 1000,
                    error="shutdown",
                    triggering_input=request.triggering_input,
                    origin=request.origin,  # copied, never recomputed (#1729)
                    original_request=request,
                )

            latency_ms = (time.time() - start_time) * 1000
            self._update_avg_latency(latency_ms)

            self._record_usage(
                prompt=prompt,
                response=response if isinstance(response, dict) else None,
                latency_ms=latency_ms,
                request_id=request.request_id,
                lane=request.lane or PLANNING_LANE,
                mode_name=request.mode.name if request.mode else "unknown",
            )

            _sim_log_raw_response(response)  # trace for simulation debugging

            if not response or not isinstance(response, dict):
                # LLM failed - generate a fallback response for the user.
                # original_request rides along so the agent loop can requeue
                # the planning turn instead of dropping it (bugs ledger D13).
                fallback = self._generate_llm_fallback(request)
                if fallback:
                    return LLMProposal(
                        request_id=request.request_id,
                        action=fallback,
                        reasoning="llm_fallback",
                        strategy_used="fallback",
                        degraded=True,
                        confidence=0.7,
                        mode_goal_achieved=False,
                        citations=[],
                        latency_ms=latency_ms,
                        triggering_input=request.triggering_input,
                        origin=request.origin,  # copied, never recomputed (#1729)
                        original_request=request,
                    )

                return LLMProposal(
                    request_id=request.request_id,
                    action=None,
                    reasoning="LLM returned invalid response",
                    strategy_used=None,
                    confidence=0.0,
                    mode_goal_achieved=False,
                    citations=[],
                    latency_ms=latency_ms,
                    error="Invalid LLM response",
                    triggering_input=request.triggering_input,
                    origin=request.origin,  # copied, never recomputed (#1729)
                    original_request=request,
                )

            # Extract next_actions if present (sequential execution)
            next_actions = response.get("next_actions", [])
            if not isinstance(next_actions, list):
                next_actions = []

            # Extract parallel_actions if present (batched execution)
            # These execute together before the next LLM call
            parallel_actions = response.get("parallel_actions", [])
            if not isinstance(parallel_actions, list):
                parallel_actions = []

            # Extract planning mode fields (prefixed with _)
            plan_text = response.pop("_plan_text", None)
            requires_approval = response.pop("_requires_approval", False)

            # PFC deliberation: ready_to_act defaults to True (backward compat)
            ready_to_act = bool(response.get("ready_to_act", True))

            proposal = LLMProposal(
                request_id=request.request_id,
                action=response.get("action"),
                reasoning=response.get("reasoning", ""),
                strategy_used=response.get("strategy"),
                confidence=response.get("confidence", 0.5),
                mode_goal_achieved=response.get("mode_goal_achieved", False),
                citations=response.get("citations", []),
                latency_ms=latency_ms,
                next_actions=next_actions,
                parallel_actions=parallel_actions,
                triggering_input=request.triggering_input,
                origin=request.origin,  # copied, never recomputed (#1729)
                original_request=request,
                plan_text=plan_text,
                requires_approval=requires_approval,
                ready_to_act=ready_to_act,
                inbound_rendered_ids=tuple(request.inbound_rendered_ids),  # #1481: the success branch only
                inbound_feed=request.inbound_feed,
            )
            _sim_log_proposal_built(proposal, request)
            return proposal

        except Exception as e:
            try:
                from maxim.simulation.sim_logger import sim_log
                from maxim.utils.http import redact_urls  # an LLM error can carry user:pw@ or a private path (#997)

                sim_log("EXEC", f"LLMProposal EXCEPTION: {type(e).__name__}: {redact_urls(str(e))}")
            except Exception:
                pass
            latency_ms = (time.time() - start_time) * 1000
            return LLMProposal(
                request_id=request.request_id,
                action=None,
                reasoning="",
                strategy_used=None,
                confidence=0.0,
                mode_goal_achieved=False,
                latency_ms=latency_ms,
                error=str(e),
                triggering_input=request.triggering_input,
                origin=request.origin,  # copied, never recomputed (#1729)
                # D13: an exception-path failure is a lost planning turn too.
                original_request=request,
            )

    def _call_planning_llm(self, request: LLMRequest, prompt: str) -> dict[str, Any] | None:
        """The planning call for ``request``'s built ``prompt``, then the inbound messages it showed the model
        (``_record_inbound_rendered`` on what the router sent: a redacting cloud backend withholds them, so they stay
        held, said once per worker)."""
        with record_dispatches() as sent:
            # Use mode-specific max tokens for dynamic response length
            max_tokens = request.mode.max_response_tokens
            provider_hint, _ = self._get_provider_hint(
                "",
                prompt,
                0.3,
                max_tokens,
            )
            provider_semaphore = None
            if provider_hint and provider_hint in self._provider_semaphores:
                provider_semaphore = self._provider_semaphores[provider_hint]

            request_context = {
                # #1944 PR B2: the send's bound origin (design item 1), counted where the router dispatches it
                "origin": request.origin,
                "request_id": request.request_id,
                "agent": "llm_worker",
                "lane": request.lane or PLANNING_LANE,
                "provider_hint": provider_hint or "",
                "session_id": self._session_id,
            }

            if provider_semaphore:
                with provider_semaphore:
                    response = self._call_llm_with_timeout(
                        prompt,
                        temperature=0.3,
                        max_tokens=max_tokens,
                        provider_hint=provider_hint,
                        request_context=request_context,
                        timeout_override=request.timeout_override,
                    )
            else:
                response = self._call_llm_with_timeout(
                    prompt,
                    temperature=0.3,
                    max_tokens=max_tokens,
                    provider_hint=provider_hint,
                    request_context=request_context,
                    timeout_override=request.timeout_override,
                )
        if _no_model_read_it(response, sent):
            # No backend answered (a timeout, every provider failed or answered empty): nothing was shown.
            request.inbound_rendered_ids = []
        elif _record_inbound_rendered(request, prompt, sent) and not self._inbound_withheld_logged:
            self._inbound_withheld_logged = True
            logger.warning(
                "Inbound messages are held, not shown: the cloud redaction policy keeps them from the model, so none "
                "is acknowledged (said once per run)"
            )
        return response

    # ── Delegation to extracted modules ──────────────────────────────────

    def _generate_llm_fallback(self, request: LLMRequest) -> dict[str, Any] | None:
        """Delegate to module-level generate_llm_fallback()."""
        return generate_llm_fallback(request)

    # ── Delegation to PromptBuilder ──────────────────────────────────────

    def _build_prompt(self, request: LLMRequest) -> str:
        """The prompt for ``request``. Which inbound messages it showed is recorded after the call
        (``_call_planning_llm``), from what was sent."""
        return self._prompt_builder.build_prompt(request)

    def _build_budget_context(self) -> str:
        return self._prompt_builder.build_budget_context()

    # ── Metrics ──────────────────────────────────────────────────────────

    def _update_avg_latency(self, latency_ms: float) -> None:
        """Update rolling average latency."""
        alpha = 0.1  # Smoothing factor
        self._avg_latency_ms = alpha * latency_ms + (1 - alpha) * self._avg_latency_ms

    @property
    def router(self) -> Any:
        """The LLM router this worker calls."""
        return self._llm

    @property
    def n_ctx(self) -> int:
        """The prompt budget this worker composes to: the router's window, clamped to the smallest
        declared provider context."""
        return self._n_ctx

    @property
    def stats(self) -> dict[str, Any]:
        """Get worker statistics."""
        return {
            "requests_processed": self._requests_processed,
            "requests_dropped": self._requests_dropped,
            "avg_latency_ms": self._avg_latency_ms,
            "pool_running": self._pool is not None,
        }
