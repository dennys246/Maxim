"""LLM type definitions — pure data types with no business logic.

Extracted from router.py for modularity. These types are used by
LLMRouter, backends (openai, anthropic), and external callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from maxim.exceptions import ConfigurationError

# ─────────────────────────── Plan 2 R2b constants ──────────────────────────

INFERENCE_BROKEN_BACKOFF_S: float = 15.0
"""Single source of truth for how long the router backs off on
``BackendInferenceBroken`` and how long ``probe_cache`` treats an
``inference_broken`` probe outcome as authoritative. Plan 2 R2c's
``probe_cache.CACHE_TTL_BY_OUTCOME`` imports this; Plan 3's router
integration must import it too. Do not duplicate the value."""

BUSY_MAX_PROGRESS_IDLE_S: float = 120.0
"""The wedge rule (owner decision 2026-12-05, #1609): a leader whose proxy reports requests in flight is ``busy``
only while its upstream made progress (a header or body byte, or a completion) within this many seconds
(``in_flight_idle_s`` on ``/v1/debug/ping``). Past it the peer reads ``inference_broken`` without sending its
readiness completion, so an abandoned probe held by a wedged upstream cannot keep the wedge looking busy."""


@dataclass(slots=True)
class LLMResponse:
    """Structured response from any LLM backend.

    Token telemetry contract (CC12, frozen at 1.0):

    - ``input_tokens`` — total prompt tokens (cached + uncached + cache-write)
    - ``output_tokens`` — generated tokens
    - ``cached_tokens`` (property) — alias for ``cached_input_tokens``;
      exposed under the de-facto-standard name used by Anthropic and
      OpenAI usage payloads
    - ``cached_input_tokens`` — cached portion of input (legacy name,
      kept for ``CostTracker`` / router internals)
    - ``uncached_input_tokens`` — non-cached portion of input
      (cost-calculation detail; not part of the public contract)
    - ``cache_write_input_tokens`` — the portion of input written to the
      provider's prompt cache on this call (Anthropic's
      ``cache_creation_input_tokens``), billed at the model's cache-write
      price. ``input_tokens`` = cached + uncached + cache-write (cost-calculation
      detail; not part of the public contract)

    External callers should prefer ``cached_tokens`` over
    ``cached_input_tokens``.
    """

    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0
    provider: str = ""
    stop_reason: str = ""
    tool_calls: list[dict[str, Any]] | None = None
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_write_input_tokens: int = 0

    @property
    def cached_tokens(self) -> int:
        """Standard-name alias for :attr:`cached_input_tokens` (CC12, 1.0)."""
        return self.cached_input_tokens


@dataclass(slots=True)
class RoutingPolicy:
    """Governs routing and budget enforcement for providers."""

    provider_priority: list[str] = field(default_factory=list)
    fallback_on_rate_limit: bool = True
    fallback_on_timeout: bool = True
    fallback_on_budget_exceeded: str = "local"
    require_cloud_opt_in: bool = True
    context_window_routing: bool = True
    max_cost_per_request: float = 0.50
    max_cost_per_hour: float = 1.00
    max_cost_per_day: float = 10.00
    max_cost_per_month: float = 100.00
    max_session_cost: float = 5.00  # Hard ceiling — rejects ALL requests when hit
    cost_warning_threshold: float = 0.80
    cost_critical_threshold: float = 0.95


# ─────────────────────────── Plan 2 R2b: BackendError taxonomy ─────────────


class BackendError(Exception):
    """Base for all backend-raised errors.

    Mirrors the shape of :class:`maxim.utils.http.HTTPError` exactly — same
    three access patterns (``status``, ``response``, ``fix_hint``) so Plan 3's
    router integration can bridge HTTP → Backend exceptions with a simple
    ``except/raise`` pair instead of string-matching on exception messages.

    The three access patterns:

    1. ``e.status`` — HTTP status code when the failure came from an HTTP
       response. ``None`` for transport-layer failures (DNS, connect).
    2. ``e.response`` — parsed response object attached by the raiser (usually
       Plan 3's router ``_try_provider`` bridge). Use ``e.response`` only; do
       NOT add a parallel ``raw_body`` attribute. Matches how
       ``utils/http.py::_classify_status`` attaches ``response`` to raised
       ``HTTPError`` subclasses.
    3. ``e.fix_hint`` — human-actionable repair string. Class attribute with
       optional per-instance override. Never user-controllable (prevents log
       injection via exception-body interpolation).

    Fix #8 (R2 review): the base ``__init__`` no longer accepts
    ``**kwargs`` with ``setattr`` fallback. The old shape silently
    swallowed typos like ``retry_after=2.5`` (missing ``_s``) and set
    an unused attribute while the correctly-named class default
    remained in place. Every subclass with extra fields now declares
    an explicit ``__init__`` with named parameters so typos are
    ``TypeError``\\s at call time, not silent hot-path bugs in Plan 3.
    Subclasses without extra fields (``BackendDown``, ``BackendAuthFailed``,
    ``BackendInferenceBroken``) inherit the base ``__init__`` directly.

    SHAPE-FROZEN at 1.0 (CC3). The exception hierarchy is a typed
    contract bridged by the router on a per-subclass basis (specific-
    before-general); a free-form ``**kwargs`` / ``extra`` would re-open
    the silent-typo class of bugs Fix #8 closed. New keyword-only
    parameters with defaults are non-breaking and may be added per
    subclass; adding a *new subclass* requires the matching
    ``LLMRouter._try_provider`` branch in specific-before-general
    order. The one exception is a build-time subclass that no provider
    raises (``LocalModelUnavailable``, raised while a router is being
    built, before any provider runs): it has no ``_try_provider``
    branch, and its docstring says so (#1396 bullet 2; ``AutRouterUnavailable``,
    #1228, is the second). Adding a
    *required* field post-1.0 is a major-version-bump change.
    """

    provider_key: str = ""
    fix_hint: str = ""

    def __init__(
        self,
        provider_key: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        detail: str = "",
    ) -> None:
        self.provider_key = provider_key
        self.status = status
        if fix_hint:
            self.fix_hint = fix_hint
        self.detail = detail  # what went wrong, beyond the class (a raiser's cause; never the fix hint, #1228)
        self.response: Any | None = None  # attached by the router on body-bearing errors
        super().__init__(f"{self.problem}: {self.fix_hint}")

    @property
    def problem(self) -> str:
        """The error without its fix hint: ``Class[provider_key]`` and the detail, if any. ``str(e)`` is this plus the
        fix hint; a renderer that prints the hint on its own line prints this, so the hint appears once (#1228)."""
        head = f"{type(self).__name__}[{self.provider_key}]"
        return f"{head} {self.detail}" if self.detail else head


class BackendOverloaded(BackendError):
    """Peer is at or near capacity (429, admission-control throttle)."""

    fix_hint = "Peer is at capacity. Try a different peer or wait."

    def __init__(
        self,
        provider_key: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        retry_after_s: float = 0.0,
        suggested_peer: str | None = None,
        queue_depth: int = 0,
    ) -> None:
        self.retry_after_s = retry_after_s
        self.suggested_peer = suggested_peer
        self.queue_depth = queue_depth
        super().__init__(provider_key, status=status, fix_hint=fix_hint)


class BackendDown(BackendError):
    """Peer is not responding — transport-layer failure (DNS, connect, reset)."""

    fix_hint = "Peer is not responding. Run `maxim peer --node <name> status`."


class BackendTimeout(BackendError):
    """Peer exceeded configured timeout without returning a response."""

    fix_hint = "Peer exceeded timeout. Check network or MAXIM_LANE_*_REMOTE_TIMEOUT_S."

    def __init__(
        self,
        provider_key: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        elapsed_s: float = 0.0,
    ) -> None:
        self.elapsed_s = elapsed_s
        super().__init__(provider_key, status=status, fix_hint=fix_hint)


class BackendAuthFailed(BackendError):
    """401/403 — the cluster key was rejected."""

    fix_hint = "Cluster key rejected. Verify mesh.yml::cluster_key matches peer config."


class BackendModelMissing(BackendError):
    """Peer is up but the requested model is not loaded."""

    fix_hint = "Run `maxim peer --node <name> install <model>`."

    def __init__(
        self,
        provider_key: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        requested_model: str = "",
    ) -> None:
        self.requested_model = requested_model
        super().__init__(provider_key, status=status, fix_hint=fix_hint)


class LocalModelUnavailable(BackendError, ConfigurationError):
    """An explicitly named local model is not on disk and was not downloaded, so the run refuses up front (#1396).

    Raised at router build time, never by a provider, so it has no ``LLMRouter._try_provider`` branch (the build-time
    exception :class:`BackendError` names): when the caller named the model (``build_primary_router(profile=)``,
    ``--llm``, ``--aut-model``, research's ``language_model``) and the consent gate
    (``models/download.py::ensure_available``) did not put its GGUF on disk. A run on some other model than the one
    asked for would be weak evidence, and a router on the missing file refuses every call. The CLI renders ``fix_hint``
    and exits 2 (``cli.py::_main_guarded``).

    Also a :class:`~maxim.exceptions.ConfigurationError` (owner decision 2026-11-14): ``maxim.run()``,
    ``maxim.create.router()`` and the other API entry points document ``ConfigurationError`` for a model they cannot
    serve, so an existing ``except ConfigurationError`` still catches it.

    ``profile`` is the model and ``cause`` why it is unusable (one of :attr:`CAUSES`); the fix hint is chosen by the
    cause from static text, and the profile is kept out of it (``fix_hint`` is never user-controllable).
    """

    NOT_DOWNLOADED = "not_downloaded"  # a registry model the gate did not download (declined, no grant, failed)
    NOT_IN_REGISTRY = "not_in_registry"  # a profile the download registry has no file for: placed by hand
    MODEL_PATH_MISSING = "model_path_missing"  # the router's own model_path is not where the registry file landed
    _FIX_HINTS = {
        NOT_DOWNLOADED: (
            "The model is not on disk and was not downloaded. Download it with `python -m maxim.models.download --llm "
            "<profile>`, or grant downloads with --auto-download or `maxim config set llm.auto_download true`."
        ),
        NOT_IN_REGISTRY: (
            "The model is not in the download registry, so it cannot be downloaded for you. Place its GGUF by hand, "
            "or register it with `maxim model add`."
        ),
        MODEL_PATH_MISSING: (
            "The router's model_path does not exist. Fix model_path in ~/.maxim/config/llm.json (or the quantization "
            "it is built from) to point at the model file."
        ),
    }
    CAUSES = tuple(_FIX_HINTS)
    fix_hint = _FIX_HINTS[NOT_DOWNLOADED]

    def __init__(self, profile: str, *, cause: str = NOT_DOWNLOADED, fix_hint: str = "") -> None:
        if cause not in self._FIX_HINTS:
            raise ValueError(f"unknown LocalModelUnavailable cause {cause!r}; expected one of {self.CAUSES}")
        self.profile = profile
        self.cause = cause
        super().__init__(profile, status=None, fix_hint=fix_hint or self._FIX_HINTS[cause])


class AutRouterUnavailable(BackendError, ConfigurationError):
    """``--aut-model`` named the AUT's own model and its router could not be built, so the run refuses (#1228, owner
    decision B 2026-11-21).

    Raised by ``simulation/orchestrator.py::_build_aut_router`` when the build returns no router or raises anything other
    than :class:`LocalModelUnavailable` (which propagates as itself). A build-time subclass, so no
    ``LLMRouter._try_provider`` branch (no provider raises it). A two-model run never silently becomes a one-model
    run: the AUT used to fall back to the narrator's router, and every "the AUT ran on X" statement then named the wrong
    model. The CLI renders ``fix_hint`` and exits 2 (``cli.py::_main_guarded``, the ``BackendError`` branch).
    ``profile`` is the AUT model the run asked for.
    """

    fix_hint = (
        "The AUT's model (--aut-model) could not be served. Check that the profile exists (`maxim --list-models`) and "
        "that its backend is reachable (`maxim doctor`), or run without --aut-model to put the AUT on the shared model."
    )

    def __init__(self, profile: str, *, reason: str = "") -> None:
        self.profile = profile
        self.reason = reason  # why the build failed; in str(e) through ``detail``, never in the static fix_hint
        super().__init__(profile, status=None, detail=f"({reason})" if reason else "")


class BackendInferenceBroken(BackendError):
    """Stage-2 probe failed: listener alive, chat endpoint broken.

    Raised when the liveness probe (``GET /v1/models``) succeeds but the
    readiness probe (micro-completion) fails. Router backs off for
    :data:`INFERENCE_BROKEN_BACKOFF_S` seconds before retrying.
    """

    fix_hint = "Model loading, llama-cpp crashed, or chat template broken. Check peer logs."


class BackendContextOverflow(BackendError):
    """The REQUEST overflowed the model's context window; the provider is healthy (#1369).

    Raised from a 400/413 whose body says so: the leader proxy's admission gate, llama-cpp-python, vLLM and the
    llama.cpp server each have a shape (``maxim_peer_backend.py::_context_overflow_counts``), and from a mid-stream
    error chunk of one of those shapes. The in-process transformers backend raises it itself, with no status (#2106).
    The router gives it no cooldown, because the next, smaller prompt should
    still reach this provider. ``requested_tokens`` (prompt plus completion, or the prompt alone when the server
    reports only that) and ``context_window`` are ``None`` when the body did not carry them.
    """

    fix_hint = (
        "The prompt exceeds the model's context window. Shrink the prompt or max_tokens, or raise llm.n_ctx; "
        "`maxim doctor`'s context-window check reports the n_ctx a running server uses."
    )

    def __init__(
        self,
        provider_key: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        requested_tokens: int | None = None,
        context_window: int | None = None,
    ) -> None:
        self.requested_tokens = requested_tokens
        self.context_window = context_window
        super().__init__(provider_key, status=status, fix_hint=fix_hint)


RESOLVED_KEY_MARKER = "api_key_resolved"


def profile_field(cfg: Any, provider_key: str, name: str) -> str:
    """A top-level LLMConfig field (the active profile's ``base_url``, ``api_key_env`` or ``api_key``), for the
    profile's own provider only; ``""`` for an explicit provider entry.

    On the default path the router synthesizes the profile's provider and the backend's ``cfg.providers`` has no
    entry for it, so the profile's endpoint and key are that provider's. An explicit provider entry (llm.json, or one a
    lane builder made) uses only its own fields: inheriting the profile's would send that provider's prompt or key to
    another provider's endpoint, or another provider's key to its own (owner decision 2026-12-03). The lane builders
    that make the profile's provider explicit copy these fields onto it (``lane_backends._profile_provider_entry``)."""
    providers = getattr(cfg, "providers", None) or {}
    if provider_key in providers:
        return ""
    return str(getattr(cfg, name, "") or "")


def resolved_entry_key(entry: Any) -> str | None:
    """The key a provider entry carries already resolved, or None (#1371).

    A lane or placement entry built by ``runtime/lane_backends.py`` (``_build_remote_backend``,
    ``_placement_entry_to_provider`` for PEER and url-CLOUD) carries the key it resolved at the build, where an
    operator's ``MAXIM_LANE_<TIER>_REMOTE_API_KEY`` already beat config, and marks it ``api_key_resolved: True``. Every
    backend sends that key and consults no env var for it. Any other entry (a cloud profile, a hand-written llm.json
    provider) keeps its backend's env-first rule (CLI > env > config): the marker, never the absence of an
    ``api_key_env``, is what says "already resolved", so an entry that gains an ``api_key_env`` later cannot silently
    flip back."""
    if not isinstance(entry, dict) or entry.get(RESOLVED_KEY_MARKER) is not True:
        return None
    key = entry.get("api_key")
    return str(key).strip() if key else None


@dataclass
class ProviderState:
    """Tracks provider health and backoff state."""

    backoff_until: float = 0.0
    consecutive_errors: int = 0
    last_error: str = ""
    last_success: float = 0.0


# ─────────────────────────── Plan 2 R2b request context ───────────────────────────
# Moved verbatim from ``agents/llm_worker.py`` (B2, #1352): the router reads it on every call, and from here it
# loads no ``agents`` module (``agents.llm_worker`` re-exports the name).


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
