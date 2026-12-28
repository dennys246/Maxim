"""Unified HTTP client for Maxim (Plan 1 R1).

Replaces 11 scattered urllib call sites with a single registry-backed module.
Key properties:

- **Registry pattern**: endpoints register once with headers, auth, timeouts,
  connection pool limits. Call sites reference them by name. The Cloudflare
  User-Agent incident (commit 8b52cbd on 2026-04-12) becomes structurally
  impossible because User-Agent is set once at registration.

- **Typed error taxonomy**: every HTTP failure raises a specific subclass of
  :class:`HTTPError` with a ``fix_hint``. No more string-matching on
  exception messages.

- **Multi-agent context propagation**: :class:`RequestContext` is set via
  :data:`contextvars.ContextVar` at the request boundary and automatically
  flows into ``X-Maxim-*`` headers on every outbound call to *internal*
  endpoints. External endpoints (user tools, HuggingFace downloads) do not
  leak request IDs.

- **Dual-format logging**: human-readable stdout is unchanged. When
  ``MAXIM_LOG_FILE`` is set, a JSONL file handler backed by
  :class:`maxim.utils.structured_logging.StructuredFormatter` captures
  structured events. Wired via :func:`maxim.utils.logging.configure_logging`.

- **httpx backend**: already a transitive dep via the openai SDK. Offers
  better error taxonomy, native connection pooling, and streaming support
  than raw urllib.

This module is load-bearing for Plans 2, 3, and 4. Do not add
``urllib.request`` call sites in ``src/maxim/`` — the CI grep enforces this.
"""

from __future__ import annotations

import json as _json
import logging
import math
import socket
import sys
import os
import threading
import time
import zlib
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import httpcore
import httpx

from maxim import _offline
from maxim.utils.call_identity import UNATTRIBUTED_AGENT_ID, CallRole  # noqa: F401  (re-exported for readers)
from maxim.utils.cancellation import current_cancel_event
from maxim.utils.net import AddressPolicy
from maxim.utils.net import is_loopback_host
from maxim.utils.net import is_public_address as _is_public_address
from maxim.utils.net import redact_urls, url_origin, url_scrubbed
from maxim.utils.structured_logging import log_structured

logger = logging.getLogger(__name__)

# ─────────────────────────── Named constants ────────────────────────────

MAX_HEADER_VALUE_LEN = 256
"""Upper bound on sanitized header values. Prevents log injection + DoS
via absurdly long headers from user-controlled content."""

DEFAULT_POOL_PER_ENDPOINT = 10
"""Per-endpoint connection pool ceiling. Concurrent-dispatch ceiling across
a node = N peers × DEFAULT_POOL_PER_ENDPOINT. Metric
``http_pool_exhausted_total`` fires when a call waits for a pool slot."""

PROTOCOL_VERSION = "1"
"""Wire protocol version for ``X-Maxim-Protocol-Version`` header. Bump when
the X-Maxim-* header contract changes in a breaking way."""

DEFAULT_USER_AGENT = "maxim-peer/1.0"
"""Default User-Agent for outbound calls. Set once at endpoint registration.
The 2026-04-12 Cloudflare Bot Fight Mode incident was caused by missing
this header in one call site."""


# ─────────────────────────── Typed exceptions ───────────────────────────


class HTTPError(Exception):
    """Base class for all HTTP failures raised by this module.

    Every subclass sets a ``fix_hint`` with actionable guidance. Catching
    ``HTTPError`` broadly is fine; catching bare ``Exception`` is not.

    SHAPE-FROZEN at 1.0 (CC3). The exception hierarchy mirrors
    :class:`maxim.models.language.types.BackendError`. New keyword-only
    parameters with defaults may be added per subclass (additive,
    non-breaking); adding a *new subclass* requires the matching
    ``_classify_status`` branch in specific-before-general order. Do
    NOT add a free-form ``**kwargs`` / ``extra`` — the typed shape is
    what lets callers branch on subclasses instead of string-matching
    exception messages. Adding a *required* field post-1.0 is a
    major-version-bump change.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        message: str = "",
    ) -> None:
        self.endpoint = endpoint
        self.status = status
        self.fix_hint = fix_hint
        self.response: Response | None = None
        super().__init__(message or f"{type(self).__name__}[{endpoint}]: {fix_hint}")


class HTTPTimeout(HTTPError):
    """Connect or read timeout exceeded the configured TimeoutPolicy.

    ``phase`` (#1609, an additive keyword-only field): ``"connect"`` or ``"read"`` when httpx said which phase's
    timeout fired, else ``None`` (a write, the pool, the whole-request deadline or a cancel). A read timeout means the
    server accepted the connection: the leader proxy's keyless readiness probe counts that as up.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        status: int | None = None,
        fix_hint: str = "",
        message: str = "",
        phase: str | None = None,
    ) -> None:
        super().__init__(endpoint, status=status, fix_hint=fix_hint, message=message)
        self.phase = phase


class HTTPConnectionError(HTTPError):
    """Low-level connection failure (DNS, TCP reset, pool exhaustion, TLS)."""


class HTTPAuthError(HTTPError):
    """401 or 403 — the server rejected our credentials."""


class HTTPServerError(HTTPError):
    """5xx — the server had an internal error."""


class HTTPClientError(HTTPError):
    """4xx (non-auth, non-rate-limit) — malformed request or header sanitation failure."""


class HTTPRateLimited(HTTPError):
    """429 — server is rate-limiting. Carries ``retry_after_s`` + optional
    ``suggested_peer`` hint (for the deferred multi-peer dispatch plan)."""

    def __init__(
        self,
        endpoint: str,
        *,
        status: int | None = 429,
        retry_after_s: float = 0.0,
        suggested_peer: str | None = None,
        fix_hint: str = "",
    ) -> None:
        self.retry_after_s = retry_after_s
        self.suggested_peer = suggested_peer
        super().__init__(endpoint, status=status, fix_hint=fix_hint)


# ─────────────────────────── Config dataclasses ─────────────────────────


@dataclass(frozen=True)
class TimeoutPolicy:
    """Layered timeouts — named fields, no single ``timeout`` kwarg.

    ``connect_s`` bounds the TCP handshake; the DNS lookup before it is not
    timed (neither httpcore's nor the address-policy backend's
    ``getaddrinfo``). ``read_s`` bounds each socket read and each write
    (httpx's ``read`` and ``write``), not the whole body. ``pool_s`` bounds
    only the wait for a pooled connection (httpx's ``pool``); it is NOT a
    whole-request deadline, and nothing in httpx is (#1706). It was named
    ``total_s`` until #1715, which read as a whole-request bound. A request can
    take a lookup, a connect and several reads, each up to its own bound. A
    caller that needs a hard bound on a response's age times the call itself
    and refuses a late result; ``fetch_url(deadline_s=)`` does that for a
    whole request (#1715). Use the provided factory helpers for common
    cases.

    Runtime-only: never persisted and never sent, so CC3 does not apply.
    """

    connect_s: float = 3.0
    read_s: float = 30.0
    pool_s: float = 60.0

    def to_httpx(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_s,
            read=self.read_s,
            write=self.read_s,
            pool=self.pool_s,
        )

    @classmethod
    def fast(cls) -> TimeoutPolicy:
        """Short budget — use for probes + health checks."""
        return cls(connect_s=1.0, read_s=2.0, pool_s=5.0)

    @classmethod
    def long(cls) -> TimeoutPolicy:
        """Extended budget — use for inference + large downloads."""
        return cls(connect_s=5.0, read_s=120.0, pool_s=600.0)


@dataclass(frozen=True)
class HTTPEndpoint:
    """A named HTTP endpoint registered once, referenced many times.

    ``internal=True`` endpoints receive ``X-Maxim-*`` header propagation.
    ``internal=False`` endpoints (user tools, third-party downloads) do not
    — this prevents leaking request IDs / agent IDs to external services.
    """

    name: str
    base_url: str | None
    default_headers: Mapping[str, str] = field(default_factory=dict)
    auth_provider: Callable[[], str | None] | None = None
    timeouts: TimeoutPolicy = field(default_factory=TimeoutPolicy)
    max_pool_connections: int = DEFAULT_POOL_PER_ENDPOINT
    # Default False — data-sovereignty safe-by-default.
    # Only flip to True for endpoints under our own cluster control
    # (the leader, peer-to-peer tunnels). Never for third-party APIs
    # like HuggingFace or web search. Propagates X-Maxim-* headers.
    internal: bool = False
    # Which addresses this endpoint may dial, checked at CONNECT time on the address actually dialled
    # (#824, #921): "public" (globally routable only), "private" (LAN/loopback only -- a cleartext
    # ``http://`` backend), or "any". See ``utils/net.py::AddressPolicy``.
    address_policy: AddressPolicy = "any"
    # True = never route through an env proxy, so the check always holds (the MODEL-chosen fetch, #824). On an
    # "any" endpoint, which has no check, it still means no env proxy (#1782); the env CA (SSL_CERT_FILE /
    # SSL_CERT_DIR) is still honoured on every endpoint. False = an env proxy that applies to the URL wins, with
    # one warning: the proxy dials, so the check cannot apply (owner decision 2026-09-28, #921), and NO_PROXY
    # hosts are dialled directly (D16). Strict needs no NO_PROXY.
    strict_address_check: bool = False

    # Runtime-only registry entry, never persisted or sent: CC3 does not apply.
    def __post_init__(self) -> None:
        if self.address_policy not in ("any", "public", "private"):
            raise ValueError(f"HTTPEndpoint {self.name!r}: unknown address_policy {self.address_policy!r}")

    @property
    def public_only(self) -> bool:
        return self.address_policy == "public"


# ─────────────────────────── RequestContext ─────────────────────────────


@dataclass(frozen=True)
class RequestContext:
    """Multi-agent routing + observability bundle.

    Bound at the request boundary via :func:`context_scope` (``set_context`` for the few allowlisted writers) and
    read automatically by :func:`_build_headers`. Callers don't thread it through function signatures.

    Identity (#1227): ``agent_id`` is WHO, bound only by a run or thread boundary. ``role`` is WHOSE COGNITION,
    filled only by the router's per-dispatch claim (``utils/call_identity.py::claim_call_role``, from a
    component's ``role_scope``), never by a boundary. ``component`` is which code path; a request dict's legacy
    ``"agent"`` / ``"agent_id"`` keys feed it and can never set ``agent_id`` or ``role``
    (``models.language.types._normalize_request_context``).

    SHAPE-FROZEN at 1.0 (CC3): no ``extra`` escape hatch, because a dict a request could write into would be a new
    channel for identity, which is the defect #1227 closes. A new field comes by PR.
    """

    request_id: str
    agent_id: str | None = None
    session_id: str | None = None
    lane: str | None = None
    parent_request_id: str | None = None
    role: str | None = None
    component: str | None = None

    def __post_init__(self) -> None:
        if self.role is not None and self.role not in _CALL_ROLE_VALUES:
            raise ValueError(f"RequestContext: unknown role {self.role!r} (one of {sorted(_CALL_ROLE_VALUES)})")


_CALL_ROLE_VALUES = frozenset(r.value for r in CallRole)


_current_context: ContextVar[RequestContext | None] = ContextVar(
    "maxim_request_context",
    default=None,
)


def generate_request_id() -> str:
    """Re-exports :func:`maxim.models.language.mesh_trace.generate_request_id`.

    Lazy import to avoid a circular dependency at module init.
    """
    from maxim.models.language.mesh_trace import generate_request_id as _gen

    return _gen()


def new_request_context(
    *,
    request_id: str | None = None,
    agent_id: str | None = None,
    session_id: str | None = None,
    lane: str | None = None,
    parent_request_id: str | None = None,
) -> RequestContext:
    """Build a RequestContext, auto-generating request_id if absent."""
    return RequestContext(
        request_id=request_id or generate_request_id(),
        agent_id=agent_id,
        session_id=session_id,
        lane=lane,
        parent_request_id=parent_request_id,
    )


def set_context(ctx: RequestContext | None) -> Any:
    """Bind a context for the current async/sync scope. Returns the token
    produced by :meth:`contextvars.ContextVar.set` so callers can restore.

    Accepts ``None`` so callers can explicitly scrub the binding — used
    by the pytest autouse fixture in ``tests/conftest.py`` that isolates
    the RequestContext between tests. The underlying ContextVar has
    ``default=None`` so this is always safe.
    """
    return _current_context.set(ctx)


def reset_context(token: Any) -> None:
    _current_context.reset(token)


def current_context() -> RequestContext | None:
    return _current_context.get()


class _ContextScope:
    """Context manager that binds and restores a RequestContext."""

    def __init__(self, ctx: RequestContext) -> None:
        self._ctx = ctx
        self._token: Any = None

    def __enter__(self) -> RequestContext:
        self._token = set_context(self._ctx)
        return self._ctx

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._token is not None:
            reset_context(self._token)


def context_scope(ctx: RequestContext) -> _ContextScope:
    """Usage: ``with http.context_scope(ctx): http.get(...)``."""
    return _ContextScope(ctx)


# ─────────────────────────── Metrics ────────────────────────────────────


class HttpMetrics:
    """HTTP client metrics — sibling to ``lane_metrics.MetricsRegistry``.

    Endpoint-scoped (not lane-scoped), thread-safe, in-memory only. Snapshot
    via :func:`metrics_snapshot` for doctor / admin API consumption.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests_total: dict[tuple[str, str], int] = {}
        self._latencies_ms: dict[str, list[float]] = {}
        self._pool_exhausted_total: dict[str, int] = {}
        self._header_rejected_total: dict[str, int] = {}
        self._startup_phases: dict[str, float] = {}

    def record_request(self, endpoint: str, status: int | str, latency_ms: float) -> None:
        with self._lock:
            key = (endpoint, str(status))
            self._requests_total[key] = self._requests_total.get(key, 0) + 1
            bucket = self._latencies_ms.setdefault(endpoint, [])
            bucket.append(latency_ms)
            if len(bucket) > 200:
                del bucket[: len(bucket) - 200]

    def record_header_rejected(self, field_name: str) -> None:
        with self._lock:
            self._header_rejected_total[field_name] = self._header_rejected_total.get(field_name, 0) + 1

    def record_pool_exhausted(self, endpoint: str) -> None:
        with self._lock:
            self._pool_exhausted_total[endpoint] = self._pool_exhausted_total.get(endpoint, 0) + 1

    def record_startup_phase(self, phase: str, duration_ms: float) -> None:
        with self._lock:
            self._startup_phases[phase] = duration_ms

    def snapshot(self) -> dict[str, Any]:
        with self._lock:

            def pct(vals: list[float], p: float) -> float:
                if not vals:
                    return 0.0
                s = sorted(vals)
                idx = min(len(s) - 1, int(len(s) * p))
                return round(s[idx], 1)

            latency = {
                ep: {
                    "count": len(vals),
                    "p50_ms": pct(vals, 0.5),
                    "p99_ms": pct(vals, 0.99),
                }
                for ep, vals in self._latencies_ms.items()
            }
            return {
                "requests_total": {f"{ep}/{st}": c for (ep, st), c in self._requests_total.items()},
                "latency": latency,
                "pool_exhausted_total": dict(self._pool_exhausted_total),
                "header_rejected_total": dict(self._header_rejected_total),
                "startup_phases": dict(self._startup_phases),
            }


_metrics = HttpMetrics()


def metrics_snapshot() -> dict[str, Any]:
    """Public snapshot of HTTP metrics — consumed by doctor + admin API."""
    return _metrics.snapshot()


def record_startup_phase(phase: str, duration_ms: float) -> None:
    """Record a named startup phase duration. Emitted as a structured event
    so ``jq 'select(.e=="startup_phase")'`` on the JSONL log reveals
    where cold-start time is spent."""
    _metrics.record_startup_phase(phase, duration_ms)
    log_structured(
        logger,
        logging.INFO,
        event="startup_phase",
        data={"phase": phase, "duration_ms": round(duration_ms, 1)},
    )


# ─────────────────────────── Header sanitization ────────────────────────


def _sanitize_header_value(value: Any, field_name: str = "") -> str:
    """Reject headers that could enable log injection or HTTP smuggling.

    Rejects: CR/LF, control characters, non-ASCII bytes, values exceeding
    :data:`MAX_HEADER_VALUE_LEN`. Raises :class:`HTTPClientError` with a
    ``fix_hint`` pointing at the offending field.
    """
    if value is None:
        _metrics.record_header_rejected(field_name or "unknown")
        raise HTTPClientError(
            field_name or "<header>",
            fix_hint=f"Header '{field_name}' is None",
        )
    if not isinstance(value, str):
        value = str(value)
    if len(value) > MAX_HEADER_VALUE_LEN:
        _metrics.record_header_rejected(field_name or "unknown")
        raise HTTPClientError(
            field_name or "<header>",
            fix_hint=(f"Header '{field_name}' too long: {len(value)} > {MAX_HEADER_VALUE_LEN}"),
        )
    for ch in value:
        o = ord(ch)
        if ch in ("\r", "\n"):
            _metrics.record_header_rejected(field_name or "unknown")
            raise HTTPClientError(
                field_name or "<header>",
                fix_hint=f"Header '{field_name}' contains CR/LF (log injection risk)",
            )
        if o < 0x20 or o == 0x7F:
            _metrics.record_header_rejected(field_name or "unknown")
            raise HTTPClientError(
                field_name or "<header>",
                fix_hint=f"Header '{field_name}' contains control character (0x{o:02x})",
            )
        if o > 0x7E:
            _metrics.record_header_rejected(field_name or "unknown")
            raise HTTPClientError(
                field_name or "<header>",
                fix_hint=f"Header '{field_name}' contains non-ASCII byte",
            )
    return value


# ─────────────────────────── Registry ───────────────────────────────────


class _EndpointRegistry:
    """Thread-safe store of registered endpoints + their httpx clients."""

    def __init__(self) -> None:
        self._endpoints: dict[str, HTTPEndpoint] = {}
        self._clients: dict[str, httpx.Client] = {}
        self._lock = threading.RLock()

    def register(self, endpoint: HTTPEndpoint) -> None:
        with self._lock:
            old = self._clients.pop(endpoint.name, None)
            if old is not None:
                try:
                    old.close()
                except Exception:  # pragma: no cover — best effort
                    pass
            self._endpoints[endpoint.name] = endpoint

    def get(self, name: str) -> HTTPEndpoint:
        with self._lock:
            ep = self._endpoints.get(name)
            if ep is None:
                raise KeyError(f"HTTP endpoint '{name}' not registered — call http.register_endpoint() first")
            return ep

    def get_client(self, name: str) -> httpx.Client:
        with self._lock:
            if name not in self._clients:
                ep = self._endpoints.get(name)
                if ep is None:
                    raise KeyError(f"HTTP endpoint '{name}' not registered")
                limits = httpx.Limits(
                    max_connections=ep.max_pool_connections,
                    max_keepalive_connections=ep.max_pool_connections,
                )
                backend = _policy_backend(ep.address_policy)
                if backend is None and (_offline.is_offline() or ep.strict_address_check):
                    # offline: no env proxy (#1315 §6 layer 2); strict: none either (#1782)
                    self._clients[name] = _proxyless_client(
                        limits=limits, timeout=ep.timeouts.to_httpx(), base_url=ep.base_url or ""
                    )
                elif backend is None:
                    self._clients[name] = _Client(
                        base_url=ep.base_url or "",
                        timeout=ep.timeouts.to_httpx(),
                        limits=limits,
                        trust_env=True,
                        event_hooks=_OFFLINE_EVENT_HOOKS,
                    )
                else:
                    # every DIRECT dial is address-checked; a proxy (unless strict) carries its URLs
                    self._clients[name] = _checked_client(
                        backend,
                        limits=limits,
                        timeout=ep.timeouts.to_httpx(),
                        base_url=ep.base_url or "",
                        strict=ep.strict_address_check,
                    )
                # Every client takes the deadline backend on every transport, proxy mounts included: fetch_url's
                # whole-request deadline (#1715, only its _DEADLINE_ENDPOINTS set one) and an abandoned call's read
                # (#1902: a leader behind an https:// tunnel is policy "any", a plain client, and its non-streamed
                # reply was the read the stop could not end). Without either the streams pass through. A plain client
                # keeps httpx's own trust_env handling (proxies, SSL_CERT_FILE, netrc); only its transports' network
                # backend is swapped.
                _install_deadline_backend(self._clients[name])
            return self._clients[name]

    def a_client_proxies(self, url: httpx.URL) -> bool:
        """Whether a client already built for an endpoint on ``url``'s origin sends ``url`` through a proxy. It asks
        the client's own routing: a client keeps the proxies it was built with, whatever the settings say now."""

        def origin(u: httpx.URL) -> tuple[str, str, int | None]:
            return u.scheme, u.host, u.port

        with self._lock:
            return any(
                client._transport_for_url(url) is not client._transport  # noqa: SLF001
                for name, client in self._clients.items()
                if origin(httpx.URL(self._endpoints[name].base_url or "")) == origin(url)
            )

    def close_all(self) -> None:
        with self._lock:
            for client in self._clients.values():
                try:
                    client.close()
                except Exception:  # pragma: no cover
                    pass
            self._clients.clear()

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._endpoints.keys())

    def unregister(self, name: str) -> None:
        with self._lock:
            self._endpoints.pop(name, None)
            client = self._clients.pop(name, None)
        if client is not None:
            client.close()


_registry = _EndpointRegistry()


def register_endpoint(endpoint: HTTPEndpoint) -> None:
    """Register an endpoint. Idempotent — later calls replace earlier ones."""
    _registry.register(endpoint)


def get_endpoint(name: str) -> HTTPEndpoint:
    return _registry.get(name)


def unregister_endpoint(name: str) -> None:
    """Remove an endpoint and close its pooled client, for a short-lived owner (a script or a test) that registered
    a uniquely named endpoint. Unknown names are ignored."""
    _registry.unregister(name)


def is_registered(name: str) -> bool:
    try:
        _registry.get(name)
        return True
    except KeyError:
        return False


def close_all() -> None:
    """Close every registered client. Called from process shutdown hooks, and by the offline latch when it goes
    up (registered below through ``maxim._offline.on_engage``), so a keep-alive connection pooled before the latch
    cannot keep sending: ``send``/``sendall`` raise no audit event (#1315 §1A.1, ``engage()`` step 3)."""
    _registry.close_all()


_offline.on_engage(close_all)


def _refuse_offline_request(request: httpx.Request) -> None:
    """Every client's per-request check (an httpx ``request`` event hook, so every redirect hop is checked too):
    under the offline latch a request is refused, typed and booked, before any connection (#1315 §6 layer 2)."""
    if _offline.is_offline():
        _offline.refuse("utils.http request", _loggable_url(str(request.url)))


_OFFLINE_EVENT_HOOKS: dict[str, list[Callable[..., Any]]] = {"request": [_refuse_offline_request]}


# ─────────────────────────── Public-only connections (#824) ─────────────


# IPv6 forms that carry an IPv4 address in their low 32 bits, which is what they dial: NAT64
# (RFC 6052), IPv4-translated (RFC 2765) and the deprecated IPv4-compatible range.
class AddressRefused(httpcore.ConnectError):
    """A connection whose host resolved to an address its endpoint's policy refuses (#824, #921)."""


class NonPublicAddressRefused(AddressRefused):
    """A public-only connection whose host resolved to a non-global address."""


class PublicAddressRefused(AddressRefused):
    """A private-only (cleartext LAN) connection whose host resolved to a public address (#921)."""


class OffOriginRefused(AddressRefused):
    """A request, a redirect hop included, that would leave the server an SDK client was built for."""


def address_refusal(exc: BaseException) -> str | None:
    """The :class:`AddressRefused` message inside an SDK error's cause chain, if any: the SDKs report a refused
    request as a bare "Connection error."."""
    cur: BaseException | None = exc
    for _ in range(8):
        if cur is None:
            return None
        if isinstance(cur, AddressRefused):
            return str(cur)
        cur = cur.__cause__ or cur.__context__
    return None


# ─────────────────────────── Whole-request deadline (#1715) ─────────────
#
# httpx times the pool wait, the connect and each socket read and write, never the whole request, so a server that
# drips its body or headers (or streams `100 Continue` forever) can hold a call indefinitely. ``fetch_url(deadline_s=)``
# sets an absolute monotonic instant here; every stream an endpoint client opens clamps each read, write, TLS handshake
# and connect to what remains of it. Every endpoint client and every address-checked client is wrapped (the
# address-checking backends subclass the deadline backend; the rest take it in ``get_client``, #1902), but only
# fetch_url (``_DEADLINE_ENDPOINTS``) sets the deadline. With none set the wrapper passes through.
# Design and its three adversarial passes: docs/plans/http_deadline_1715.md.

_REQUEST_DEADLINE: ContextVar[float | None] = ContextVar("maxim_http_request_deadline", default=None)


class _DeadlineExceeded:
    """Marks an httpcore timeout raised because the whole-request deadline ran out (not a phase timeout).

    httpx re-raises httpcore errors as its own classes and keeps the original only as ``__cause__``, which is
    where ``_classify_httpx_error`` looks for this marker."""


class _DeadlineReadExceeded(_DeadlineExceeded, httpcore.ReadTimeout):
    pass


class _DeadlineWriteExceeded(_DeadlineExceeded, httpcore.WriteTimeout):
    pass


class _DeadlineConnectExceeded(_DeadlineExceeded, httpcore.ConnectTimeout):
    pass


class _DeadlinePoolExceeded(_DeadlineExceeded, httpcore.PoolTimeout):
    pass


_DEADLINE_FIX_HINT = "The whole request passed its deadline: the server was too slow to answer in time"


def _deadline_remaining() -> float | None:
    deadline = _REQUEST_DEADLINE.get()
    return None if deadline is None else deadline - time.monotonic()


def _clamped(timeout: float | None, exceeded: type[Exception]) -> float | None:
    """``timeout`` cut to the remaining deadline; raises ``exceeded`` when none remains; unchanged without one."""
    remaining = _deadline_remaining()
    if remaining is None:
        return timeout
    if remaining <= 0:
        raise exceeded("the whole request passed its deadline")
    return remaining if timeout is None else min(timeout, remaining)


def _spent() -> bool:
    remaining = _deadline_remaining()
    return remaining is not None and remaining <= 0.001


# ─────────────────────────── Abandoned calls (#1902) ────────────────────
#
# A caller that abandons a call sets the cancel event it bound (``utils/cancellation.py``: ``LLMWorker`` binds one for
# every call, the router for every call it may abandon at a stop). Its backend checks the event only BETWEEN steps, so
# a call blocked in one long socket read (a leader still generating a non-streamed reply) kept its thread, its
# connection and the router's ``_inference_lock`` until the reply came, past a bounded stop. Under a bound cancel event
# a read therefore waits in slices of ``_CANCEL_POLL_S`` and raises ``_CancelledRead`` once the event is set: the call
# unwinds, and httpx closes the connection, so the leader sees the client leave. Without one, a read is unchanged.
# Writes are NOT sliced: httpcore's sync ``write`` loses the bytes it already sent when a timeout lands mid-buffer, so
# a retried slice would corrupt the request. A request body is small, so a blocked write is the documented residual.

_CANCEL_POLL_S = 0.25


class _CallCancelled:
    """Marks an httpcore timeout raised because the call's caller abandoned it (its cancel event was set, #1902), not
    because a phase timeout or the whole-request deadline ran out. ``_classify_httpx_error`` reads it as the cause."""


class _CancelledRead(_CallCancelled, httpcore.ReadTimeout):
    pass


class _CancelledWrite(_CallCancelled, httpcore.WriteTimeout):
    pass


class _CancelledConnect(_CallCancelled, httpcore.ConnectTimeout):
    pass


def _refuse_if_cancelled(cancelled: type[Exception]) -> None:
    """Raise ``cancelled`` when the bound cancel event is already set: an abandoned call dials nothing and sends no
    byte, whoever retries it (an SDK's own retry loop re-sent the whole POST after each cancelled read, #1902 review)."""
    event = current_cancel_event()
    if event is not None and event.is_set():
        raise cancelled("the call was abandoned by its caller")


_CANCELLED_FIX_HINT = "The call was abandoned by its caller (a stop or its own timeout) while it waited for the reply"


def _read_unless_cancelled(read: Callable[[float | None], bytes], timeout: float | None) -> bytes:
    """``read(timeout)``, unless a cancel event is bound: then in slices of at most ``_CANCEL_POLL_S`` that together
    keep ``timeout``, raising ``_CancelledRead`` once the event is set. A slice that times out lost nothing: a socket
    ``recv`` either returns bytes or raises, and an SSL socket keeps the partial record it buffered."""
    event = current_cancel_event()
    if event is None:
        return read(timeout)
    end = None if timeout is None else time.monotonic() + timeout
    while True:
        if event.is_set():
            raise _CancelledRead("the call was abandoned by its caller")
        left = None if end is None else end - time.monotonic()
        if left is not None and left <= 0:  # never a zero socket timeout: that is non-blocking mode, a ReadError
            raise httpcore.ReadTimeout("timed out")
        last = left is not None and left <= _CANCEL_POLL_S
        try:
            return read(left if last else _CANCEL_POLL_S)
        except httpcore.ReadTimeout:
            if last:
                raise  # the read's own timeout ran out: the caller's timeout, unchanged


class _DeadlineStream(httpcore.NetworkStream):
    """A network stream whose every read, write and TLS handshake is bounded by the request's deadline, and whose reads
    end when the caller abandons the call (#1902)."""

    def __init__(self, inner: httpcore.NetworkStream) -> None:
        self._inner = inner

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        try:
            bounded = _clamped(timeout, _DeadlineReadExceeded)
            return _read_unless_cancelled(lambda t: self._inner.read(max_bytes, t), bounded)
        except httpcore.ReadTimeout as e:
            if _spent() and not isinstance(e, (_DeadlineExceeded, _CallCancelled)):
                raise _DeadlineReadExceeded("the whole request passed its deadline") from e
            raise

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        _refuse_if_cancelled(_CancelledWrite)  # checked before a write, never inside one (see the block above)
        try:
            self._inner.write(buffer, _clamped(timeout, _DeadlineWriteExceeded))
        except httpcore.WriteTimeout as e:
            if _spent() and not isinstance(e, _DeadlineExceeded):
                raise _DeadlineWriteExceeded("the whole request passed its deadline") from e
            raise

    def start_tls(self, ssl_context: Any, server_hostname: str | None = None, timeout: float | None = None) -> Any:
        # An https:// proxy's TLS-in-TLS stream loops raw recvs inside one call: the documented residual.
        try:
            inner = self._inner.start_tls(ssl_context, server_hostname, _clamped(timeout, _DeadlineConnectExceeded))
        except httpcore.ConnectTimeout as e:
            if _spent() and not isinstance(e, _DeadlineExceeded):
                raise _DeadlineConnectExceeded("the whole request passed its deadline") from e
            raise
        return _DeadlineStream(inner)

    def close(self) -> None:
        self._inner.close()

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _DeadlineBackend(httpcore.SyncBackend):
    """The sync backend, with every connection's streams bounded by the request's deadline (a pass-through without
    one). The unrestricted clients and every proxy transport use it directly; the address-checking backends
    subclass it, so each checked dial is clamped and wrapped too."""

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        _refuse_if_cancelled(_CancelledConnect)  # an abandoned call opens no connection (#1902)
        bounded = _clamped(timeout, _DeadlineConnectExceeded)
        try:
            stream = super().connect_tcp(host, port, bounded, local_address, socket_options)
        except httpcore.ConnectTimeout as e:
            if _spent() and not isinstance(e, _DeadlineExceeded):
                raise _DeadlineConnectExceeded("the whole request passed its deadline") from e
            raise
        return _DeadlineStream(stream)


def _install_deadline_backend(client: httpx.Client) -> httpx.Client:
    """Give ``client``'s default transport and every proxy mount the deadline backend. A ``None`` mount is a
    NO_PROXY pattern, which uses the default transport."""
    for transport in (client._transport, *client._mounts.values()):  # noqa: SLF001
        if transport is None:
            continue
        pool = transport._pool  # noqa: SLF001 - as _checked_transport
        if not isinstance(pool._network_backend, _DeadlineBackend):  # noqa: SLF001
            pool._network_backend = _DeadlineBackend()  # noqa: SLF001
    return client


class _AddressCheckingBackend(_DeadlineBackend):
    """Resolve the host ONCE, at connect time, refuse unless EVERY address passes the policy, and
    dial the address that was checked.

    A check that resolves and a connect that resolves again can disagree: a rebinding host answers
    one class to the check and another to the connect (#824). Here the check and the dial share one
    resolution, uncached. TLS SNI and the Host header come from the URL, not from this address, so
    they are unchanged. A redirect is a new connection, so every hop is checked."""

    refused: type[AddressRefused] = AddressRefused
    refused_class = "an address this endpoint's policy refuses"

    def accepts(self, address: str) -> bool:  # pragma: no cover - overridden
        raise NotImplementedError

    def admit(self, host: str, addresses: list[str]) -> None:
        """Raise unless this resolution may be dialled."""
        if not addresses or not all(self.accepts(a) for a in addresses):
            raise self.refused(f"refused: {host!r} resolves to {self.refused_class}")

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):  # type: ignore[no-untyped-def]
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise httpcore.ConnectError(f"could not resolve {host!r}: {exc}") from exc
        addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
        self.admit(host, addresses)
        # Every address is vetted, so try each in turn, as the stock backend's create_connection does
        # (a dual-stack answer with no IPv6 route -- an immediate ConnectError -- still reaches IPv4).
        # A connect TIMEOUT is not retried per address: it propagates, so one fetch waits at most one
        # connect timeout.
        last: Exception | None = None
        for address in addresses:
            try:
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                last = exc
        assert last is not None
        raise last


class _PublicOnlyBackend(_AddressCheckingBackend):
    """Globally-routable addresses only (#824): model-chosen fetches, and downloads that start public."""

    refused = NonPublicAddressRefused
    refused_class = "a non-public address"

    def accepts(self, address: str) -> bool:
        return _is_public_address(address)


class _PrivateOnlyBackend(_AddressCheckingBackend):
    """Non-public addresses only (#921): a cleartext ``http://`` backend may reach a LAN or loopback
    server, never a public host."""

    refused = PublicAddressRefused
    refused_class = "a public address (cleartext HTTP is allowed only to a private network)"

    def accepts(self, address: str) -> bool:
        return not _is_public_address(address)


class _StartClassBackend(_AddressCheckingBackend):
    """A download stays in the address class of its FIRST dial (#921, owner decision 2026-09-28).

    One backend per download. The first connection's own resolution fixes the class: every address
    public -> the download is public, and every later hop (each redirect is a new connection) must be
    public too, so a public registry can never redirect into the LAN or 169.254.169.254. Anything else
    (a LAN/loopback URL the operator configured, a local Oasis, a mirror) -> unrestricted. There is no
    separate classification lookup, so no rebinding answer can move the download off the checked path.
    """

    refused = NonPublicAddressRefused
    refused_class = "a non-public address (this download started on a public host)"

    def __init__(self) -> None:
        super().__init__()
        self.start_class: str | None = None

    def accepts(self, address: str) -> bool:
        return self.start_class != "public" or _is_public_address(address)

    def admit(self, host: str, addresses: list[str]) -> None:
        if self.start_class is None:
            self.start_class = "public" if addresses and all(_is_public_address(a) for a in addresses) else "any"
        super().admit(host, addresses)


_proxy_warned = False
_proxy_warned_lock = threading.Lock()


def configured_proxies() -> list[str]:
    """Every proxy setting ANY client library could route a connection through; ``[]`` when there is none.

    Broader than :func:`_proxy_mounts` on purpose: httpx's own reading decides THIS module's routing, while a caller
    handing a connection to a client that cannot be asked about proxies (the Reachy SDK's media signaller, #1806
    PR 1b-ii) needs to know whether any proxy is configured at all. For clients that CAN be asked, per URL, use
    :func:`sdk_client_proxies`. Environment names are matched case-insensitively and
    ``no_proxy`` is not a proxy; ``urllib.request.getproxies()`` adds the platform settings (macOS System Settings,
    the Windows registry). A failure to read them counts as configured: callers refuse on a non-empty result.
    """
    import urllib.request

    found = sorted(
        name
        for name, value in os.environ.items()
        if value.strip() and name.lower().endswith("_proxy") and name.lower() != "no_proxy"
    )
    try:
        platform = urllib.request.getproxies()
    except Exception as e:  # noqa: BLE001 - an unreadable platform setting counts as configured, and is reported
        logger.warning("could not read the platform proxy settings: %s", e)
        return [*found, f"platform proxy settings unreadable ({type(e).__name__})"]
    found.extend(f"system:{scheme}" for scheme in sorted(platform) if scheme != "no" and platform[scheme])
    return sorted(set(found))


@dataclass(frozen=True)
class ClientProxies:
    """What :func:`sdk_client_proxies` found. Runtime-only, never persisted or sent: SHAPE-FROZEN at 1.0 (CC3),
    a return value read field by field in-process.

    ``proxied`` lists each client that would route through a proxy (``"websockets -> http://p:3128"``);
    ``unanswered`` lists each resolver that could not be asked. Both empty means both clients dial direct.
    """

    proxied: tuple[str, ...] = ()
    unanswered: tuple[str, ...] = ()

    @property
    def direct(self) -> bool:
        return not self.proxied and not self.unanswered


def _websockets_get_proxy() -> Callable[[Any], str | None] | None:
    """``websockets``' own proxy resolver for the version actually imported: ``websockets.proxy.get_proxy`` from
    16.0, ``websockets.uri.get_proxy`` in 15.x, ``None`` before 15.0 (no proxy support: it dials direct). The
    version is the imported package's own ``websockets.version.version``, not distribution metadata a shadowing
    copy can disagree with. A version that does not parse, or a resolver missing where its version keeps it,
    raises, so the caller reports the library as unanswered and a fail-closed check refuses: a resolver that moves
    again must never read as "direct"."""
    import importlib

    version = str(importlib.import_module("websockets.version").version)
    major = version.split(".", 1)[0]
    if not (major.isascii() and major.isdigit()):
        raise LookupError(f"cannot read the major version of websockets {version!r}")
    if int(major) < 15:
        return None
    where = "websockets.proxy" if int(major) >= 16 else "websockets.uri"
    resolver = getattr(importlib.import_module(where), "get_proxy", None)
    if not callable(resolver):
        raise LookupError(f"websockets {version} has no get_proxy in {where}")
    return resolver


def sdk_client_proxies(ws_url: str, http_url: str) -> ClientProxies:
    """Whether a ``websockets`` client opening ``ws_url`` and a ``requests`` client opening ``http_url`` would go
    through a proxy, asked of each library's OWN resolver (#1806 PR 1b-ii, approach note §4.2).

    The two libraries resolve proxies DIFFERENTLY from each other and from httpx (``no_proxy`` CIDR, ``ws_proxy``,
    ``ip:port`` forms and macOS system proxies all disagree somewhere), so nothing here parses variable names:
    ``get_proxy(parse_uri(ws_url))`` (``websockets.proxy`` from 16.0, ``websockets.uri`` in 15.x; see
    :func:`_websockets_get_proxy`) and ``requests.utils.select_proxy(url, get_environ_proxies(url))``
    ("direct" is ``None``: the dict can be non-empty for an unrelated scheme). Not httpx's reading
    (:func:`_proxy_mounts` routes THIS module's own requests); this answers for a connection another library makes.

    A ``websockets`` older than 15.0 has no proxy support at all (``get_proxy`` arrived with it), so it dials
    direct; that is decided by the installed version, never by the resolver being missing. Any other failure to
    ask, a missing library or a moved resolver included, is ``unanswered``: a caller refusing unless
    :attr:`ClientProxies.direct` is fail-closed. Here because ``requests`` is an HTTP client module only this file
    may import (``scripts/lint_http_surface.py``).
    """
    proxied: list[str] = []
    unanswered: list[str] = []
    try:
        import websockets.uri as ws_uri

        get_proxy = _websockets_get_proxy()
        ws_proxy = get_proxy(ws_uri.parse_uri(ws_url)) if get_proxy is not None else None  # <15: never proxies
    except Exception as e:  # noqa: BLE001 - an unanswerable resolver is reported, and the caller refuses
        unanswered.append(f"websockets ({type(e).__name__}: {e})")
    else:
        if ws_proxy:
            proxied.append(f"websockets -> {ws_proxy}")
    try:
        import importlib

        # by module name: the SDK's requests ships no type stubs (types-requests is not a dependency)
        requests_utils = importlib.import_module("requests.utils")
        http_proxy = requests_utils.select_proxy(http_url, requests_utils.get_environ_proxies(http_url))
    except Exception as e:  # noqa: BLE001 - as above
        unanswered.append(f"requests ({type(e).__name__}: {e})")
    else:
        if http_proxy:
            proxied.append(f"requests -> {http_proxy}")
    return ClientProxies(proxied=tuple(proxied), unanswered=tuple(unanswered))


class _Client(httpx.Client):
    """The only ``httpx.Client`` this module builds: a request to this machine never goes through a proxy.

    Clients here send keys to loopback servers (a local llama-cpp-server, the leader proxy's backend), and httpx
    routes even ``127.0.0.1`` through a configured env or system proxy: it adds no loopback exclusion, and it honours
    ``NO_PROXY`` but not the macOS bypass list. So a proxy would receive the request, its ``Authorization`` header
    included. This overrides #921 ("the proxy wins for operator paths") for loopback destinations only: every other
    host keeps httpx's own proxy and ``NO_PROXY`` rules, unchanged.

    httpx asks ``_transport_for_url`` for every request it sends, each redirect hop included. A loopback host
    (:func:`maxim.utils.net.is_loopback_host`) gets the client's default transport: the direct one, address-checked
    when the client is. The transports themselves are unchanged, so the deadline backend and the address check stay
    where ``_install_deadline_backend`` and ``_checked_transport`` put them. ``tests/unit/test_http_loopback_no_proxy.py``
    fails if httpx stops routing through this method."""

    def _transport_for_url(self, url: httpx.URL) -> httpx.BaseTransport:
        if is_loopback_host(url.host):
            return self._transport
        return super()._transport_for_url(url)


def _proxy_mounts(*, limits: httpx.Limits) -> dict[str, httpx.BaseTransport | None]:
    """httpx's OWN proxy configuration (env vars, and the macOS/Windows system proxy it reads through
    ``urllib.request.getproxies``), as ``mounts`` for a client whose default transport is address-
    checked (#921, owner decision 2026-09-28: the proxy wins for operator paths, loudly).

    httpx decides per URL -- every redirect hop included -- with its own NO_PROXY semantics: a proxied
    URL goes through the proxy (which dials, so no address check can apply), and every DIRECT dial,
    NO_PROXY hosts included, uses the checked default transport. Re-deriving httpx's rules here was
    wrong twice in review (ports and schemes in NO_PROXY, system proxies); this reuses them. Pinned by
    ``tests/unit/test_http_address_policy.py``, which fails if httpx moves the helper.
    """
    global _proxy_warned
    from httpx._utils import get_environment_proxies

    mounts: dict[str, httpx.BaseTransport | None] = {}
    proxied = False
    for pattern, proxy_url in get_environment_proxies().items():
        if proxy_url:
            proxied = True
            mounts[pattern] = httpx.HTTPTransport(proxy=proxy_url, limits=limits)
        else:
            mounts[pattern] = None  # NO_PROXY: the checked default transport
    if proxied:
        with _proxy_warned_lock:
            first = not _proxy_warned
            _proxy_warned = True
        if first:
            logger.warning(
                "A proxy is configured (HTTP(S)_PROXY / ALL_PROXY or the system proxy): downloads and "
                "backend requests it carries bypass the connect-time address check (#921), because the "
                "proxy dials on Maxim's behalf. Direct connections stay checked, and a request to this machine "
                "(loopback) never goes through the proxy. Unset the proxy, or add hosts to NO_PROXY, to restore "
                "the check for them."
            )
    return mounts


# The proxy settings SDK clients were built with in this process, as ``get_environment_proxies`` items: a client keeps
# the ones it was built with, whatever the settings say later.
_sdk_client_proxy_maps: set[tuple[tuple[str, str | None], ...]] = set()


def _env_proxy_map() -> tuple[tuple[str, str | None], ...]:
    """In httpx's own order, never sorted here: it decides between patterns of equal priority."""
    from httpx._utils import get_environment_proxies

    return tuple(get_environment_proxies().items())


def env_proxy_carries(url: str) -> bool:
    """Whether a client that is not ``strict`` may send ``url`` through a proxy: by the settings now, or by any an SDK
    client of this process was built with (``address_checked_client``), or by a client already built for a registered
    endpoint at that address (a Maxim peer's; one not built yet will read the settings now). It is httpx's own configuration and its own
    per-URL match, in its order (``_proxy_mounts`` hands httpx the same patterns). ``urllib``'s bypass rules differ (the
    macOS exception list, a leading dot in NO_PROXY). A loopback host is never carried, whatever the settings: every
    client here sends it direct (``_Client._transport_for_url``, the same check). True when it cannot be told."""
    try:
        from httpx._utils import URLPattern

        target = httpx.URL(url)
        if is_loopback_host(target.host):
            return False
        for settings in (_env_proxy_map(), *_sdk_client_proxy_maps.copy()):
            proxies = {URLPattern(pattern): proxy for pattern, proxy in settings}
            if next((proxies[p] for p in sorted(proxies) if p.matches(target)), None):
                return True
        return _registry.a_client_proxies(target)
    except Exception as e:
        logger.warning("could not tell whether a proxy carries a backend's URL: %s", type(e).__name__)
        return True


def _checked_client(
    backend: _AddressCheckingBackend,
    *,
    limits: httpx.Limits,
    timeout: Any,
    base_url: str = "",
    follow_redirects: bool = False,
    strict: bool = False,
) -> httpx.Client:
    """An ``httpx.Client`` whose DIRECT connections are all address-checked by ``backend``; unless
    ``strict``, httpx's own proxy mounts carry proxied URLs (see ``_proxy_mounts``). Under the offline latch every
    client is built strict (#1315 §6 layer 2): online proxy behaviour (#921) is unchanged."""
    strict = strict or _offline.is_offline()
    client = _Client(
        base_url=base_url,
        timeout=timeout,
        follow_redirects=follow_redirects,
        transport=_checked_transport(limits, backend),
        mounts=None if strict else _proxy_mounts(limits=limits),
        trust_env=False,  # the proxy configuration is the explicit mounts above, nothing implicit
        event_hooks=_OFFLINE_EVENT_HOOKS,
    )
    # The checked default transport already dials through a _DeadlineBackend; the proxy mounts get one here, so an
    # abandoned call through a proxy ends its read within a slice too (#1902). The registry re-applies it, a no-op.
    return _install_deadline_backend(client)


def provider_strict_address_check(provider_cfg: Mapping[str, Any]) -> bool:
    """A provider entry's ``strict_address_check`` (#1782), read the same way by every backend: a bool as is, a
    string through the canonical truthy parser (a JSON ``"false"`` is False), anything else False."""
    value = provider_cfg.get("strict_address_check", False)
    if isinstance(value, str):
        return _offline.truthy(value)
    return value is True


def _proxyless_client(
    *, limits: httpx.Limits, timeout: Any, base_url: str = "", follow_redirects: bool = False
) -> httpx.Client:
    """An unchecked ("any") client that reads no env or system proxy (strict, #1782; offline, #1315 §6).

    ``trust_env=False`` on the client alone would also drop ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``: httpx builds the
    default transport's TLS context from the client's ``trust_env``. So the transport is built here with its own
    ``trust_env`` (True: the env CA is honoured), as ``_checked_client``'s is, and the client mounts nothing."""
    client = _Client(
        base_url=base_url,
        timeout=timeout,
        follow_redirects=follow_redirects,
        transport=httpx.HTTPTransport(limits=limits),
        trust_env=False,
        event_hooks=_OFFLINE_EVENT_HOOKS,
    )
    return _install_deadline_backend(client)  # cancel-aware reads, as every other client (#1902)


def _checked_transport(limits: httpx.Limits, backend: _AddressCheckingBackend) -> httpx.HTTPTransport:
    transport = httpx.HTTPTransport(limits=limits)
    # httpx exposes no backend parameter; its connection pool takes one. Pinned by
    # tests/unit/test_http_public_only.py, which fails if this stops being the pool's backend.
    transport._pool._network_backend = backend  # noqa: SLF001
    return transport


def _policy_backend(policy: AddressPolicy) -> _AddressCheckingBackend | None:
    if policy == "public":
        return _PublicOnlyBackend()
    if policy == "private":
        return _PrivateOnlyBackend()
    if policy == "any":
        return None
    raise ValueError(f"unknown address policy {policy!r}")


def _sdk_default_client(*, timeout: float) -> httpx.Client:
    """What an SDK would build for itself (env proxies and CA honoured, redirects followed, its connection limits),
    with the deadline backend on its default transport and every proxy mount (#1902)."""
    return _install_deadline_backend(
        _Client(
            timeout=timeout,
            follow_redirects=True,
            limits=_SDK_CONNECTION_LIMITS,
            trust_env=True,
            event_hooks=_OFFLINE_EVENT_HOOKS,
        )
    )


# The OpenAI SDK's own defaults (openai.DEFAULT_CONNECTION_LIMITS), so a checked client does not
# narrow the pool parallel lanes rely on.
_SDK_CONNECTION_LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=100)


def _sdk_keepalive_socket_options() -> list[tuple[int, int, int | bool]]:
    """The TCP keepalive the Anthropic SDK's own client sets (``anthropic._base_client._DefaultHttpxClient``): probe
    an idle connection after 60 s, every 60 s, 5 times, so a long call behind a NAT or firewall idle cutoff fails when
    the OS notices instead of hanging until the SDK timeout. Platform constants as the SDK reads them."""
    options: list[tuple[int, int, int | bool]] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, True)]
    keepintvl = getattr(socket, "TCP_KEEPINTVL", None)
    if keepintvl is not None:
        options.append((socket.IPPROTO_TCP, keepintvl, 60))
    elif sys.platform == "darwin":
        options.append((socket.IPPROTO_TCP, getattr(socket, "TCP_KEEPALIVE", 0x10), 60))
    keepcnt = getattr(socket, "TCP_KEEPCNT", None)
    if keepcnt is not None:
        options.append((socket.IPPROTO_TCP, keepcnt, 5))
    keepidle = getattr(socket, "TCP_KEEPIDLE", None)
    if keepidle is not None:
        options.append((socket.IPPROTO_TCP, keepidle, 60))
    return options


def _install_sdk_keepalive(client: httpx.Client) -> httpx.Client:
    """Give ``client``'s default transport the SDK keepalive options. Proxy mounts are left as they are: httpcore's
    proxy pools do not pass socket options to their connections, so the SDK's own proxied client has none either."""
    pool = getattr(client._transport, "_pool")  # noqa: B009 SLF001 - httpx exposes no socket-options hook; as _checked_transport
    pool._socket_options = _sdk_keepalive_socket_options()  # noqa: SLF001
    return client


def _keep_to_origin(client: httpx.Client, base_url: str) -> None:
    """Refuse, before anything is sent, every request of ``client`` whose scheme, host or port is not ``base_url``'s.

    What the operator set up to go to one server goes to that server only. The whole origin counts, not the host:
    another scheme or port can match another proxy or NO_PROXY rule. A redirect within the origin (a trailing slash)
    is followed. A ``request`` event hook runs for every hop."""
    home = httpx.URL(base_url)

    def refuse(request: httpx.Request) -> None:
        url = request.url
        if (url.scheme, url.host, url.port) != (home.scheme, home.host, home.port):
            asked = url_origin(str(url)) or "an address that cannot be shown"
            configured = url_origin(base_url)
            raise OffOriginRefused(
                f"refused: a request to the configured server {configured} was redirected to {asked}; "
                "set base_url to the server's final URL"
            )

    client.event_hooks["request"].append(refuse)


def address_checked_client(
    policy: AddressPolicy, *, timeout: float, base_url: str | None, strict: bool = False
) -> httpx.Client:
    """An ``httpx.Client`` enforcing ``policy`` on every address it dials directly, for a third-party SDK
    that owns its transport (the OpenAI and Anthropic backends, #921). It matches the SDK's defaults (redirects
    followed -- every hop is a checked connection -- its connection limits, and the Anthropic SDK's TCP keepalive), and
    a configured proxy carries the URLs it covers, loopback excepted (``_proxy_mounts``, ``_Client``), NO_PROXY
    honoured. A client for a ``base_url`` that may be on the operator's own network (any policy but "public") never
    sends a request to another origin, redirects included (``_keep_to_origin``). ``strict`` (``HTTPEndpoint.strict_address_check``'s
    meaning, #1782) mounts no proxy at all, and for "any" returns a client that reads no env proxy
    (``_proxyless_client``). For "any" without ``strict``, a client that reads the env as the SDK's own would
    (``trust_env``: proxies, NO_PROXY, the env CA). Every client carries the deadline backend, so an abandoned call
    drops its blocked read within a slice on every SDK transport (#1902): the SDKs are never left to build their own.
    The caller closes it."""
    backend = _policy_backend(policy)
    if not strict:
        _sdk_client_proxy_maps.add(_env_proxy_map())  # for ``env_proxy_carries``: the client keeps these
    if backend is not None:
        client = _checked_client(
            backend, limits=_SDK_CONNECTION_LIMITS, timeout=timeout, base_url="", follow_redirects=True, strict=strict
        )
    elif strict:
        client = _proxyless_client(limits=_SDK_CONNECTION_LIMITS, timeout=timeout, follow_redirects=True)
    else:
        client = _sdk_default_client(timeout=timeout)
    if base_url and policy != "public":
        _keep_to_origin(client, base_url)
    if not strict:
        _sdk_client_proxy_maps.add(_env_proxy_map())  # again: the settings may have changed before the build read them
    return _install_sdk_keepalive(client)


# ─────────────────────────── External endpoint bootstrap ────────────────

_EXTERNAL_ENDPOINT = "_external"
"""Reserved endpoint name for ad-hoc URL fetches (user tools, HF downloads,
peer-cli remote admin calls). Headers are minimal and non-internal —
no X-Maxim-* propagation."""

_EXTERNAL_PUBLIC_ENDPOINT = "_external_public"
"""``_external`` for URLs the MODEL chooses (http_fetch): connects to globally-routable addresses only,
and never through a proxy (#824). ``_external`` itself is unrestricted. Downloads are checked per
download (``_StartClassBackend``), operator fetches through the policy endpoints below (#921)."""

_EXTERNAL_POLICY_ENDPOINTS: dict[str, str] = {
    "public": "_external_policy_public",
    "private": "_external_policy_private",
}
"""``fetch_url(address_policy=...)`` for OPERATOR-configured URLs (a peer's probe, #921): the policy is
checked on the address dialled; an env proxy that applies to the URL wins, with one warning."""

_EXTERNAL_STRICT_ENDPOINTS: dict[str, str] = {
    "any": "_external_strict",
    "public": "_external_policy_public_strict",
    "private": "_external_policy_private_strict",
}
"""``fetch_url(strict=True)`` (#1782): the same policies, never through an env proxy. For a backend whose provider entry
sets ``strict_address_check``, so its own probes refuse the proxy its calls refuse."""

_DEADLINE_ENDPOINTS = frozenset(
    {
        _EXTERNAL_ENDPOINT,
        _EXTERNAL_PUBLIC_ENDPOINT,
        *_EXTERNAL_POLICY_ENDPOINTS.values(),
        *_EXTERNAL_STRICT_ENDPOINTS.values(),
    }
)
"""The endpoints ``fetch_url`` uses, the only ones whose requests carry a whole-request deadline (#1715). Every
endpoint's client takes the deadline backend (``_EndpointRegistry.get_client``, #1902); without a deadline it passes
through."""

_external_registered = False
_external_lock = threading.Lock()


def _ensure_external_endpoint() -> None:
    global _external_registered
    with _external_lock:
        if _external_registered:
            return
        specs: list[tuple[str, AddressPolicy, bool]] = [
            (_EXTERNAL_ENDPOINT, "any", False),
            (_EXTERNAL_PUBLIC_ENDPOINT, "public", True),
            (_EXTERNAL_POLICY_ENDPOINTS["public"], "public", False),
            (_EXTERNAL_POLICY_ENDPOINTS["private"], "private", False),
            (_EXTERNAL_STRICT_ENDPOINTS["any"], "any", True),
            (_EXTERNAL_STRICT_ENDPOINTS["public"], "public", True),
            (_EXTERNAL_STRICT_ENDPOINTS["private"], "private", True),
        ]
        for name, policy, strict in specs:
            register_endpoint(
                HTTPEndpoint(
                    name=name,
                    base_url=None,
                    default_headers={"User-Agent": DEFAULT_USER_AGENT},
                    auth_provider=None,
                    timeouts=TimeoutPolicy.long(),
                    max_pool_connections=DEFAULT_POOL_PER_ENDPOINT,
                    internal=False,
                    address_policy=policy,
                    strict_address_check=strict,
                )
            )
        _external_registered = True


# ─────────────────────────── Response wrapper ───────────────────────────


@dataclass
class Response:
    """Light wrapper around httpx.Response — consistent shape, decoupled
    from the underlying library so callers can swap backends later."""

    status: int
    headers: dict[str, str]
    content: bytes
    elapsed_ms: float
    endpoint: str
    request_id: str
    # True when ``fetch_url(max_bytes=...)`` or ``request(max_bytes=...)`` stopped reading at the cap: ``content``
    # is a prefix.
    truncated: bool = False

    def json(self) -> Any:
        return _json.loads(self.content)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


# ─────────────────────────── Header + error plumbing ────────────────────


def _build_headers(
    endpoint: HTTPEndpoint,
    context: RequestContext | None,
    extra: Mapping[str, str] | None,
) -> dict[str, str]:
    """Combine endpoint defaults + context + caller extras. Sanitize all.

    Order: defaults → auth → X-Maxim-* (internal only) → caller overrides.
    Later entries override earlier ones on name collision.
    """
    headers: dict[str, str] = {}
    for k, v in endpoint.default_headers.items():
        headers[k] = _sanitize_header_value(v, k)

    if endpoint.auth_provider is not None:
        try:
            token = endpoint.auth_provider()
        except Exception as e:  # pragma: no cover — defensive
            raise HTTPAuthError(
                endpoint.name,
                fix_hint=f"auth_provider raised {type(e).__name__}: {e}",
            ) from e
        if token:
            headers["Authorization"] = "Bearer " + _sanitize_header_value(token, "Authorization")

    if endpoint.internal:
        ctx = context or current_context() or new_request_context()
        headers["X-Maxim-Request-Id"] = _sanitize_header_value(ctx.request_id, "X-Maxim-Request-Id")
        headers["X-Maxim-Protocol-Version"] = PROTOCOL_VERSION
        if ctx.agent_id:
            headers["X-Maxim-Agent-Id"] = _sanitize_header_value(ctx.agent_id, "X-Maxim-Agent-Id")
        if ctx.session_id:
            headers["X-Maxim-Session-Id"] = _sanitize_header_value(ctx.session_id, "X-Maxim-Session-Id")
        if ctx.lane:
            headers["X-Maxim-Lane"] = _sanitize_header_value(ctx.lane, "X-Maxim-Lane")
        if ctx.parent_request_id:
            headers["X-Maxim-Parent-Request-Id"] = _sanitize_header_value(
                ctx.parent_request_id, "X-Maxim-Parent-Request-Id"
            )

    if extra:
        for k, v in extra.items():
            headers[k] = _sanitize_header_value(v, k)
    return headers


def _classify_status(
    endpoint: str,
    status: int,
    headers: Mapping[str, str],
) -> HTTPError | None:
    if 200 <= status < 400:
        return None
    if status == 429:
        retry_after = 0.0
        ra = headers.get("Retry-After") or headers.get("retry-after") or ""
        if ra:
            try:
                retry_after = float(ra)
            except (ValueError, TypeError):
                pass
        return HTTPRateLimited(
            endpoint,
            status=status,
            retry_after_s=retry_after,
            suggested_peer=headers.get("X-Maxim-Suggested-Peer"),
            fix_hint=f"Rate limited (429), retry_after_s={retry_after}",
        )
    if status in (401, 403):
        return HTTPAuthError(
            endpoint,
            status=status,
            fix_hint=f"Auth rejected ({status}) — check API key / cluster key",
        )
    if 400 <= status < 500:
        return HTTPClientError(
            endpoint,
            status=status,
            fix_hint=f"Client error ({status})",
        )
    if 500 <= status < 600:
        return HTTPServerError(
            endpoint,
            status=status,
            fix_hint=f"Server error ({status}) — upstream may be restarting",
        )
    return HTTPError(
        endpoint,
        status=status,
        fix_hint=f"Unexpected HTTP status: {status}",
    )


# The URL text helpers live in the stdlib-only ``utils/net.py`` (#1801 S5) and are re-exported here.


def _loggable_url(url: str) -> str:
    """Strip query string + fragment from a URL before logging it.

    Privacy audit (PR #506): the ``_external`` endpoint's structured
    log events (``http_request`` / ``http_request_failed`` — the latter
    is WARNING, default-on) previously carried the full URL. For search
    and fetch tools the query string IS the payload — an LLM-generated
    search query, possibly echoing prompt or memory content — and the
    events land in MAXIM_LOG_FILE and the leader proxy's remote-readable
    log buffer. Scheme + host + path keep the events debuggable (which
    endpoint failed) without the free text. A ``?…`` suffix marks that
    a query and/or fragment was stripped.

    The userinfo (``user:pass@``) is dropped too (#1404 item 5): the host
    is everything after the netloc's LAST ``@``, as ``urlsplit`` itself
    reads it. A URL ``urlsplit`` refuses (an unbalanced IPv6 bracket) is
    logged as ``<url>``, so the log line never raises inside the failure
    path it reports.
    """
    from urllib.parse import urlsplit

    try:
        parts = urlsplit(url)
    except ValueError:
        return "<url>"
    # Unlike url_origin (which records "" for a "%" in the host, a percent-encoded "user:p%40ss@" read as host),
    # a log line keeps whatever follows the LAST "@": nothing before it can be the host, so no credential survives.
    host = parts.netloc.rpartition("@")[2]
    if not parts.netloc and "@" in parts.path:
        # No "//" after the scheme ("user:pw@host/x", "mailto:u:pw@h", a backslash form): urlsplit reads the
        # userinfo as path, which no netloc rule above can see. Nothing here is a host worth logging.
        return "<url>"
    base = f"{parts.scheme}://{host}{parts.path}" if parts.scheme else parts.path
    if parts.query or parts.fragment:
        return base + "?…"
    return base


def _classify_httpx_error(endpoint: str, exc: BaseException) -> HTTPError:
    if isinstance(exc, httpx.TimeoutException) and isinstance(exc.__cause__, _CallCancelled):
        # A timeout in type only (the caller's own abandon, #1902), named so its logs say so. The router's own
        # cancel guards (``_is_cancelled``) are what keep a cancelled call from cooling the server down.
        return HTTPTimeout(endpoint, fix_hint=_CANCELLED_FIX_HINT)
    if isinstance(exc, httpx.TimeoutException) and isinstance(exc.__cause__, _DeadlineExceeded):
        if isinstance(exc.__cause__, _DeadlinePoolExceeded):
            # Local contention, not a slow server: count it as pool exhaustion (#1715 delta review). The PoolTimeout
            # branch below never runs, because PoolTimeout is a TimeoutException (pre-existing; follow-up on #1715).
            _metrics.record_pool_exhausted(endpoint)
            return HTTPTimeout(
                endpoint,
                fix_hint=(
                    f"No free connection for endpoint '{endpoint}' before the whole request's deadline: "
                    "too many requests at once"
                ),
            )
        return HTTPTimeout(
            endpoint,
            fix_hint=_DEADLINE_FIX_HINT,
        )
    if isinstance(exc, httpx.TimeoutException):
        phase = (
            "connect"
            if isinstance(exc, httpx.ConnectTimeout)
            else "read"
            if isinstance(exc, httpx.ReadTimeout)
            else None
        )
        return HTTPTimeout(
            endpoint,
            fix_hint="Request exceeded TimeoutPolicy — widen timeouts or check network",
            phase=phase,
        )
    if isinstance(exc, httpx.PoolTimeout):
        _metrics.record_pool_exhausted(endpoint)
        return HTTPConnectionError(
            endpoint,
            fix_hint=(
                f"Connection pool exhausted for endpoint '{endpoint}' — "
                "increase max_pool_connections or reduce concurrency"
            ),
        )
    if isinstance(exc, httpx.ConnectError) and isinstance(exc.__cause__, NonPublicAddressRefused):
        return HTTPConnectionError(
            endpoint,
            fix_hint=(
                f"{exc} -- a public-only fetch never connects to a private or internal address "
                "(and does not use HTTP(S)_PROXY, which would connect on its behalf unchecked)"
            ),
        )
    if isinstance(exc, httpx.ConnectError) and isinstance(exc.__cause__, PublicAddressRefused):
        return HTTPConnectionError(
            endpoint,
            fix_hint=f"{exc} -- use an https:// base URL for a public host (#921)",
        )
    if isinstance(exc, httpx.ConnectError):
        return HTTPConnectionError(
            endpoint,
            fix_hint="Could not connect — check URL + network reachability",
        )
    if isinstance(exc, httpx.RequestError):
        return HTTPConnectionError(
            endpoint,
            fix_hint=f"httpx RequestError: {type(exc).__name__}: {exc}",
        )
    return HTTPError(
        endpoint,
        fix_hint=f"Unexpected HTTP error: {type(exc).__name__}: {exc}",
    )


def _http_trace_enabled() -> bool:
    return os.environ.get("MAXIM_HTTP_TRACE", "").strip() in ("1", "true", "yes")


# ─────────────────────────── Core request API ───────────────────────────


def _resolve_timeout(
    endpoint: HTTPEndpoint,
    timeout: TimeoutPolicy | float | None,
) -> httpx.Timeout:
    if isinstance(timeout, TimeoutPolicy):
        return timeout.to_httpx()
    if isinstance(timeout, (int, float)):
        return httpx.Timeout(float(timeout))
    return endpoint.timeouts.to_httpx()


def _refuse_two_bodies(json: Any, content: bytes | None) -> None:
    """httpx sends ``content`` and silently drops ``json`` when both are given: refuse the ambiguity instead."""
    if json is not None and content is not None:
        raise TypeError("pass json= or content=, not both")


def request(
    method: str,
    endpoint_name: str,
    path: str = "",
    *,
    context: RequestContext | None = None,
    headers: Mapping[str, str] | None = None,
    json: Any = None,
    content: bytes | None = None,
    params: Mapping[str, Any] | None = None,
    timeout: TimeoutPolicy | float | None = None,
    max_bytes: int | None = None,
) -> Response:
    """Low-level request primitive. Consumers typically call
    :func:`get` / :func:`post`.

    ``max_bytes`` (#1295): as on :func:`fetch_url`, the body is streamed and reading stops at the cap;
    ``Response.truncated`` says so. ``None`` (every earlier caller) reads the whole body."""
    _refuse_two_bodies(json, content)
    headers = _capped_read_headers(max_bytes, headers)
    ep = _registry.get(endpoint_name)
    client = _registry.get_client(endpoint_name)
    final_headers = _build_headers(ep, context, headers)
    used_ctx = context or current_context() or new_request_context()
    timeout_obj = _resolve_timeout(ep, timeout)

    t0 = time.monotonic()
    try:
        resp, body, truncated = _send_and_read(
            client,
            method.upper(),
            path,
            headers=final_headers,
            json=json,
            content=content,
            params=params,
            timeout=timeout_obj,
            max_bytes=max_bytes,
            deadline_s=None,
        )
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(endpoint_name, "error", elapsed_ms)
        log_structured(
            logger,
            logging.WARNING,
            event="http_request_failed",
            data={
                "endpoint": endpoint_name,
                "method": method.upper(),
                "request_id": used_ctx.request_id,
                "error": type(e).__name__,
                "latency_ms": round(elapsed_ms, 1),
            },
        )
        raise _classify_httpx_error(endpoint_name, e) from e

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(endpoint_name, resp.status_code, elapsed_ms)

    level = logging.INFO if _http_trace_enabled() else logging.DEBUG
    log_structured(
        logger,
        level,
        event="http_request",
        data={
            "endpoint": endpoint_name,
            "method": method.upper(),
            "status": resp.status_code,
            "latency_ms": round(elapsed_ms, 1),
            "request_id": used_ctx.request_id,
            "agent_id": used_ctx.agent_id,
            "session_id": used_ctx.session_id,
            "lane": used_ctx.lane,
        },
    )

    response = Response(
        status=resp.status_code,
        headers=dict(resp.headers),
        content=body,
        elapsed_ms=elapsed_ms,
        endpoint=endpoint_name,
        request_id=used_ctx.request_id,
        truncated=truncated,
    )
    err = _classify_status(endpoint_name, resp.status_code, resp.headers)
    if err is not None:
        err.response = response
        raise err
    return response


def get(endpoint_name: str, path: str = "", **kwargs: Any) -> Response:
    return request("GET", endpoint_name, path, **kwargs)


def post(endpoint_name: str, path: str = "", **kwargs: Any) -> Response:
    return request("POST", endpoint_name, path, **kwargs)


# ─────────────────────────── Ad-hoc URL fetch ───────────────────────────


def _read_capped(resp: httpx.Response, max_bytes: int, chunk_size: int = 1 << 16) -> tuple[bytes, bool]:
    """Read at most ``max_bytes`` of DECODED body from a streaming response; ``(body, truncated)``.

    Stops pulling the moment the cap is passed (#825). A compressed body is decoded here, with the
    decompressor's own output bounded, rather than by ``iter_bytes`` -- which inflates a whole wire
    chunk before any cap can be checked, so a small gzip "bomb" could still take hundreds of MB
    (#825 review). ``fetch_url`` only advertises gzip/deflate on this path; any other encoding is
    refused rather than inflated unbounded.
    """
    encoding = resp.headers.get("content-encoding", "").strip().lower()
    chunks: list[bytes] = []
    total = 0
    if encoding in ("", "identity"):
        for chunk in resp.iter_raw(chunk_size=chunk_size):
            remaining = max_bytes - total
            if len(chunk) > remaining:
                if remaining:
                    chunks.append(chunk[:remaining])
                return b"".join(chunks), True
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks), False
    if encoding not in ("gzip", "x-gzip", "deflate"):
        raise httpx.DecodingError(f"refusing unbounded decode of Content-Encoding {encoding!r}")
    # MAX_WBITS | 32 auto-detects a gzip or zlib header.
    inflater = zlib.decompressobj(zlib.MAX_WBITS | 32)
    try:
        for raw in resp.iter_raw(chunk_size=chunk_size):
            pending = raw
            while pending:
                out = inflater.decompress(pending, max_bytes - total + 1)  # bounded OUTPUT per call
                pending = inflater.unconsumed_tail
                chunks.append(out)
                total += len(out)
                if total > max_bytes:
                    return b"".join(chunks)[:max_bytes], True
    except zlib.error as e:
        raise httpx.DecodingError(f"invalid {encoding} body: {e}") from e
    return b"".join(chunks), False


def _capped_read_headers(max_bytes: int | None, headers: Mapping[str, str] | None) -> Mapping[str, str] | None:
    """Validate a ``max_bytes`` cap and, when set, ask only for encodings ``_read_capped`` can inflate with a bounded
    output (a caller may override). Shared by :func:`request` and :func:`fetch_url` (#825, #1295)."""
    if max_bytes is None:
        return headers
    if not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError(f"max_bytes must be a non-negative int, got {max_bytes!r}")
    return {"Accept-Encoding": "gzip, deflate", **(headers or {})}


def _send_and_read(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    json: Any,
    content: bytes | None,
    timeout: httpx.Timeout,
    max_bytes: int | None,
    deadline_s: float | None,
    params: Mapping[str, Any] | None = None,
) -> tuple[httpx.Response, bytes, bool]:
    """:func:`request`'s and :func:`fetch_url`'s request and body read: ``(response, body, truncated)``; with
    ``max_bytes`` the body is streamed and reading stops at the cap.

    Under ``deadline_s`` the request runs with the whole-request deadline set (``_REQUEST_DEADLINE``, read by every
    stream ``_DeadlineBackend`` opens) and the pool wait clamped to it, because the pool wait is not stream I/O.
    The deadline is reset on every exit, so it never reaches another call on this thread.
    """
    token = None
    if deadline_s is not None:
        pool = deadline_s if timeout.pool is None else min(timeout.pool, deadline_s)
        timeout = httpx.Timeout(connect=timeout.connect, read=timeout.read, write=timeout.write, pool=pool)
        token = _REQUEST_DEADLINE.set(time.monotonic() + deadline_s)
    try:
        if max_bytes is None:
            resp = client.request(
                method, url, headers=headers, json=json, content=content, params=params, timeout=timeout
            )
            return resp, resp.content, False
        # Read inside the stream context: the body is only valid while it is open.
        with client.stream(
            method, url, headers=headers, json=json, content=content, params=params, timeout=timeout
        ) as resp:
            body, truncated = _read_capped(resp, max_bytes)
        return resp, body, truncated
    except httpx.PoolTimeout as e:
        # The pool wait was clamped above; a wait the deadline cut short is the deadline's, not the pool's.
        if token is not None and _spent() and not isinstance(e.__cause__, _DeadlineExceeded):
            raise httpx.PoolTimeout(str(e)) from _DeadlinePoolExceeded("the whole request passed its deadline")
        raise
    finally:
        if token is not None:
            _REQUEST_DEADLINE.reset(token)


def fetch_url(
    url: str,
    *,
    method: str = "GET",
    context: RequestContext | None = None,
    headers: Mapping[str, str] | None = None,
    content: bytes | None = None,
    json: Any = None,
    timeout: TimeoutPolicy | float | None = None,
    max_bytes: int | None = None,
    public_only: bool = False,
    address_policy: AddressPolicy = "any",
    deadline_s: float | None = None,
    strict: bool = False,
) -> Response:
    """One-off fetch of a full URL via the shared ``_external`` endpoint.

    Used by user tools (http_fetch, internet_search), model downloads,
    and peer-cli remote admin calls where the URL isn't known at
    registration time. Does NOT propagate X-Maxim-* headers (external
    endpoint).

    ``max_bytes`` (#825): when set, the body is STREAMED and reading stops at the cap -- the rest
    is never downloaded -- and ``Response.truncated`` says so. When ``None`` (the default, every
    pre-existing caller) the whole body is read, exactly as before.

    ``public_only`` (#824): connect only to a globally-routable address, checked on the address
    actually dialled (``_external_public``) -- for URLs the MODEL chooses. A policy pre-check that
    resolves separately cannot stop a rebinding host; this can. Never uses a proxy.

    ``address_policy`` (#921): for an OPERATOR-configured URL (a peer probe) -- "public" / "private"
    checked on the address dialled; an env proxy that applies to the URL wins, with one warning.

    ``strict`` (#1782): never through an env or system proxy, for a backend whose provider entry sets
    ``strict_address_check`` (its probes refuse the proxy its calls refuse). The env CA is still honoured.

    ``deadline_s`` (#1715): a bound on the WHOLE request, which no ``TimeoutPolicy`` field gives. Every socket read,
    write, TLS handshake and connect, and the pool wait, is cut to what remains of it, so a server that drips its
    body or headers is refused (``HTTPTimeout``) at about ``deadline_s``. The DNS lookup is not timed, and an
    ``https://`` proxy's TLS-in-TLS stream is a documented residual (docs/plans/http_deadline_1715.md).
    """
    _refuse_two_bodies(json, content)
    headers = _capped_read_headers(max_bytes, headers)
    if deadline_s is not None and not (
        isinstance(deadline_s, (int, float)) and math.isfinite(deadline_s) and deadline_s > 0
    ):
        raise ValueError(f"deadline_s must be a finite number of seconds above 0, got {deadline_s!r}")
    _ensure_external_endpoint()
    if public_only:
        endpoint_name = _EXTERNAL_PUBLIC_ENDPOINT
    elif strict:
        if address_policy not in _EXTERNAL_STRICT_ENDPOINTS:
            raise ValueError(f"unknown address_policy {address_policy!r}")
        endpoint_name = _EXTERNAL_STRICT_ENDPOINTS[address_policy]
    elif address_policy == "any":
        endpoint_name = _EXTERNAL_ENDPOINT
    elif address_policy not in _EXTERNAL_POLICY_ENDPOINTS:
        raise ValueError(f"unknown address_policy {address_policy!r}")
    else:
        endpoint_name = _EXTERNAL_POLICY_ENDPOINTS[address_policy]
    ep = _registry.get(endpoint_name)
    client = _registry.get_client(endpoint_name)
    final_headers = _build_headers(ep, context, headers)
    used_ctx = context or current_context() or new_request_context()
    timeout_obj = _resolve_timeout(ep, timeout)

    t0 = time.monotonic()
    try:
        resp, body, truncated = _send_and_read(
            client,
            method.upper(),
            url,
            headers=final_headers,
            json=json,
            content=content,
            timeout=timeout_obj,
            max_bytes=max_bytes,
            deadline_s=deadline_s,
        )
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(endpoint_name, "error", elapsed_ms)
        log_structured(
            logger,
            logging.WARNING,
            event="http_request_failed",
            data={
                "endpoint": endpoint_name,
                "url": _loggable_url(url),
                "method": method.upper(),
                "request_id": used_ctx.request_id,
                "error": type(e).__name__,
                "latency_ms": round(elapsed_ms, 1),
            },
        )
        raise _classify_httpx_error(endpoint_name, e) from e

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(endpoint_name, resp.status_code, elapsed_ms)

    level = logging.INFO if _http_trace_enabled() else logging.DEBUG
    log_structured(
        logger,
        level,
        event="http_request",
        data={
            "endpoint": endpoint_name,
            "url": _loggable_url(url),
            "method": method.upper(),
            "status": resp.status_code,
            "latency_ms": round(elapsed_ms, 1),
            "request_id": used_ctx.request_id,
        },
    )

    response = Response(
        status=resp.status_code,
        headers=dict(resp.headers),
        content=body,
        elapsed_ms=elapsed_ms,
        endpoint=endpoint_name,
        request_id=used_ctx.request_id,
        truncated=truncated,
    )
    err = _classify_status(endpoint_name, resp.status_code, resp.headers)
    if err is not None:
        err.response = response
        raise err
    return response


# ─────────────────────────── Streaming ──────────────────────────────────


@dataclass
class StreamingResponse:
    status: int
    headers: dict[str, str]
    endpoint: str
    request_id: str
    _raw: httpx.Response
    _client: httpx.Client | None = None
    _owns_client: bool = False
    _stream_ctx: Any | None = None  # keeps httpx stream context alive until close()

    def iter_bytes(self, chunk_size: int | None = None) -> Iterator[bytes]:
        """Yield the decoded body, each network read as it arrives (the default, #1898). A ``chunk_size``
        re-chunks: httpx then holds bytes until that many have arrived, which turns a token stream into bursts."""
        try:
            yield from self._raw.iter_bytes(chunk_size=chunk_size)
        except httpx.HTTPError as e:  # mid-stream: typed like every other failure here (#1902 review)
            raise _classify_httpx_error(self.endpoint, e) from e

    def iter_lines(self) -> Iterator[str]:
        """Yield decoded lines from the response stream.

        Used by :mod:`maxim.models.language.maxim_peer_backend` to parse
        server-sent events (``data: ...``) from a streaming chat-completion
        response. Httpx's ``iter_lines`` already strips the trailing
        newline; we pass-through. A mid-stream httpx failure (a dropped connection, a read the caller abandoned)
        raises the typed :class:`HTTPError` :func:`_classify_httpx_error` gives it, never a raw httpx error (#1902
        review: an abandoned stream counted as a backend error outside the typed taxonomy).
        """
        try:
            yield from self._raw.iter_lines()
        except httpx.HTTPError as e:
            raise _classify_httpx_error(self.endpoint, e) from e

    def close(self) -> None:
        try:
            self._raw.close()
        except Exception:  # pragma: no cover
            pass
        if self._stream_ctx is not None:
            try:
                self._stream_ctx.__exit__(None, None, None)
            except Exception:  # pragma: no cover
                pass
        if self._owns_client and self._client is not None:
            try:
                self._client.close()
            except Exception:  # pragma: no cover
                pass

    def __enter__(self) -> StreamingResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def stream_post(
    endpoint_name: str,
    path: str = "",
    *,
    context: RequestContext | None = None,
    headers: Mapping[str, str] | None = None,
    json: Any = None,
    content: bytes | None = None,
    timeout: TimeoutPolicy | float | None = None,
) -> StreamingResponse:
    """Issue a streaming POST against a registered endpoint.

    Wraps ``httpx.Client.stream`` so :class:`StreamingResponse` exposes the
    same ``iter_lines`` / ``iter_bytes`` / context-manager surface as
    :func:`fetch_url` callers get for non-streaming requests. The HTTP
    status is checked on stream open — non-2xx raises the same typed
    :class:`HTTPError` subclasses as :func:`post`, with the response body
    attached where the server returned one.

    Used by :class:`maxim.models.language.maxim_peer_backend._MaximPeerBackend`
    for streaming chat completions. Exactly one HTTP call; partial-stream
    failures mid-iteration surface as the typed :class:`HTTPError` (the
    iterators classify them), which the caller maps to a ``BackendError``.
    """
    _refuse_two_bodies(json, content)
    ep = _registry.get(endpoint_name)
    client = _registry.get_client(endpoint_name)
    final_headers = _build_headers(ep, context, headers)
    used_ctx = context or current_context() or new_request_context()
    timeout_obj = _resolve_timeout(ep, timeout)

    t0 = time.monotonic()
    try:
        stream_ctx = client.stream(
            "POST",
            path,
            headers=final_headers,
            json=json,
            content=content,
            timeout=timeout_obj,
        )
        raw = stream_ctx.__enter__()
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(endpoint_name, "error", elapsed_ms)
        log_structured(
            logger,
            logging.WARNING,
            event="http_request_failed",
            data={
                "endpoint": endpoint_name,
                "method": "POST",
                "request_id": used_ctx.request_id,
                "error": type(e).__name__,
                "latency_ms": round(elapsed_ms, 1),
                "stream": True,
            },
        )
        raise _classify_httpx_error(endpoint_name, e) from e

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(endpoint_name, raw.status_code, elapsed_ms)

    # Non-2xx on stream open: read the body (bounded) and raise a typed
    # error. Matches the shape of :func:`request`'s failure path so callers
    # can treat streaming + non-streaming failures uniformly.
    if raw.status_code >= 400:
        try:
            body = raw.read()
        except Exception:  # pragma: no cover — defensive
            body = b""
        try:
            stream_ctx.__exit__(None, None, None)
        except Exception:  # pragma: no cover — defensive
            pass
        err = _classify_status(endpoint_name, raw.status_code, raw.headers)
        if err is not None:
            err.response = Response(
                status=raw.status_code,
                headers=dict(raw.headers),
                content=body,
                elapsed_ms=elapsed_ms,
                endpoint=endpoint_name,
                request_id=used_ctx.request_id,
            )
            raise err

    level = logging.INFO if _http_trace_enabled() else logging.DEBUG
    log_structured(
        logger,
        level,
        event="http_request",
        data={
            "endpoint": endpoint_name,
            "method": "POST",
            "status": raw.status_code,
            "latency_ms": round(elapsed_ms, 1),
            "request_id": used_ctx.request_id,
            "agent_id": used_ctx.agent_id,
            "session_id": used_ctx.session_id,
            "lane": used_ctx.lane,
            "stream": True,
        },
    )

    return StreamingResponse(
        status=raw.status_code,
        headers=dict(raw.headers),
        endpoint=endpoint_name,
        request_id=used_ctx.request_id,
        _raw=raw,
        _client=client,
        _owns_client=False,
        _stream_ctx=stream_ctx,
    )


def _download_client(ep: HTTPEndpoint) -> httpx.Client:
    """One client per download (#921): a ``_StartClassBackend`` holds the download to the address class
    of its first dial on every direct hop; a configured proxy carries the URLs it covers."""
    return _checked_client(
        _StartClassBackend(),
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
        timeout=ep.timeouts.to_httpx(),
    )


def download_to_file(
    url: str,
    dest_path: Path | str,
    *,
    context: RequestContext | None = None,
    progress_hook: Callable[[int, int, int], None] | None = None,
    timeout: TimeoutPolicy | float | None = None,
    expected_bytes: int | None = None,
    headers: Mapping[str, str] | None = None,
    chunk_size: int = 1 << 16,
) -> int:
    """Stream ``url`` to ``dest_path``. Returns the number of bytes written.

    Atomic semantics mirror the pre-R1 ``urlretrieve`` behavior in
    ``maxim.models.download``: caller is responsible for ``.partial`` tmp
    paths + ``os.replace``. This function writes bytes only.

    ``progress_hook`` matches the legacy ``reporthook`` signature:
    ``hook(block_num, block_size, total_size)``. Called after each chunk.

    ``expected_bytes`` is advisory — if set, the final total is compared
    and :class:`HTTPError` is raised on mismatch with the partial file
    preserved for caller cleanup.
    """
    _ensure_external_endpoint()
    endpoint_name = _EXTERNAL_ENDPOINT
    ep = _registry.get(endpoint_name)
    # #921: a download stays in the address class of its FIRST dial (a public start is public on every
    # hop), checked by a per-download backend -- unless an env proxy carries it (the proxy wins, loudly).
    owned_client: httpx.Client | None = None
    final_headers = _build_headers(ep, context, headers)
    timeout_obj = _resolve_timeout(ep, timeout or TimeoutPolicy.long())

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    block_num = 0
    total_written = 0
    total_size = 0

    try:
        owned_client = _download_client(ep)
        client = owned_client
        with client.stream(
            "GET",
            url,
            headers=final_headers,
            timeout=timeout_obj,
            follow_redirects=True,
        ) as resp:
            if resp.status_code >= 400:
                err = _classify_status(endpoint_name, resp.status_code, resp.headers)
                if err is not None:
                    raise err
            cl = resp.headers.get("content-length") or "0"
            try:
                total_size = int(cl)
            except (ValueError, TypeError):
                total_size = 0

            with dest.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    total_written += len(chunk)
                    block_num += 1
                    if progress_hook is not None:
                        try:
                            progress_hook(block_num, len(chunk), total_size)
                        except Exception:  # pragma: no cover — defensive
                            pass
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(endpoint_name, "error", elapsed_ms)
        raise _classify_httpx_error(endpoint_name, e) from e
    finally:
        if owned_client is not None:
            owned_client.close()

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(endpoint_name, 200, elapsed_ms)

    if expected_bytes is not None and total_written != expected_bytes:
        raise HTTPError(
            endpoint_name,
            fix_hint=(f"Download size mismatch: got {total_written} bytes, expected {expected_bytes}"),
        )
    return total_written


# ─────────────────────────── Raw proxy forward ──────────────────────────


def raw_proxy_forward(
    url: str,
    method: str,
    *,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float = 60.0,
) -> Response:
    """Escape hatch for :mod:`runtime.leader_proxy` — forwards a request
    with caller-supplied headers verbatim (no sanitization, no X-Maxim-*
    injection) to an upstream URL.

    Used exclusively by the reverse-proxy path where client headers must
    be forwarded unchanged to the upstream llama-cpp-server. Do NOT use
    this for anything else — it bypasses the registry's safety net.
    """
    _ensure_external_endpoint()
    client = _registry.get_client(_EXTERNAL_ENDPOINT)
    t0 = time.monotonic()
    try:
        resp = client.request(
            method.upper(),
            url,
            headers=dict(headers),
            content=body,
            timeout=httpx.Timeout(float(timeout)),
        )
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(_EXTERNAL_ENDPOINT, "error", elapsed_ms)
        raise _classify_httpx_error(_EXTERNAL_ENDPOINT, e) from e

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(_EXTERNAL_ENDPOINT, resp.status_code, elapsed_ms)
    return Response(
        status=resp.status_code,
        headers=dict(resp.headers),
        content=resp.content,
        elapsed_ms=elapsed_ms,
        endpoint=_EXTERNAL_ENDPOINT,
        request_id=headers.get("X-Maxim-Request-Id", ""),
    )


def raw_proxy_forward_streaming(
    url: str,
    method: str,
    *,
    headers: Mapping[str, str],
    body: bytes | None,
    timeout: float = 60.0,
) -> StreamingResponse:
    """Streaming variant of :func:`raw_proxy_forward` for the leader proxy.

    Opens an httpx stream to the upstream URL and returns a
    :class:`StreamingResponse` whose :meth:`~StreamingResponse.iter_bytes`
    yields chunks as they arrive from the origin (its default ``chunk_size=None``;
    a size re-chunks into bursts, #1898).  The first byte is
    available as soon as the origin begins writing — the caller can start
    forwarding data to downstream clients immediately, preventing Cloudflare
    524 timeouts on long-inference requests.

    The caller **MUST** call :meth:`~StreamingResponse.close` when done
    (or exhaust the iterator to completion).  Used exclusively by
    :mod:`runtime.leader_proxy` — same escape-hatch rules as
    :func:`raw_proxy_forward`.
    """
    _ensure_external_endpoint()
    client = _registry.get_client(_EXTERNAL_ENDPOINT)
    timeout_obj = httpx.Timeout(
        connect=3.0,
        read=float(timeout),
        write=30.0,
        pool=5.0,
    )
    t0 = time.monotonic()
    try:
        stream_ctx = client.stream(
            method.upper(),
            url,
            headers=dict(headers),
            content=body,
            timeout=timeout_obj,
        )
        raw = stream_ctx.__enter__()
    except httpx.HTTPError as e:
        elapsed_ms = (time.monotonic() - t0) * 1000
        _metrics.record_request(_EXTERNAL_ENDPOINT, "error", elapsed_ms)
        raise _classify_httpx_error(_EXTERNAL_ENDPOINT, e) from e

    elapsed_ms = (time.monotonic() - t0) * 1000
    _metrics.record_request(_EXTERNAL_ENDPOINT, raw.status_code, elapsed_ms)
    return StreamingResponse(
        status=raw.status_code,
        headers=dict(raw.headers),
        endpoint=_EXTERNAL_ENDPOINT,
        request_id=headers.get("X-Maxim-Request-Id", ""),
        _raw=raw,
        _stream_ctx=stream_ctx,
    )


__all__ = [
    "ClientProxies",
    "configured_proxies",
    "sdk_client_proxies",
    # Redaction (#997)
    "url_origin",
    "redact_urls",
    "url_scrubbed",
    # Constants
    "MAX_HEADER_VALUE_LEN",
    "DEFAULT_POOL_PER_ENDPOINT",
    "PROTOCOL_VERSION",
    "DEFAULT_USER_AGENT",
    # Types
    "HTTPEndpoint",
    "TimeoutPolicy",
    "RequestContext",
    "Response",
    "StreamingResponse",
    # Exceptions
    "HTTPError",
    "HTTPTimeout",
    "HTTPConnectionError",
    "HTTPAuthError",
    "HTTPServerError",
    "HTTPClientError",
    "HTTPRateLimited",
    # Registry
    "register_endpoint",
    "get_endpoint",
    "is_registered",
    "close_all",
    # Context
    "set_context",
    "reset_context",
    "current_context",
    "new_request_context",
    "context_scope",
    "generate_request_id",
    # Requests
    "request",
    "get",
    "post",
    "fetch_url",
    "download_to_file",
    "raw_proxy_forward",
    "raw_proxy_forward_streaming",
    # Metrics
    "metrics_snapshot",
    "record_startup_phase",
]
