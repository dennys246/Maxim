"""Purpose-built backend for self-hosted Maxim peers (Plan 3 R2.5).

This backend replaces ``_OpenAIBackend`` for self-hosted peer traffic. The
single invariant that matters here is:

    ``_MaximPeerBackend.complete_with_usage()`` makes EXACTLY ONE HTTP call.

No repeated-call loop, no upstream cooldown, no empty-content fallback. If
the call fails, the backend raises a typed :class:`BackendError` subclass
and the :class:`LLMRouter`'s provider-fallback loop decides what to do
next. Adding a ``try: ... except: <call again>`` block anywhere in this
file re-introduces the 52-second fail-slow incident from 2026-04-12 and is
expressly forbidden — the Plan 3 CI invariant scans the file for the
pattern words (the only permitted match is the ``retry_after_s``
parameter name, which is the :class:`BackendOverloaded` constructor shape
fixed by Plan 2 R2b and cannot be renamed).

Design principles (see docs/plans/archive/llm_path_fast_failover.md for full
context):

- **Single HTTP call per call-site.** No internal repeat, no internal
  cooldown. The router handles failover.
- **Typed exceptions, not empty content.** Every failure raises a
  :class:`BackendError` subclass with a ``.fix_hint``. The router's
  ``_try_provider`` bridges ``except BackendOverloaded`` → provider
  cooldown without string-matching.
- **Uses utils/http.py exclusively.** No openai SDK, no raw httpx, no
  raw urllib. Registry-backed endpoints give us pool management,
  sanitized headers, X-Maxim-\\* propagation, and automatic metrics.
- **Streaming support.** Mid-stream failures raise :class:`BackendDown`
  — this is the intentional contract difference versus
  :class:`_OpenAIBackend._stream_response` which collects partial output.
  The router's fallback loop handles partial-stream aborts by failing
  over to a different provider. See architecture doc "Behaviors not
  obvious".
- **Shutdown-aware.** Checks :func:`is_shutdown_requested` before the
  HTTP call. In-flight streams are cancelled when the shared httpx
  client closes on process shutdown.
- **Multi-agent context propagation.** The ``request_context`` kwarg is
  normalised via the canonical
  :func:`maxim.models.language.types._normalize_request_context` shim
  (Plan 2 R2b). The resulting typed :class:`RequestContext` flows to
  ``utils/http.py``, which sets the ``X-Maxim-*`` headers on the
  outbound call. Since #1227 its ``agent_id`` is the BOUND one (never a
  request-dict key, ``"unattributed"`` when unbound) and the events carry
  the dispatch's ``role`` and the dict's code-path ``component`` beside it;
  the ``X-Maxim-Agent-Id`` header stays agent_id only (no reader of a role
  header exists, and a remote's header is untrusted text).

NOT this backend's job:

- Cost tracking (zero cost on self-hosted peers).
- PII redaction (self-infrastructure — the router's cloud-redaction
  filter is a no-op for self-hosted providers).
- Repeat-on-failure logic (router does this).
- Internal cooldown (router's ``ProviderState`` tracks it).
- Persisted credentials (``_get_api_key`` reads the env var directly).
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import ssl
import time
from collections.abc import Callable
from typing import Any, Mapping, NamedTuple

from maxim.utils.logging import log_swallowed_exception
from maxim.models.language.cancellation import is_shutdown_requested
from maxim.models.language.config import LLMConfig
from maxim.models.language.types import (
    INFERENCE_BROKEN_BACKOFF_S,  # noqa: F401  — re-exported for callers
    BackendAuthFailed,
    BackendContextOverflow,
    BackendDown,
    BackendError,
    BackendInferenceBroken,
    BackendModelMissing,
    BackendOverloaded,
    BackendTimeout,
    BUSY_MAX_PROGRESS_IDLE_S,
    LLMResponse,
)
from maxim.utils import http as _http
from maxim.utils.net import base_url_address_policy
from maxim.utils.http import (
    HTTPAuthError,
    HTTPClientError,
    HTTPConnectionError,
    HTTPEndpoint,
    HTTPError,
    HTTPRateLimited,
    HTTPServerError,
    HTTPTimeout,
    RequestContext,
    TimeoutPolicy,
)
from maxim.utils.logging import warn
from maxim.utils.net import validate_base_url
from maxim.utils.structured_logging import log_structured

logger = logging.getLogger(__name__)


# Stall-detector integration: register_byte_received is a registry probe
# called from the stream loop on every chunk arrival. Hoisted out of the
# loop (architecture review I5) and wrapped with a warn-once shim so a
# silently broken instrumentation surfaces in logs instead of silently
# re-introducing the bug class llm_call_registry exists to close.
_register_byte_received_warned: bool = False


def _register_byte_received_safe() -> None:
    global _register_byte_received_warned
    try:
        from maxim.runtime.llm_call_registry import register_byte_received

        register_byte_received()
    except Exception as exc:  # pragma: no cover — defensive
        if not _register_byte_received_warned:
            _register_byte_received_warned = True
            warn(
                "Stall registry instrumentation failed (further occurrences suppressed): %s",
                exc,
            )


# ─── Context overflow: the request's fault, not the provider's (#1369) ──
#
# Each server says "this prompt does not fit" in its own shape, and only the body tells it apart from any other
# 400. This is the one place that reads those shapes; everything downstream branches on the typed
# :class:`BackendContextOverflow`. vLLM carries no structured code, so its message is the only signal.
# Counts are ASCII digits, at most 9 of them: a hostile or broken body (a superscript digit, a 5000-digit number)
# must not raise a raw ValueError out of the typed contract. Each pattern gives (window, requested) or
# (requested, window); the third alternative states no numbers.
_OVERFLOW_WINDOW_FIRST = re.compile(
    r"maximum context length is ([0-9]{1,9}) tokens.{0,40}?(?:requested|request has) ([0-9]{1,9}) (?:input )?tokens",
    re.IGNORECASE | re.DOTALL,
)
_OVERFLOW_REQUESTED_FIRST = re.compile(
    r"prompt \(length ([0-9]{1,9})\) is longer than the maximum model length of ([0-9]{1,9})",
    re.IGNORECASE,
)
_OVERFLOW_WITHOUT_NUMBERS = re.compile(r"exceeds the available context size", re.IGNORECASE)


def _count(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value < 10**9 else None
    if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 9:
        return int(value)
    return None


def _overflow_counts_in(message: str) -> tuple[int | None, int | None] | None:
    match = _OVERFLOW_WINDOW_FIRST.search(message)
    if match is not None:
        return int(match.group(2)), int(match.group(1))
    match = _OVERFLOW_REQUESTED_FIRST.search(message)
    if match is not None:
        return int(match.group(1)), int(match.group(2))
    if _OVERFLOW_WITHOUT_NUMBERS.search(message):
        return None, None
    return None


def _context_overflow_counts(payload: object) -> tuple[int | None, int | None] | None:
    """``(requested_tokens, context_window)`` when ``payload`` is a context-overflow error body, else ``None``.

    The shapes: the leader proxy's admission gate (``code == "context_overflow"``, numbers as fields; ``requested``
    is the total it refused on, prompt + max_tokens + its safety overhead), the llama.cpp server (``type ==
    "exceed_context_size_error"``, prompt tokens and ``n_ctx`` as fields; older builds say "exceeds the available
    context size" with no numbers), llama-cpp-python (``code == "context_length_exceeded"``) and vLLM (no code; the
    error object sits at the top level), both of which state the numbers only in the message. An ``error`` that is a
    bare string is read as its message. Either count is ``None`` when the body does not carry it.
    """
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    inner = error if isinstance(error, dict) else {"message": error} if isinstance(error, str) else payload
    code, kind = inner.get("code"), inner.get("type")
    if code == "context_overflow":
        parts = [_count(inner.get(k)) for k in ("estimated_prompt_tokens", "max_tokens", "safety_overhead_tokens")]
        requested = sum(p or 0 for p in parts) if parts[0] is not None else None
        return requested, _count(inner.get("context_window"))
    if kind == "exceed_context_size_error":
        return _count(inner.get("n_prompt_tokens")), _count(inner.get("n_ctx"))
    message = inner.get("message")
    counts = _overflow_counts_in(message) if isinstance(message, str) else None
    if counts is not None:
        return counts
    if code == "context_length_exceeded":
        return None, None
    return None


_LEADER_CONFIG_REFUSAL_FIX = "The leader's config.json does not load: run `maxim doctor` on the leader and fix it."


def _is_leader_config_refusal(e: Any) -> bool:
    """Whether an HTTP error is the leader proxy's typed 503 for a config.json that does not load (D1): the leader
    answers but refuses, so it is not down. The one reading of that contract, for dispatch and the readiness probe."""
    from maxim.runtime.llm_server import CONFIG_JSON_UNLOADABLE_TYPE

    err_body = _json_body(getattr(e, "response", None))
    return (
        getattr(e, "status", None) == 503
        and isinstance(err_body, dict)
        and err_body.get("type") == CONFIG_JSON_UNLOADABLE_TYPE
    )


def _json_body(response: Any) -> object:
    """The decoded JSON body of an error response, or ``None`` when it has none or it is not JSON."""
    content = getattr(response, "content", None)
    if not content:
        return None
    try:
        return json.loads(content)
    except (ValueError, RecursionError):
        return None


# ─── Probe primitives (moved from runtime/llm_server.py) ─────────────────
#
# These are the actual probe implementations. ``health_check()`` calls them
# directly. Previously they lived in ``llm_server.py`` with lazy imports in
# both directions to avoid circular deps; moving them here eliminates the
# cycle entirely. ``ProbeResult`` stays in ``llm_server.py`` as the public
# type used by callers outside ``models/language/``.


def _leader_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def _build_probe_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + "/models" if base.endswith("/v1") else base + "/v1/models"


def _classify_probe_cause(exc: BaseException, fallback_detail: str) -> str:
    """Walk the ``__cause__`` chain looking for a socket-level error class."""
    cur: BaseException | None = exc
    seen = 0
    while cur is not None and seen < 6:
        if isinstance(cur, socket.gaierror):
            return "dns_fail"
        if isinstance(cur, ssl.SSLError):
            return "tls_error"
        if isinstance(cur, TimeoutError) or isinstance(cur, socket.timeout):
            return "timeout"
        if isinstance(cur, (ConnectionRefusedError, ConnectionResetError)):
            return "connection_refused"
        cur = cur.__cause__ or cur.__context__
        seen += 1
    return "other"


def _probe_once(url: str, api_key: str | None, timeout_s: float, *, strict: bool = False):
    """Single liveness probe attempt — ``GET /v1/models``.

    Specific-before-general ``except`` ordering — ``HTTPAuthError``
    before ``HTTPError`` — guarantees auth rejection is classified as
    ``auth_rejected`` rather than ``other``.
    """
    from maxim.runtime.llm_server import MODELS_UNREAD_TYPE, ProbeResult

    probe_url = _build_probe_url(url)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.monotonic()
    try:
        resp = _http.fetch_url(
            probe_url,
            method="GET",
            headers=headers,
            # #921: the probe carries the bearer key; a cleartext URL may only reach a private network
            address_policy=base_url_address_policy(url, allow_local=True),
            strict=strict,  # #1782: a strict provider's probe refuses the env proxy too
            timeout=_http.TimeoutPolicy(
                connect_s=min(timeout_s, 2.0),
                read_s=timeout_s,
                pool_s=timeout_s + 1.0,
            ),
        )
    except _http.HTTPAuthError as e:
        latency_ms = (time.monotonic() - start) * 1000
        return ProbeResult(url, "auth_rejected", f"HTTP {e.status}", round(latency_ms, 1))
    except _http.HTTPServerError as e:
        latency_ms = (time.monotonic() - start) * 1000
        body = _json_body(e.response)
        if e.status == 503 and isinstance(body, dict) and body.get("type") == MODELS_UNREAD_TYPE:
            # #1609: the leader proxy is up and its LLM server answers, but its model list was never read (the
            # generation lock is held): not a server error. Busy with progressing work, else loading.
            return _models_unread_outcome(url, api_key, strict, round(latency_ms, 1))
        return ProbeResult(url, "http_5xx", f"HTTP {e.status}", round(latency_ms, 1))
    except _http.HTTPClientError as e:
        latency_ms = (time.monotonic() - start) * 1000
        return ProbeResult(url, "other", f"HTTP {e.status}", round(latency_ms, 1))
    except _http.HTTPRateLimited as e:
        latency_ms = (time.monotonic() - start) * 1000
        return ProbeResult(url, "other", f"HTTP {e.status}", round(latency_ms, 1))
    except _http.HTTPTimeout:
        return ProbeResult(url, "timeout", f"{timeout_s}s", None)
    except _http.HTTPConnectionError as e:
        outcome = _classify_probe_cause(e, "connection failure")
        return ProbeResult(url, outcome, e.fix_hint or str(e), None)
    except _http.HTTPError as e:
        return ProbeResult(url, "other", f"{type(e).__name__}: {e.fix_hint}", None)
    except Exception as e:  # noqa: BLE001 — defensive catch-all
        return ProbeResult(url, "other", f"{type(e).__name__}: {e}", None)

    latency_ms = (time.monotonic() - start) * 1000
    return ProbeResult(url, "ok", f"HTTP {resp.status}", round(latency_ms, 1))


def _probe_stage2_readiness(
    url: str,
    api_key: str | None,
    model_name: str,
    timeout_s: float = 3.0,
    *,
    strict: bool = False,
):
    """Stage-2 readiness probe: micro-completion via ``POST /v1/chat/completions``."""
    from maxim.runtime.llm_server import ProbeResult

    base = url.rstrip("/")
    chat_url = base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model_name or "default",
        "messages": [{"role": "user", "content": "."}],
        "max_tokens": 1,
        "temperature": 0.0,
    }
    start = time.monotonic()
    try:
        resp = _http.fetch_url(
            chat_url,
            method="POST",
            headers=headers,
            json=body,
            address_policy=base_url_address_policy(url, allow_local=True),  # #921
            strict=strict,  # #1782
            timeout=_http.TimeoutPolicy(
                connect_s=min(timeout_s, 2.0),
                read_s=timeout_s,
                pool_s=timeout_s + 1.0,
            ),
        )
    except _http.HTTPAuthError as e:
        latency_ms = (time.monotonic() - start) * 1000
        return ProbeResult(url, "auth_rejected", f"stage2 HTTP {e.status}", round(latency_ms, 1))
    except _http.HTTPRateLimited as e:
        latency_ms = (time.monotonic() - start) * 1000
        return ProbeResult(url, "other", f"stage2 HTTP {e.status} (rate limited)", round(latency_ms, 1))
    except (_http.HTTPServerError, _http.HTTPClientError) as e:
        latency_ms = (time.monotonic() - start) * 1000
        if _is_leader_config_refusal(e):
            # The leader answered but refuses (D1). The detail carries its fix to every reader of the probe (doctor's
            # node row, `maxim peer test`, the lane log).
            return ProbeResult(url, "inference_broken", f"stage2: {_LEADER_CONFIG_REFUSAL_FIX}", round(latency_ms, 1))
        return ProbeResult(
            url, "inference_broken", f"stage2: {type(e).__name__} {getattr(e, 'status', '')}", round(latency_ms, 1)
        )
    except _http.HTTPTimeout:
        # Not a 4xx/5xx: the leader said nothing (#1609). ``health_check`` sends stage 2 only when the leader proxy
        # reported nothing in flight (or gave no evidence: an older leader, or a bare llama-cpp-server), so the 1-token
        # completion had no queue to wait in. A timeout then means a wedged leader, and it is still dropped
        # (``inference_broken``, owner decision 3). With requests in flight stage 2 is never sent (``busy``).
        log_structured(
            logger,
            logging.INFO,
            event="probe_stage2_timeout",
            data={"endpoint": url, "timeout_s": timeout_s},
        )
        return ProbeResult(url, "inference_broken", f"stage2: no answer within {timeout_s}s, nothing in flight", None)
    except _http.HTTPConnectionError as e:
        return ProbeResult(url, "inference_broken", f"stage2: {e.fix_hint or str(e)}", None)
    except _http.HTTPError as e:
        return ProbeResult(url, "inference_broken", f"stage2: {type(e).__name__}", None)
    except Exception as e:  # noqa: BLE001 — fallback safety
        log_structured(
            logger,
            logging.WARNING,
            event="probe_stage2_fallback",
            data={"endpoint": url, "reason": f"{type(e).__name__}: {e}"},
        )
        return ProbeResult(url, "ok", "stage1-ok (stage2 fallback)", None)

    latency_ms = (time.monotonic() - start) * 1000
    if resp.status == 200:
        return ProbeResult(url, "ok", "stage2 HTTP 200", round(latency_ms, 1))
    return ProbeResult(url, "inference_broken", f"stage2 HTTP {resp.status}", round(latency_ms, 1))


class _PingEvidence(NamedTuple):
    """What a leader proxy's ``/v1/debug/ping`` said, for the readiness gate (#1609). ``None`` = not reported."""

    llm_ready: bool | None
    in_flight: int | None
    in_flight_idle_s: float | None = None


_NO_PING_EVIDENCE = _PingEvidence(None, None, None)

# #1609 (fold): the ping is served by the proxy itself, so it needs no longer than this, whatever the caller's
# stage-1 second-attempt budget.
_PING_TIMEOUT_S = 3.0


def _probe_leader_ping(url: str, api_key: str | None, timeout_s: float, *, strict: bool = False) -> _PingEvidence:
    """Read the leader proxy's ``/v1/debug/ping`` (#1609): its ``llm_ready`` and ``in_flight`` (the proxy's
    ``_ProxyHandler.upstream_in_flight``), each only when well formed and only from a reply that names itself
    ``LeaderProxy``.

    Served by the proxy itself (keyed, like every proxy route; its upstream check is keyless), so it never queues
    behind a generation. Best effort: an older leader, a bare llama-cpp-server (404), a timeout or a malformed body is
    "no evidence", and the caller falls back to sending stage 2 as before.
    """
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = _http.fetch_url(
            _leader_root(url) + "/v1/debug/ping",
            method="GET",
            headers=headers,
            address_policy=base_url_address_policy(url, allow_local=True),  # #921: it carries the key
            strict=strict,  # #1782
            timeout=_http.TimeoutPolicy(connect_s=min(timeout_s, 2.0), read_s=timeout_s, pool_s=timeout_s + 1.0),
        )
        body = json.loads(resp.content or b"{}")
    except Exception as e:  # noqa: BLE001 — no evidence is the documented fallback, never a probe failure
        log_swallowed_exception(e, site="peer_backend.leader_ping", logger=logger, level=logging.DEBUG)
        return _NO_PING_EVIDENCE
    if not isinstance(body, dict) or body.get("service") != "LeaderProxy":
        return _NO_PING_EVIDENCE
    ready = body.get("llm_ready")
    in_flight = body.get("in_flight")
    idle = body.get("in_flight_idle_s")
    # ``bool`` is an ``int`` subclass: a JSON true/false is not a count or an age.
    count = in_flight if isinstance(in_flight, int) and not isinstance(in_flight, bool) and in_flight >= 0 else None
    idle_s = float(idle) if isinstance(idle, (int, float)) and not isinstance(idle, bool) and idle >= 0 else None
    return _PingEvidence(ready if isinstance(ready, bool) else None, count, idle_s)


def _busy_by_ping(ping: _PingEvidence) -> bool | None:
    """The wedge rule on a ping (owner decision 2026-12-05): True = in flight with upstream progress within
    ``BUSY_MAX_PROGRESS_IDLE_S`` (busy); False = in flight with no progress for longer (wedged); None = no evidence
    (nothing in flight, or a field missing or malformed)."""
    if not ping.in_flight or ping.in_flight_idle_s is None:
        return None
    return ping.in_flight_idle_s <= BUSY_MAX_PROGRESS_IDLE_S


def _models_unread_outcome(url: str, api_key: str | None, strict: bool, latency_ms: float | None):
    """Stage 1 got the proxy's typed ``models_unread`` 503 (#1609): ``busy`` when the ping shows progressing
    in-flight work, else ``loading``."""
    from maxim.runtime.llm_server import ProbeResult

    ping = _probe_leader_ping(url, api_key, _PING_TIMEOUT_S, strict=strict)
    if _busy_by_ping(ping):
        return ProbeResult(
            url,
            "busy",
            f"leader proxy reports {ping.in_flight} request(s) in flight; model list not read yet",
            latency_ms,
        )
    return ProbeResult(url, "loading", "leader proxy has not read its model list yet", latency_ms)


def _probe_readiness(url: str, api_key: str | None, model_name: str, *, strict: bool = False):
    """Stage 2 behind the leader proxy's ping (#1609, owner decision 3, design-review conditions 2 and 5, and the
    wedge rule of 2026-12-05).

    - ``llm_ready`` false: ``loading``, never ``ok``; no completion is sent.
    - requests in flight at the proxy, its upstream progressing within ``BUSY_MAX_PROGRESS_IDLE_S``: ``busy``, and
      NO stage-2 completion is sent. With ``--interrupt_requests False`` it would only queue behind them, and if it
      timed out here it would still wait upstream, holding one of the proxy's concurrency slots ahead of real work.
    - requests in flight but no upstream progress for longer: ``inference_broken``, still without a completion. An
      earlier probe abandoned on a wedged upstream holds the count, so the count alone would read ``busy`` forever.
    - otherwise (0 in flight, or no evidence: an older leader reports no ``in_flight_idle_s``, a bare
      llama-cpp-server no ping at all): the 1-token completion, as before; a timeout there stays
      ``inference_broken``, so a wedged leader is still dropped.
    """
    from maxim.runtime.llm_server import ProbeResult

    ping = _probe_leader_ping(url, api_key, _PING_TIMEOUT_S, strict=strict)
    if ping.llm_ready is False:
        return ProbeResult(url, "loading", "leader proxy reports its LLM server is not ready (llm_ready=false)", None)
    busy = _busy_by_ping(ping)
    if busy is not None:
        if busy:
            return ProbeResult(
                url,
                "busy",
                f"leader proxy reports {ping.in_flight} request(s) in flight, progress {ping.in_flight_idle_s:.0f}s "
                "ago; readiness probe not sent",
                None,
            )
        return ProbeResult(
            url,
            "inference_broken",
            f"leader proxy reports {ping.in_flight} request(s) in flight with no progress for "
            f"{ping.in_flight_idle_s:.0f}s (wedged); readiness probe not sent",
            None,
        )
    return _probe_stage2_readiness(url, api_key, model_name, strict=strict)


def _backend_trace_enabled() -> bool:
    """``MAXIM_BACKEND_TRACE=1`` bumps per-call logs from DEBUG to INFO."""
    return os.environ.get("MAXIM_BACKEND_TRACE", "").strip() in ("1", "true", "yes")


class _MaximPeerBackend:
    """OpenAI-compatible backend purpose-built for self-hosted Maxim peers.

    Selection is driven by :data:`maxim.runtime.lane_backends.BACKEND_CLASSES`.
    The default resolution for self-hosted URLs is ``"maxim_peer"`` →
    this class; cloud URLs stay on ``"openai"`` →
    :class:`_OpenAIBackend`.

    Instances are cached per-provider inside :class:`LLMRouter` — one
    endpoint gets registered with ``utils/http.py`` on first use and the
    registered name is reused for every subsequent call.
    """

    requires_prompt_formatting = False
    supports_model_override = True
    supports_streaming = True
    supports_tool_use = True
    # Plan 4 A.1: declare to the router that this backend wants the
    # request_context kwarg forwarded. Cloud backends
    # (_OpenAIBackend, _AnthropicBackend) do not set this flag, so the
    # router's capability-flag forwarding pattern only wires the kwarg
    # for self-hosted peer calls — avoids "unexpected keyword argument"
    # on cloud backends that don't accept it.
    supports_request_context = True

    def __init__(self, cfg: LLMConfig, provider_key: str = "maxim_peer") -> None:
        self.cfg = cfg
        self._provider_key = provider_key
        self._endpoint_name = f"peer-{provider_key}"
        self._endpoint_registered = False
        # R3 review fix: ``_MaximPeerBackend.for_url`` previously stored
        # the probe API key in ``os.environ["MAXIM_PEER_PROBE_KEY"]``
        # which races under concurrent probes (lane-A's key leaks into
        # lane-B's request). Instance-level override consulted by
        # ``_get_api_key`` first, which keeps the factory safe to call
        # from parallel code paths.
        self._api_key_override: str | None = None
        # Ground-truth model name as reported by the leader's ``/v1/models``
        # endpoint. Populated lazily on first successful call. llama-cpp-server
        # echoes the request's ``model`` field back unchanged in
        # ``/v1/chat/completions`` responses, so without this we'd surface the
        # requested name (e.g. ``claude-sonnet-4-6``) as the served name —
        # corrupting display AND cost tracking (CostTracker would apply
        # Anthropic Sonnet pricing for local Qwen inference). The discovery
        # call hits a registry-cached endpoint and never raises; failure leaves
        # the field empty and falls back to existing behaviour.
        self._served_model: str = ""
        # One-shot: don't re-probe ``/v1/models`` on every response if the
        # first attempt failed (avoids repeated network calls per request on
        # a leader that doesn't expose ``/v1/models``).
        self._served_model_discovery_attempted: bool = False

    # ─── Interface methods ──────────────────────────────────────────────

    def warmup(self) -> bool:
        """Validate auth + base URL + register the HTTP endpoint.

        Calling ``_ensure_endpoint_registered()`` here (rather than deferring
        it to the first ``complete_with_usage()`` call) surfaces DNS failures
        at startup where they're expected and visible, instead of on the first
        user-facing inference request where they produce a silent
        ``dispatch_exhausted`` with ``total_elapsed_ms~0.2ms``.  The
        ``_endpoint_registered`` flag ensures subsequent calls are a no-op.
        """
        if not self._get_api_key():
            return False
        if not self._ensure_endpoint_registered():
            return False
        self._try_discover_served_model()
        return True

    @property
    def served_model(self) -> str:
        """The model the leader is actually serving (from ``/v1/models``).

        Empty string until first successful discovery. Treat as advisory:
        callers fall back to the requested model name when this is empty.
        """
        return self._served_model

    def _try_discover_served_model(self) -> None:
        """Probe ``/v1/models`` once and cache ``data[0]['id']``.

        Best effort — any failure silently leaves ``_served_model`` empty so
        the existing requested-model-name path stays the fallback. Discovery
        is one-shot per backend instance (success or failure both flip the
        ``_served_model_discovery_attempted`` flag so we don't re-probe on
        every response); callers that need re-resolution after a leader model
        swap should construct a fresh backend (which happens on every router
        reload).
        """
        if self._served_model or self._served_model_discovery_attempted:
            return
        self._served_model_discovery_attempted = True
        served = self._served_model_id(self._get_json(_build_probe_url))
        if served:
            self._served_model = served

    def _get_json(self, url_for: Callable[[str], str]) -> Any:
        """GET ``url_for(base)`` with this backend's key and address policy; the parsed body, or ``None`` on
        any failure (callers treat every probe here as best effort)."""
        base = self._resolve_base_url()
        if not base:
            return None
        headers: dict[str, str] = {}
        api_key = self._get_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            resp = _http.fetch_url(
                url_for(base),
                method="GET",
                headers=headers,
                # #921: the same connect-time rule as inference, from the provider's allow_local
                address_policy=base_url_address_policy(
                    base, bool(self._provider_cfg().get("allow_local_endpoints", True))
                ),
                strict=self._strict_address_check(),  # #1782: the same proxy rule as inference
                timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=3.0, pool_s=4.0),
            )
            return json.loads(resp.content or b"{}")
        except Exception as e:  # noqa: BLE001 — every probe here is best effort; a down leader is routine
            log_swallowed_exception(e, site="peer_backend.get_json", logger=logger, level=logging.DEBUG)
            return None

    @staticmethod
    def _served_model_id(body: Any) -> str:
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            return ""
        served = data[0].get("id")
        return served if isinstance(served, str) else ""

    def probe_served_model(self) -> str:
        """A fresh ``/v1/models`` read, uncached ("" when it fails). Baseline floors B0 compares it with the
        id cached at first use to see a model swapped during a run."""
        return self._served_model_id(self._get_json(_build_probe_url))

    def probe_leader_disk_head(self) -> str | None:
        """The leader's ``/v1/debug/version`` git hash: the HEAD on its disk when asked (a leader that pulled
        but did not restart reads new), short and without a dirty flag. Never code identity. ``None`` when the
        probe fails or the leader reports none."""
        body = self._get_json(lambda base: _leader_root(base) + "/v1/debug/version")
        head = body.get("git_hash") if isinstance(body, dict) else None
        return head if isinstance(head, str) and head else None

    def unload(self) -> None:
        """The shared httpx client is registry-owned. Nothing to unload."""
        return None

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        stop: tuple[str, ...],
        system: str | None = None,
    ) -> str:
        """Legacy prompt-formatting path. Delegates to ``complete_with_usage``."""
        resp = self.complete_with_usage(
            system=system or "",
            user=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )
        return resp.content

    def complete_with_usage(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
        stop: tuple[str, ...] = (),
        model_override: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        thinking: dict[str, Any] | None = None,
        stream: bool = False,
        request_context: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> LLMResponse:
        """ONE HTTP call. Raises typed ``BackendError`` on failure."""
        if is_shutdown_requested():
            raise BackendDown(
                self._provider_key,
                fix_hint="Process shutdown requested before peer call",
            )

        # Plan 3.5 R4: cooperative cancellation checkpoint. If the
        # agent-level timeout in LLMWorker has fired while we were
        # waiting to execute, raise BackendDown immediately so the
        # router unwinds _inference_lock cleanly without queuing
        # another HTTP call.
        from maxim.utils.cancellation import is_cancelled

        if is_cancelled():
            raise BackendDown(
                self._provider_key,
                fix_hint="Request cancelled by caller before peer call",
            )

        # Ensure the endpoint is registered with utils/http. Lazy so a
        # backend that is created but never called doesn't touch the
        # registry (keeps startup cheap).
        if not self._ensure_endpoint_registered():
            raise BackendDown(
                self._provider_key,
                fix_hint="Peer endpoint has no valid base_url (SSRF check or missing config)",
            )

        # Plan 2 R2b canonical shim — the ONLY path from legacy dict to
        # typed RequestContext. Do not duplicate.
        from maxim.models.language.types import _normalize_request_context

        context = _normalize_request_context(request_context)

        model = self._resolve_model(model_override)
        payload = self._build_payload(
            system=system,
            user=user,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
            model=model,
            tools=tools,
            thinking=thinking,
        )

        t0 = time.monotonic()
        try:
            if stream:
                return self._stream_response(payload, context, model, t0)
            resp = _http.post(
                self._endpoint_name,
                path="/chat/completions",
                json=payload,
                context=context,
            )
        except HTTPError as e:
            raise self._typed_http_failure(e, model=model, context=context, start=t0) from e

        try:
            raw = resp.json()
        except Exception as e:
            self._log_failure("parse_error", e, context, t0)
            raise BackendInferenceBroken(
                self._provider_key,
                fix_hint=f"Peer returned non-JSON body: {type(e).__name__}",
            ) from e

        try:
            parsed = self._parse_llm_response(raw, model=model, start=t0)
        except BackendInferenceBroken as e:
            # _parse_llm_response raises for empty choices (context overflow,
            # model error, truncated body).  _log_failure must be called here
            # because _parse_llm_response has no access to context/t0 and
            # the exception propagates past the HTTP-error handlers above
            # without triggering any peer_backend_failed event otherwise.
            # This ensures the fix_hint ("prompt exceeded context length",
            # "non-JSON body", etc.) appears in JSONL alongside the http_request
            # so operators can diagnose without cross-referencing router logs.
            self._log_failure("inference_broken", e, context, t0)
            raise
        self._log_success(parsed, context, t0)
        return parsed

    def health_check(
        self,
        *,
        first_timeout_s: float = 0.8,
        retry_timeout_s: float = 2.5,
        enable_stage2: bool = True,
    ):
        """Two-stage probe. Returns a
        :class:`maxim.runtime.llm_server.ProbeResult`.

        Stage 1 (liveness): ``GET /v1/models`` with an aggressive first
        timeout. On any unreachable outcome, one re-attempt with a
        longer budget catches slow-starting leaders without slowing the
        happy path. Short-circuits on ``ok`` and ``auth_rejected`` —
        both mean the HTTP listener is alive.

        Stage 2 (readiness): a 1-token ``POST /v1/chat/completions`` to
        confirm the model is actually loaded and the chat endpoint is
        wired. Opt-out via ``enable_stage2=False`` for callers that only
        need liveness. It is gated on the leader proxy's ``/v1/debug/ping``
        (#1609, :func:`_probe_readiness`): ``loading`` when it reports its
        LLM not ready, ``busy`` (no completion sent) when it reports
        requests in flight.

        **Canonical probe entry point** for all Maxim peer URLs. Probe
        primitives (``_probe_once``, ``_probe_stage2_readiness``) live in
        this module.
        """
        import uuid

        from maxim.runtime.llm_server import ProbeResult

        # Probe path uses the raw base_url WITHOUT the SSRF check —
        # callers have already vetted the URL (operator typed it into
        # peer.yml, or it came from a trusted tier config). The SSRF
        # check only applies to actual LLM calls via
        # :meth:`_ensure_endpoint_registered`, which is reached via
        # :meth:`complete_with_usage` — not via :meth:`health_check`.
        # This keeps the probe surface compatible with test mocks that
        # patch ``_probe_once`` on non-DNS-resolvable fake hostnames.
        base_url = self._raw_base_url()
        if not base_url:
            return ProbeResult(
                url="",
                outcome="other",
                detail="missing base_url",
                latency_ms=None,
            )
        api_key = self._get_api_key() or None
        model_name = self._resolve_model(None)

        probe_id = uuid.uuid4().hex[:8]
        log_structured(
            logger,
            logging.INFO,
            event="probe_started",
            data={
                "probe_id": probe_id,
                "endpoint": base_url,
                "stage": "liveness",
                "cached": False,
                "provider": self._provider_key,
            },
        )

        stage1_start = time.monotonic()
        strict = self._strict_address_check()  # #1782: the probe refuses the proxy inference refuses
        result = _probe_once(base_url, api_key, first_timeout_s, strict=strict)
        if not result.is_reachable:
            result = _probe_once(base_url, api_key, retry_timeout_s, strict=strict)
        stage1_ms = round((time.monotonic() - stage1_start) * 1000, 1)

        if enable_stage2 and result.outcome == "ok":
            # #1609: gated on the leader proxy's ping, so stage 2 is never sent into a queue (``busy``)
            stage2 = _probe_readiness(base_url, api_key, model_name, strict=strict)
            log_structured(
                logger,
                logging.INFO,
                event="probe_completed",
                data={
                    "probe_id": probe_id,
                    "endpoint": base_url,
                    "stage": "both",
                    "outcome": stage2.outcome,
                    "liveness_ms": stage1_ms,
                    "readiness_ms": stage2.latency_ms,
                    "provider": self._provider_key,
                },
            )
            return stage2

        log_structured(
            logger,
            logging.INFO,
            event="probe_completed",
            data={
                "probe_id": probe_id,
                "endpoint": base_url,
                "stage": "liveness",
                "outcome": result.outcome,
                "liveness_ms": stage1_ms,
                "readiness_ms": None,
                "provider": self._provider_key,
            },
        )
        return result

    @classmethod
    def for_url(
        cls,
        url: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> "_MaximPeerBackend":
        """Lightweight factory for callers that only need
        :meth:`health_check` against a URL (no real LLMConfig).

        Used by :mod:`maxim.runtime.lane_backends._validate_remote_urls`
        and :mod:`maxim.doctor.checks` — places that probe a peer URL
        without holding a full router-scoped config.

        **Concurrency-safe:** R3 review fix. The earlier implementation
        wrote ``MAXIM_PEER_PROBE_KEY`` into ``os.environ`` which races
        across concurrent probes (lane-A's key leaked into lane-B's
        request under parallel validation). This version captures the
        key on the returned instance's ``_api_key_override`` so
        ``_get_api_key`` returns the correct value per-instance without
        touching global state. Safe to call from threads / doctor
        re-probe loops / future parallel validation paths.
        """
        import dataclasses as _dc

        cfg = _dc.replace(
            LLMConfig(),
            providers={
                "probe": {
                    "type": "maxim_peer",
                    "base_url": url,
                    # ``api_key_env`` is a fallback only; the real key is
                    # stored on the instance via ``_api_key_override``.
                    "api_key_env": "",
                    "model": model or "default",
                    "allow_local_endpoints": True,
                    "pricing_required": False,
                },
            },
        )
        instance = cls(cfg, provider_key="probe")
        instance._api_key_override = api_key
        return instance

    # ─── Private helpers ────────────────────────────────────────────────

    def _provider_cfg(self) -> dict[str, Any]:
        providers = getattr(self.cfg, "providers", {}) or {}
        raw = providers.get(self._provider_key, {})
        return raw if isinstance(raw, dict) else {}

    def _strict_address_check(self) -> bool:
        """The provider entry's ``strict_address_check`` (#1782): this backend's calls AND probes refuse every env
        proxy. Off by default, where ``NO_PROXY`` decides (D16)."""
        return _http.provider_strict_address_check(self._provider_cfg())

    def _get_api_key(self) -> str:
        # Per-instance override takes precedence so ``for_url(api_key=k)``
        # is safe under concurrent probes (no env-var race).
        if self._api_key_override is not None:
            return self._api_key_override
        cfg = self._provider_cfg()
        # A literal key on the provider entry (as the Anthropic/OpenAI backends accept): how a lane pointed at a
        # server this process spawned carries that server's key without writing it to the process env (#1314).
        if cfg.get("api_key"):
            return str(cfg["api_key"]).strip()
        env_key = str(cfg.get("api_key_env") or "MAXIM_PEER_API_KEY")
        return str(os.getenv(env_key, "")).strip()

    def _raw_base_url(self) -> str | None:
        cfg = self._provider_cfg()
        base = cfg.get("base_url")
        if not base:
            return None
        return str(base).strip()

    def _resolve_base_url(self) -> str | None:
        """Apply SSRF validation from :func:`maxim.utils.net.validate_base_url`."""
        raw = self._raw_base_url()
        if not raw:
            return None
        cfg = self._provider_cfg()
        allow_local = bool(cfg.get("allow_local_endpoints", True))  # self-hosted default
        validated = validate_base_url(raw, allow_local)
        if not validated:
            warn(
                "Blocked base_url for peer backend %s (SSRF protection)",
                self._provider_key,
            )
            return None
        return validated

    def _resolve_model(self, override: str | None) -> str:
        if override:
            return str(override)
        cfg = self._provider_cfg()
        return str(cfg.get("model") or getattr(self.cfg, "model", "") or "default")

    def _get_timeout_policy(self) -> TimeoutPolicy:
        cfg = self._provider_cfg()
        try:
            read_timeout = float(cfg.get("timeout_s", 300.0))  # a per-read bound, not a whole-request one (#1715)
        except (TypeError, ValueError):
            read_timeout = 300.0
        return TimeoutPolicy(
            connect_s=3.0,
            read_s=read_timeout,
            pool_s=read_timeout + 60.0,
        )

    def _ensure_endpoint_registered(self) -> bool:
        if self._endpoint_registered:
            return True
        base = self._resolve_base_url()
        if not base:
            return False
        # Capture snapshots so the auth_provider callable doesn't re-read
        # the provider config on every call (amortises the SSRF check).
        api_key = self._get_api_key()
        auth_provider: Any = None
        if api_key:

            def _provide_key(_captured: str = api_key) -> str:
                return _captured

            auth_provider = _provide_key

        from maxim.utils.net import base_url_address_policy

        provider_cfg = self._provider_cfg()
        policy = base_url_address_policy(base, bool(provider_cfg.get("allow_local_endpoints", True)))
        _http.register_endpoint(
            HTTPEndpoint(
                name=self._endpoint_name,
                base_url=base,
                default_headers={
                    "Content-Type": "application/json",
                    "User-Agent": _http.DEFAULT_USER_AGENT,
                },
                auth_provider=auth_provider,
                timeouts=self._get_timeout_policy(),
                internal=True,
                # #921: validate_base_url's rules, enforced on the address actually dialled
                address_policy=policy,
                # #1782: a provider entry may refuse every env proxy (NO_PROXY is honoured without it, D16)
                strict_address_check=self._strict_address_check(),
            )
        )
        self._endpoint_registered = True
        return True

    def _build_payload(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
        stop: tuple[str, ...],
        model: str,
        tools: list[dict[str, Any]] | None,
        thinking: dict[str, Any] | None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        if stop:
            payload["stop"] = list(stop)
        if tools:
            payload["tools"] = tools
        if thinking:
            payload["thinking"] = thinking
        return payload

    def _parse_llm_response(
        self,
        raw: dict[str, Any],
        *,
        model: str,
        start: float,
    ) -> LLMResponse:
        """Parse an OpenAI-compatible chat completion body.

        Raises :class:`BackendInferenceBroken` when ``choices`` is empty —
        this surfaces as a typed router exception so the provider gets a
        15-second cooldown window and the router tries the next provider.
        Returning an empty :class:`LLMResponse` silently would bypass the
        typed exception path entirely (no cooldown, no router-level
        re-dispatch, empty content propagates to the agent).
        """
        # Plan 3.5 R6 review: cancellation checkpoint AFTER the HTTP call
        # returned but BEFORE we do JSON parsing + return success. Closes
        # the race window in non-streaming where cancellation fired
        # mid-HTTP — the orphan completed the call but the caller already
        # gave up. Bailing here means we don't write success bookkeeping
        # via _note_provider_success for an abandoned request.
        from maxim.utils.cancellation import is_cancelled

        if is_cancelled():
            raise BackendDown(
                self._provider_key,
                fix_hint="Request cancelled by caller after peer call returned",
            )

        choices = raw.get("choices") or []
        if not choices:
            raise BackendInferenceBroken(
                self._provider_key,
                fix_hint=(
                    "Peer returned a completion with no choices — "
                    "model may be overloaded or the prompt exceeded context length"
                ),
            )
        content = ""
        stop_reason = ""
        if choices:
            first = choices[0] if isinstance(choices[0], dict) else {}
            msg = first.get("message") or {}
            content = str(msg.get("content") or "").strip()
            stop_reason = str(first.get("finish_reason") or "")

        usage = raw.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        uncached = max(0, input_tokens - cached) if input_tokens else 0

        # Served-model substitution: llama-cpp-server echoes the request's
        # ``model`` field unchanged, so ``raw.get("model")`` is NOT
        # authoritative. Prefer the leader-discovered ``_served_model``
        # (populated once during ``warmup()`` via ``/v1/models``) when
        # available; otherwise fall back to the upstream's echo (which may
        # come from a different upstream that doesn't echo), then to the
        # requested name. The ``EXACTLY one HTTP call`` invariant is
        # preserved — discovery happens in ``warmup()``, not here.
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self._served_model or str(raw.get("model") or model),
            latency_ms=(time.monotonic() - start) * 1000,
            provider=self._provider_key,
            stop_reason=stop_reason,
            cached_input_tokens=cached,
            uncached_input_tokens=uncached,
        )

    def _stream_response(
        self,
        payload: dict[str, Any],
        context: RequestContext,
        model: str,
        start: float,
    ) -> LLMResponse:
        """Stream a chat completion. ONE HTTP call, strict-fail on errors.

        Mid-stream failures raise :class:`BackendDown`. Unlike
        :class:`_OpenAIBackend._stream_response`, partial output is
        deliberately NOT returned — the router's failover loop handles
        re-dispatch against a different provider. See architecture doc
        "Behaviors not obvious".
        """
        payload_with_stream = {
            **payload,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        text_parts: list[str] = []
        input_tokens = 0
        output_tokens = 0
        cached = 0
        stop_reason = ""
        chunks_seen = 0
        saw_done = False

        log_structured(
            logger,
            logging.DEBUG,
            event="peer_stream_start",
            data={
                "provider": self._provider_key,
                "model": model,
                "request_id": context.request_id,
                "agent_id": context.agent_id,
                "role": context.role,
                "component": context.component,
                "session_id": context.session_id,
            },
        )

        try:
            with _http.stream_post(
                self._endpoint_name,
                path="/chat/completions",
                json=payload_with_stream,
                context=context,
            ) as response:
                for line in response.iter_lines():
                    # Stall-detector integration: update the registry's
                    # last_byte_at on EVERY arriving line, including PR #320
                    # TTFT keepalive frames (``: keepalive``) which are SSE
                    # comments filtered out by the data-line check below.
                    # The orchestrator's stall detector reads
                    # ``oldest_byte_silence_s`` to distinguish "call alive
                    # but slow" from "connection wedged" — keepalive bytes
                    # are exactly what make this distinction work.
                    # Module-level import was hoisted out of the loop and
                    # the silent-swallow is replaced by a warn-once flag
                    # (architecture review I5) so a silently-broken
                    # instrumentation surfaces in logs instead of
                    # re-introducing the bug class this module exists
                    # to close.
                    _register_byte_received_safe()
                    if not line:
                        continue
                    # httpx iter_lines strips trailing newline, does not
                    # strip the ``data: `` SSE prefix.
                    if line.startswith("data: "):
                        data = line[6:]
                    elif line.startswith("data:"):
                        data = line[5:]
                    else:
                        continue
                    if data.strip() == "[DONE]":
                        saw_done = True
                        break
                    chunk = self._stream_chunk(data, model=model, context=context, start=start)
                    chunks_seen += 1
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        input_tokens = int(usage.get("prompt_tokens") or input_tokens)
                        output_tokens = int(usage.get("completion_tokens") or output_tokens)
                        details = usage.get("prompt_tokens_details") or {}
                        if isinstance(details, dict):
                            cached = int(details.get("cached_tokens") or cached)
                    choices = chunk.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            text_parts.append(str(text))
                        fr = choices[0].get("finish_reason")
                        if fr:
                            stop_reason = str(fr)
                    if is_shutdown_requested():
                        raise BackendDown(
                            self._provider_key,
                            fix_hint="Process shutdown requested during stream",
                        )
                    # Plan 3.5 R4: cooperative cancellation checkpoint
                    # between SSE chunks. The agent-level timeout in
                    # LLMWorker may have fired while we were generating;
                    # unwind now rather than accumulating more partial
                    # output that will be discarded.
                    from maxim.utils.cancellation import is_cancelled

                    if is_cancelled():
                        raise BackendDown(
                            self._provider_key,
                            fix_hint="Request cancelled by caller during stream",
                        )
        except HTTPError as e:
            # A mid-stream read failure from httpx surfaces here as HTTPConnectionError; an error status on open as
            # the matching HTTPError subclass. A BackendError raised in the loop is already typed and passes through.
            raise self._typed_http_failure(e, model=model, context=context, start=start) from e

        if not saw_done and not stop_reason and chunks_seen:
            # #1609 fold 4: a stream that ends without ``[DONE]`` and without a ``finish_reason`` was cut short (a
            # proxy cut, an upstream failure, a network drop), so its partial content is not a reply. A
            # ``finish_reason`` chunk means the server finished the reply even if it sends no ``[DONE]`` (older native
            # llama.cpp ``llama-server`` builds); a cut mid-generation carries none. llama-cpp-python sends ``[DONE]`` at every normal
            # end (llama_cpp/server/app.py::get_event_publisher, 0.3.36: ``await inner_send_chan.send(dict(data=
            # "[DONE]"))`` after the chunk loop); OpenAI-compatible servers (vLLM, OpenAI) do too. A stream with no
            # data line at all stays ``empty_stream`` below.
            err = BackendDown(
                self._provider_key,
                fix_hint=f"Peer stream ended without [DONE] or a finish_reason after {chunks_seen} chunk(s): truncated (model={model})",
            )
            self._log_failure("stream_truncated", err, context, start)
            raise err
        content = "".join(text_parts).strip()
        if not content:
            # Empty stream with no error is still a failure for this
            # backend's strict contract. Cloud backends treat this as
            # "try next provider"; we surface it the same way via
            # BackendDown so the router falls over. R3 review fix: emit
            # a per-call WARN before raising so the empty-stream case
            # is visible outside the aggregated dispatch WARN.
            err = BackendDown(
                self._provider_key,
                fix_hint=f"Peer streamed zero content (upstream likely broken, model={model})",
            )
            self._log_failure("empty_stream", err, context, start)
            raise err

        uncached = max(0, input_tokens - cached) if input_tokens else 0
        elapsed_ms = (time.monotonic() - start) * 1000
        log_structured(
            logger,
            logging.DEBUG,
            event="peer_stream_complete",
            data={
                "provider": self._provider_key,
                "model": model,
                "request_id": context.request_id,
                "chunks": chunks_seen,
                "latency_ms": round(elapsed_ms, 1),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                # CC12: standard-name token telemetry on JSONL emissions.
                "cached_tokens": cached,
            },
        )

        # Served-model substitution: streaming chunks don't carry an
        # authoritative model name (chunks just echo the request payload).
        # Prefer leader-discovered ``_served_model`` (populated once during
        # ``warmup()`` via ``/v1/models``) so display + cost tracking see
        # ground truth instead of the requested name. The ``EXACTLY one
        # HTTP call`` invariant is preserved — discovery happens in
        # ``warmup()``, not here.
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=self._served_model or model,
            latency_ms=elapsed_ms,
            provider=self._provider_key,
            stop_reason=stop_reason,
            cached_input_tokens=cached,
            uncached_input_tokens=uncached,
        )

    def _stream_chunk(
        self,
        data: str,
        *,
        model: str,
        context: RequestContext,
        start: float,
    ) -> dict[str, Any]:
        """One SSE ``data:`` payload as a JSON object, or a typed raise. Never partial output as success.

        A malformed chunk mid-stream is a broken peer: do NOT silently accept partial output. R3 review fix: emit a
        per-call ``peer_backend_failed`` WARN before raising so the operator sees the malformed-chunk signal in the
        per-call log, not just in the router's aggregated ``dispatch_exhausted`` line. A chunk that is JSON but not an
        object is malformed the same way, and a chunk carrying a truthy ``error`` is the server ending the generation in a
        failure (#1370): it raises :class:`BackendContextOverflow` when the error is an overflow, else
        :class:`BackendDown`, and the text streamed before it is discarded.
        """
        try:
            chunk = json.loads(data)
        except (ValueError, RecursionError) as parse_exc:
            err: BackendError = BackendDown(
                self._provider_key,
                fix_hint=f"Peer streamed non-JSON chunk (broken upstream, model={model}): {type(parse_exc).__name__}",
            )
            self._log_failure("malformed_chunk", err, context, start)
            raise err from parse_exc
        if not isinstance(chunk, dict):
            err = BackendDown(
                self._provider_key,
                fix_hint=f"Peer streamed a JSON chunk that is not an object (broken upstream, model={model})",
            )
            self._log_failure("malformed_chunk", err, context, start)
            raise err
        if not chunk.get("error"):
            return chunk
        counts = _context_overflow_counts(chunk)
        if counts is not None:
            err = BackendContextOverflow(self._provider_key, requested_tokens=counts[0], context_window=counts[1])
            self._log_failure("context_overflow", err, context, start)
            raise err
        err = BackendDown(
            self._provider_key,
            fix_hint=f"Peer streamed an error chunk mid-stream (model={model}); its partial text was discarded",
        )
        self._log_failure("error_chunk", err, context, start)
        raise err

    def _typed_http_failure(
        self,
        e: HTTPError,
        *,
        model: str,
        context: RequestContext,
        start: float,
    ) -> BackendError:
        """Log a failed call and return the typed :class:`BackendError` for its :class:`HTTPError`.

        The one mapping for the buffered and the streamed call, specific-before-general (an auth error must never
        read as anything else). A 404 on ``/v1/chat/completions`` with a model body means the listener is alive but
        the requested model is not loaded. A 400 or 413 whose body is a context overflow becomes
        :class:`BackendContextOverflow` (#1369), so the router does not cool down a healthy provider. The generic
        catch-all keeps ``status`` and ``fix_hint`` for the router.
        """
        key = self._provider_key
        if isinstance(e, HTTPAuthError):
            self._log_failure("auth_rejected", e, context, start)
            return BackendAuthFailed(key, status=e.status)
        if isinstance(e, HTTPRateLimited):
            self._log_failure("overloaded", e, context, start)
            return BackendOverloaded(
                key,
                status=e.status,
                retry_after_s=e.retry_after_s,
                suggested_peer=e.suggested_peer,
                queue_depth=self._parse_queue_depth(e.response.headers if e.response is not None else None),
            )
        if isinstance(e, HTTPClientError):
            if e.status == 404:
                self._log_failure("model_missing", e, context, start)
                return BackendModelMissing(key, status=e.status, requested_model=model)
            counts = _context_overflow_counts(_json_body(e.response)) if e.status in (400, 413) else None
            if counts is not None:
                self._log_failure("context_overflow", e, context, start)
                return BackendContextOverflow(
                    key, status=e.status, requested_tokens=counts[0], context_window=counts[1]
                )
            self._log_failure("client_error", e, context, start)
            return BackendError(key, status=e.status, fix_hint=e.fix_hint)
        if isinstance(e, HTTPServerError):
            if _is_leader_config_refusal(e):
                # The leader answers but refuses: its config.json does not load (D1). Not "not responding".
                refused = BackendError(key, status=e.status, fix_hint=_LEADER_CONFIG_REFUSAL_FIX)
                self._log_failure("leader_config_unloadable", refused, context, start)  # its fix, not the 503's
                return refused
            self._log_failure("down", e, context, start)
            return BackendDown(key, status=e.status)
        if isinstance(e, HTTPTimeout):
            elapsed_s = time.monotonic() - start
            self._log_failure("timeout", e, context, start)
            return BackendTimeout(key, elapsed_s=elapsed_s)
        if isinstance(e, HTTPConnectionError):
            self._log_failure("down", e, context, start)
            return BackendDown(key)
        self._log_failure("generic_http_error", e, context, start)
        return BackendError(key, status=e.status, fix_hint=e.fix_hint)

    @staticmethod
    def _parse_queue_depth(headers: Mapping[str, str] | None) -> int:
        if not headers:
            return 0
        raw = headers.get("X-Maxim-Queue-Depth") or headers.get("x-maxim-queue-depth")
        if not raw:
            return 0
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def _log_success(
        self,
        resp: LLMResponse,
        context: RequestContext,
        start: float,
    ) -> None:
        level = logging.INFO if _backend_trace_enabled() else logging.DEBUG
        log_structured(
            logger,
            level,
            event="peer_backend_call",
            data={
                "provider": self._provider_key,
                "model": resp.model,
                "status": 200,
                "latency_ms": round(resp.latency_ms, 1),
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                # CC12: standard-name token telemetry on JSONL emissions.
                "cached_tokens": resp.cached_input_tokens,
                "request_id": context.request_id,
                "agent_id": context.agent_id,
                "role": context.role,
                "component": context.component,
                "session_id": context.session_id,
                "lane": context.lane,
            },
        )

    def _log_failure(
        self,
        outcome: str,
        exc: Exception,
        context: RequestContext,
        start: float,
    ) -> None:
        elapsed_ms = (time.monotonic() - start) * 1000
        log_structured(
            logger,
            logging.WARNING,
            event="peer_backend_failed",
            data={
                "provider": self._provider_key,
                "error": type(exc).__name__,
                "outcome": outcome,
                "status": getattr(exc, "status", None),
                "fix_hint": getattr(exc, "fix_hint", "") or str(exc),
                "latency_ms": round(elapsed_ms, 1),
                "request_id": context.request_id,
                "agent_id": context.agent_id,
                "role": context.role,
                "component": context.component,
                "session_id": context.session_id,
                "lane": context.lane,
            },
        )


__all__ = ["_MaximPeerBackend"]
