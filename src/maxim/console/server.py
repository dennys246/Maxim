"""FastAPI app for ``maxim serve`` — the Console backend + facade contract.

Binds **127.0.0.1 only** under ``maxim serve`` (it holds keys and can
run/configure Maxim; a device EMBEDDER that binds its own interface must admit
its advertised origin via ``build_app(extra_trusted_origins=…)`` and hand the
owner the ``device_console_handoff`` URL — see the device-handoff block), and is
**bearer-authenticated, always on, fail-closed** (see the auth block): every
``/api/*`` route, ``/docs``, ``/openapi.json`` and ``/ws`` requires the
console token (``~/.config/maxim/console_token``, printed by ``maxim serve``
as a ``#token=`` URL; ``--show-token`` / ``--rotate-token``). Exempt: the
static UI shell and ``GET /api/hello``. It also carries a browser-relay guard
(see the trust-guard block): every request's Host must be loopback or a
``console.allowed_origins`` host (DNS rebinding), and state-changing requests
plus ``/ws`` upgrades that carry a browser Origin must carry a trusted one
(CSRF) — auth authenticates the CALLER; the guard still constrains what a
page in an authenticated operator's browser can relay. A hosted deployment — one anonymous
visitor per throwaway machine behind an authenticating proxy — keeps both
properties and adds **sandbox mode** (``MAXIM_CONSOLE_SANDBOX=1``, see the
``_refuse_in_sandbox`` block), which closes the surfaces that act on the host
rather than on the agent. Three surfaces:

* ``/api/*`` — the JSON facade. Most routes front ``api.py`` verbs and seams
  (``/api/models``, ``/api/diagnose``, ``/api/probe``, ``/api/setup/*``,
  ``/api/recall``, ``/api/run``); ``/api/identity``, ``/api/hello`` and
  ``/api/pair/*`` describe and sign in to this server. **Console-only, not
  ``api.py`` verbs:** the read-only history routes ``/api/runs*`` and
  ``/api/health*`` (contract 0.6.0), which read run artefacts through
  ``console/run_store.py`` (a security boundary — never
  ``utils/paths.resolve_run_dir``) and the console's own health log. All shapes
  are Pydantic models in the OpenAPI the maxim-pulse kit generates its
  ``FacadeClient`` from.
* ``/ws`` — the EventClient stream (the EVENT seam, LIVE —
  [reachy_app_maxim_seams.md] § EVENT): ``sim_log`` records bridged via
  ``register_sim_sink`` into per-connection bounded queues (drop-oldest +
  a ``dropped`` meta-event), filtered per client by ``SubscribeFrame``,
  correlated to runs by ``run_id`` + ``run`` lifecycle events. NOT built on
  ``api.on()`` — that stays the embedder-SDK surface.
* ``/`` — the static Console bundle (resolved from ``--ui-dist`` / config).

**FastAPI is justified specifically by the OpenAPI auto-emit** (the cross-repo
contract); that is why this is not stdlib like ``leader_proxy``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import math
import logging
import secrets
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from urllib.parse import urlsplit

import uvicorn
from uvicorn.main import STARTUP_FAILURE
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from maxim.console.schemas import (
    ActionPage,
    CampaignInfo,
    CampaignsResponse,
    CloudSetupRequest,
    ConsoleEvent,
    DegradedResponse,
    DiagnoseResponse,
    DiagnoseSection,
    HealthResponse,
    HelloResponse,
    IdentityResponse,
    MeshSetupRequest,
    ModelInfoWire,
    ModelsResponse,
    PairClaimRequest,
    PairClaimResult,
    PairRequestAccepted,
    PlatformWire,
    ProbeRequest,
    ProbeResult,
    RecallResponse,
    RunAccepted,
    RunPage,
    RunReport,
    RunRequest,
    SeamStatus,
    SetupResult,
    SubscribeFrame,
)
from maxim.console.ui_bundle import (
    CONSOLE_CONTRACT_VERSION,
    check_ui_contract,
    packaged_ui_dist,
    resolve_ui_dist,
)
from maxim.exceptions import AdventureStillEnding, StopStillPending
from maxim.utils.cancellation import clear_stop_request, current_stop, request_stop
from maxim.utils.deadline import Deadline
from maxim.utils.net import redact_urls, url_scrubbed

logger = logging.getLogger(__name__)

_STOP_REPORT_RESERVE_S = 0.5  # the lifespan waits this long past the drain's deadline before calling it an overrun

# Set by build_app so /api/identity and the /ws hello can report the bundle
# that is ACTUALLY being served, not one re-derived after the fact.
_SERVED_UI_DIST: tuple[Path | None, str] = (None, "none")

_HEARTBEAT_INTERVAL_S = 15.0
_NOT_IMPLEMENTED = "Seam not yet implemented (Phase 1) — shape is contract-complete for type-gen."

# The wizard's "2-3 curated ▾ / Advanced" picker: profiles flagged ``curated`` are
# surfaced by default; the rest live under Advanced. This is the single editable
# curation point — a small span of fast-local / capable-local / flagship-cloud.
# Edit freely; unknown names are simply never marked curated.
_CURATED_PROFILES: frozenset[str] = frozenset(
    {
        "gemma-2b-it",  # tiny — Pi / low-RAM
        "llama-3-8b-instruct",  # capable local default
        "claude-sonnet-4-6",  # flagship cloud
    }
)

# Committed OpenAPI snapshot — the cross-repo contract artifact. maxim-pulse
# generates its FacadeClient from this file (no running server needed); a pytest
# freshness check fails if it drifts from build_app().openapi(). Refresh with
# `maxim serve --dump-openapi`.
_OPENAPI_SNAPSHOT = Path(__file__).parent / "openapi.json"


def openapi_schema() -> dict[str, Any]:
    """The canonical OpenAPI schema (from the app with no static bundle mounted)."""
    return build_app(None).openapi()


api = APIRouter(prefix="/api", tags=["facade"])


# ── sandbox mode ─────────────────────────────────────────────────────────────
#
# `maxim serve` is localhost-only and bearer-authenticated (the auth block
# below): it holds keys and can reconfigure Maxim, so the console token is
# what stands between any caller and that capability. A hosted sandbox (one
# anonymous visitor per throwaway machine, an authenticating proxy in front)
# keeps the binding but runs WITHOUT engine auth — the proxy owns the edge,
# see the tail of this block — and three surfaces are unsafe for a
# stranger even behind a proxy, because they act on the HOST rather than on
# the agent: `/api/probe` with a `url` dials an arbitrary address with an
# arbitrary bearer and echoes latency + detail (server-side request forgery),
# `/api/setup/mesh` repoints the LLM lane at a caller-controlled URL and
# PERSISTS it, and `/api/diagnose` renders the resolved configuration —
# key BYTES are redacted (`doctor/checks.py::_is_secret_field`), but paths,
# env names, IPs and fix hints are a recon surface.
# Sandbox mode closes exactly those, refuses `/ws` upgrades from origins the
# operator did not list, and caps the size of a run input. It is the
# `console.sandbox` / `console.allowed_origins` / `console.max_input_chars`
# config keys (env forms `MAXIM_CONSOLE_SANDBOX` etc., resolved by the loader
# like every other console setting), read ONCE at `build_app` and carried on
# `app.state.sandbox` — a request cannot flip it. Sandbox mode is ALSO the one
# state where the engine's bearer auth (auth block below) is OFF: a sandbox
# visitor is anonymous BY DESIGN and the authenticating proxy in front owns
# the edge, so demanding a token would only relocate the proxy's job into the
# engine. Corollary (audit C3): under sandbox, closing or brokering
# `setup/cloud` — deliberately half-open here so the BYO-key wizard works —
# remains the BROKER's responsibility, not this module's.
_SANDBOX_ENV = "MAXIM_CONSOLE_SANDBOX"
_SANDBOX_ORIGINS_ENV = "MAXIM_CONSOLE_ALLOWED_ORIGINS"
_SANDBOX_MAX_INPUT_ENV = "MAXIM_CONSOLE_MAX_INPUT_CHARS"
_SANDBOX_DEFAULT_MAX_INPUT_CHARS = 16_000
_SANDBOX_REFUSAL = (
    "Closed in sandbox mode: this surface acts on the host (network or persisted "
    "configuration) rather than on the agent, so it is not offered to sandbox visitors."
)


@dataclasses.dataclass(frozen=True)
class _SandboxPolicy:
    allowed_origins: frozenset[str]
    max_input_chars: int


_DEFAULT_PORTS = {"http": 80, "https": 443, "ws": 80, "wss": 443}


def _canonical_origin(raw: str) -> str | None:
    """Canonical ``scheme://host[:port]`` for an Origin-shaped string, or None.

    Lowercased, trailing ``/`` stripped, and a DEFAULT port (``:80`` http/ws,
    ``:443`` https/wss) dropped — browsers omit default ports from the Origin
    header, so a listed ``https://x:443`` would otherwise never match the
    ``https://x`` a browser actually sends. Anything that is not a bare
    origin — no scheme (a bare hostname), a path/query/fragment, credentials,
    an unparsable port — returns None: it could never equal a browser Origin,
    so treating it as valid would silently half-apply (review fold; the
    scheme is NOT restricted to http(s) — a packaged native shell may send
    e.g. ``capacitor://localhost``).
    """
    s = (raw or "").strip().rstrip("/").lower()
    if not s:
        return None
    try:
        parts = urlsplit(s)
        port = parts.port  # raises ValueError on a malformed port
    except ValueError:
        return None
    host = parts.hostname
    if not parts.scheme or not host or parts.path or parts.query or parts.fragment or "@" in parts.netloc:
        return None
    if port is not None and port == _DEFAULT_PORTS.get(parts.scheme):
        port = None
    hostpart = f"[{host}]" if ":" in host else host  # re-bracket IPv6
    return f"{parts.scheme}://{hostpart}" + (f":{port}" if port is not None else "")


def _canonical_origin_list(
    raw_entries: Any, *, source: str = f"config: console.allowed_origins (env: {_SANDBOX_ORIGINS_ENV})"
) -> frozenset[str]:
    """Canonicalize a trusted-origins list, LOUDLY refusing junk.

    A malformed entry (bare hostname, path, bad port) can never match a
    browser Origin, and its host may or may not derive — the half-applied
    state is the hardest to debug (Host guard relaxed, Origin guard still
    refusing the operator's own UI). Same philosophy as the sandbox cap
    below: an info log is not a signal anyone reads — fail at build time.
    ``source`` names the surface the operator must fix (review fold: an
    embedder passing a junk kwarg must not be told to edit a config key it
    never touched).
    """
    canonical: set[str] = set()
    for raw in raw_entries or ():
        if not raw:
            continue
        c = _canonical_origin(raw)
        if c is None:
            from maxim.runtime.config_loader import ConfigurationError

            raise ConfigurationError(
                f"{source}: entry {raw!r} is not an origin — expected scheme://host[:port], no path"
            )
        canonical.add(c)
    return frozenset(canonical)


def _sandbox_policy() -> _SandboxPolicy | None:
    """Resolve the sandbox switch and its two knobs through the config loader.

    Returns ``None`` (the default, byte-identical localhost behaviour) unless
    ``console.sandbox`` resolves true. Malformed values are the loader's
    ``ConfigurationError`` — raised at build time, never a silent fallback.
    """
    if not _resolve("console.sandbox", None):
        return None
    origins = _canonical_origin_list(_resolve("console.allowed_origins", None))
    if not origins:
        # Loud, like a bad cap: a sandbox whose UI can never open /ws is the
        # vacuous guard inverted (everything refused), and an info log is
        # not a signal anyone reads.
        from maxim.runtime.config_loader import ConfigurationError

        raise ConfigurationError(
            "config: console.allowed_origins must list at least one origin when console.sandbox is on "
            f"(env: {_SANDBOX_ORIGINS_ENV})"
        )
    cap = int(_resolve("console.max_input_chars", None) or _SANDBOX_DEFAULT_MAX_INPUT_CHARS)
    return _SandboxPolicy(allowed_origins=origins, max_input_chars=cap)


def _sandbox_of(app: Any) -> _SandboxPolicy | None:
    return getattr(app.state, "sandbox", None)


def _refuse_in_sandbox(request: Request) -> None:
    """FastAPI dependency: 403 on the host-acting surfaces when sandboxed."""
    if _sandbox_of(request.app) is not None:
        raise HTTPException(status_code=403, detail=_SANDBOX_REFUSAL)


# ── trust guard (Host / Origin) ──────────────────────────────────────────────
#
# 127.0.0.1-only is a statement about who can CONNECT, not about who can make
# the operator's browser connect FOR them. Two browser-relayed attack classes
# reach a loopback bind: a page in the operator's browser firing cross-origin
# "simple" POSTs at localhost (CSRF — Starlette parses a JSON body regardless
# of Content-Type, so no preflight protects the mutating routes), and a page
# on an attacker DNS name that re-resolves to 127.0.0.1 (DNS rebinding), which
# sidesteps same-origin entirely and arrives with Host: attacker.example.
# This guard closes both while adding NO authentication:
#   * every request's Host must be a loopback name or a host drawn from
#     console.allowed_origins — a rebinding name fails this;
#   * a state-changing request that CARRIES a browser Origin must carry a
#     loopback origin or one listed in console.allowed_origins — a CSRF page
#     fails this. Requests without an Origin (curl, the CLI, native clients)
#     pass: this is browser-relay protection, not authentication.
# `console.allowed_origins` thereby graduates from a sandbox-only knob to the
# general "non-local origins I trust" list; deliberate remote exposure (the
# tunnel) lists its public origin here. The one code-level feeder is
# `build_app(extra_trusted_origins=…)` — a device embedder admitting its own
# LAN bind (decision A9; refused under sandbox mode, where auth is off). Bearer auth (the auth block below)
# authenticates the CALLER; this guard still constrains what a page in an
# authenticated operator's own browser can be made to relay — defense in
# depth, not redundancy (docs/plans/deferred/console_tunnel_hardening.md, decision
# A8). Resolved ONCE at build_app and carried on ``app.state.trust`` — a
# request cannot flip it.

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# Starlette's TestClient default base_url is http://testserver — allowed ONLY
# while pytest is running (PYTEST_CURRENT_TEST is set by the runner for the
# duration of each test), mirroring how Django injects "testserver" in
# setup_test_environment() rather than production ALLOWED_HOSTS. Never in
# production: "single-label names aren't on public DNS" does not hold against
# a hostile LAN resolver (rogue Wi-Fi DHCP), which could rebind it (review
# fold — both lenses).
_TEST_HOSTS = frozenset({"testserver"})
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_HOST_REFUSAL = (
    "Refused: unrecognized Host header (DNS-rebinding guard). The console answers loopback "
    "hosts and the hosts of console.allowed_origins only."
)
_ORIGIN_REFUSAL = (
    "Refused: this browser origin may not make state-changing console requests (cross-site "
    "request guard). Loopback origins are trusted; list others in console.allowed_origins."
)
_CONTENT_TYPE_REFUSAL = (
    "Refused: state-changing console requests must send Content-Type: application/json "
    "(cross-site form guard — HTML forms cannot send JSON, so this forces a preflight)."
)


def _test_host_allowance() -> frozenset[str]:
    import os

    return _TEST_HOSTS if "PYTEST_CURRENT_TEST" in os.environ else frozenset()


@dataclasses.dataclass(frozen=True)
class _TrustPolicy:
    allowed_origins: frozenset[str]  # normalized: scheme://host[:port], lowercase, no trailing /
    allowed_hosts: frozenset[str]  # hostnames of those origins (no port, no brackets)


_EMPTY_TRUST = _TrustPolicy(allowed_origins=frozenset(), allowed_hosts=frozenset())


def _trust_policy() -> _TrustPolicy:
    """Resolve console.allowed_origins into the trust policy (loopback-plus list).

    Entries canonicalize LOUDLY (`_canonical_origin_list` raises on junk), so
    every origin here parses; its hostname is what the Host guard additionally
    trusts — listing an origin whitelists its Host too (the tunnel's public
    hostname must therefore appear as the host of some listed origin).
    """
    origins = _canonical_origin_list(_resolve("console.allowed_origins", None))
    hosts = {h for origin in origins if (h := urlsplit(origin).hostname)}
    return _TrustPolicy(allowed_origins=origins, allowed_hosts=frozenset(hosts))


def _trust_of(app: Any) -> _TrustPolicy:
    return getattr(app.state, "trust", None) or _EMPTY_TRUST


def _request_host(host_header: str) -> str:
    """The bare hostname of a Host header — port stripped, IPv6 unbracketed,
    trailing FQDN dot dropped (``http://localhost./`` resolves to loopback)."""
    h = (host_header or "").strip().lower()
    if h.startswith("["):  # [::1]:8765 / [::1]
        return h[1 : h.index("]")] if "]" in h else h.lstrip("[")
    return (h.rsplit(":", 1)[0] if ":" in h else h).rstrip(".")


def _host_allowed(host_header: str, trust: _TrustPolicy) -> bool:
    host = _request_host(host_header)
    return bool(host) and (host in _LOOPBACK_HOSTS or host in trust.allowed_hosts or host in _test_host_allowance())


def _origin_allowed(origin_header: str, trust: _TrustPolicy) -> bool:
    """Is this browser Origin trusted for state-changing requests / /ws?

    Loopback-host origins pass on ANY port (a local dev UI on :5173 talking to
    :8765 is the operator's own machine — already inside the trust boundary);
    everything else must be listed. An unparseable or "null" origin fails.
    """
    origin = _canonical_origin(origin_header)
    if origin is None:
        return False
    host = (urlsplit(origin).hostname or "").lower()
    return host in _LOOPBACK_HOSTS or origin in trust.allowed_origins


# ── bearer auth (always on, fail-closed; sandbox is the one exception) ───────
#
# docs/plans/deferred/console_tunnel_hardening.md, decisions A1–A8. The console token
# (`tunnel/keys.py::ensure_console_token`, an mxc_-prefixed 256-bit secret in
# ~/.config/maxim/console_token) authenticates every /api/* route, /docs,
# /openapi.json and /ws. There is deliberately NO off toggle — a default-off
# knob is how the critical endpoints stay reachable — and a missing/unreadable
# token FAILS CLOSED (every authed surface refuses), explicitly inverting
# `leader_proxy._check_auth`'s empty-key fail-open. Exempt: the static UI
# shell (the public pulse bundle, no data) and GET /api/hello (contract
# version + auth scheme, so a client can detect skew and render a login screen
# BEFORE it holds a token). Transports: `Authorization: Bearer <token>`
# (scheme parsed before credential, per the CC13 branch-table pattern), or —
# for browsers, which cannot set headers on a WebSocket upgrade — the token
# rides `Sec-WebSocket-Protocol: maxim.bearer.<token>` beside the app
# subprotocol `maxim-console-v1`, validated BEFORE accept (websocket scope
# only; never consulted for plain HTTP). Query-param tokens are refused BY
# OMISSION everywhere: URLs reach access logs. Under sandbox mode auth is
# OFF — the authenticating proxy owns that edge (see the sandbox block).

# /api/pair/* is tokenless BY DESIGN (A9.1): it exists to hand a tokenless
# visitor the token, gated by a code the ROBOT SPEAKS in the room. Without a
# registered announcer both endpoints refuse (409/410) and no code can ever
# exist, so the exemption is inert on every plain `maxim serve`.
_AUTH_EXEMPT_PATHS = frozenset({"/api/hello", "/api/pair/request", "/api/pair/claim"})
_WS_APP_SUBPROTOCOL = "maxim-console-v1"
_WS_BEARER_PREFIX = "maxim.bearer."
_AUTH_REFUSAL = (
    "Refused: this console surface requires the console token — send "
    "'Authorization: Bearer <token>' (browser /ws: offer the "
    f"'{_WS_BEARER_PREFIX}<token>' subprotocol). The operator prints it with "
    "`maxim serve --show-token`."
)
# Sentinel default for build_app's keyword-only auth_token: read the on-disk
# console_token. Distinct from None, which is an explicit fail-closed inject.
_READ_TOKEN_FROM_DISK = object()


def _read_console_token() -> str | None:
    from maxim.tunnel.keys import read_console_token

    return read_console_token()


def _auth_required(path: str, scope_type: str) -> bool:
    """Which surfaces demand the token: /ws and everything routed, minus hello.

    The static bundle (everything that is not /api, /ws or the schema surface)
    stays public — it is the same bundle maxim-pulse publishes, holds no data,
    and must be able to render the login screen for a tokenless visitor.
    """
    if scope_type == "websocket":
        return True
    if path in _AUTH_EXEMPT_PATHS:
        return False
    return path.startswith("/api/") or path in ("/docs", "/openapi.json", "/redoc") or path.startswith("/docs/")


def _bearer_authorized(headers: dict[str, str], token: str | None, scope_type: str) -> bool:
    """Constant-time bearer check over either transport; fail closed on no token."""
    if not token:
        return False  # fail CLOSED — the anti-leader_proxy trap (design A2)
    auth = headers.get("authorization", "")
    if auth:
        parts = auth.split(None, 1)
        # Scheme parsed BEFORE the credential (CC13 pattern): an unknown
        # scheme is a clean refusal, never mistaken for a malformed Bearer.
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return secrets.compare_digest(parts[1].strip().encode(), token.encode())
        return False
    if scope_type == "websocket":
        offered = headers.get("sec-websocket-protocol", "")
        for proto in (p.strip() for p in offered.split(",")):
            if proto.startswith(_WS_BEARER_PREFIX):
                return secrets.compare_digest(proto[len(_WS_BEARER_PREFIX) :].encode(), token.encode())
    return False


class _GuardMiddleware:
    """Pure-ASGI guard covering BOTH http and websocket scopes (design A3).

    One middleware instead of an http-only decorator plus hand-applied /ws
    checks, so a future second websocket endpoint cannot silently miss a rule.
    Order per request: Host (rebinding) → bearer auth (fail-closed; skipped
    under sandbox) → Origin / Content-Type (the CSRF belts — kept even though
    bearer-in-header is CSRF-immune, per decision A8). Refusals never reach
    the router: HTTP gets a JSON body, websockets a 1008 close before accept.
    Policy comes from ``scope["app"].state`` (trust/sandbox/auth_token), all
    resolved once at ``build_app`` — a request cannot flip any of it.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        fastapi_app = scope["app"]
        trust = _trust_of(fastapi_app)
        sandbox = _sandbox_of(fastapi_app)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or ()}
        path = str(scope.get("path", ""))

        if not _host_allowed(headers.get("host", ""), trust):
            logger.warning("refusing %s with unrecognized Host %r", path, headers.get("host"))
            await self._refuse(scope, receive, send, 400, _HOST_REFUSAL)
            return

        if sandbox is None and _auth_required(path, scope["type"]):
            if getattr(fastapi_app.state, "auth_token_source", "static") == "disk":
                token = _read_console_token()  # per-request: rotation bites immediately
            else:
                token = getattr(fastapi_app.state, "auth_token", None)
            if not _bearer_authorized(headers, token, scope["type"]):
                # The token itself is never logged — not even truncated.
                logger.warning("refusing unauthenticated %s %s", scope.get("method", "WS"), path)
                await self._refuse(scope, receive, send, 401, _AUTH_REFUSAL)
                return

        if scope["type"] == "websocket":
            # Non-sandbox Origin rule for /ws; sandbox's stricter
            # origin-REQUIRED check stays in ws_events beside its policy.
            origin = headers.get("origin")
            if sandbox is None and origin is not None and not _origin_allowed(origin, trust):
                logger.warning("refusing /ws upgrade from origin %r", origin)
                await self._refuse(scope, receive, send, 403, _ORIGIN_REFUSAL)
                return
        elif scope.get("method") in _UNSAFE_METHODS:
            origin = headers.get("origin")
            if origin is not None and not _origin_allowed(origin, trust):
                logger.warning("refusing %s %s from origin %r", scope["method"], path, origin)
                await self._refuse(scope, receive, send, 403, _ORIGIN_REFUSAL)
                return
            ctype = headers.get("content-type", "")
            if not ctype.lower().strip().startswith("application/json"):
                logger.warning("refusing %s %s with Content-Type %r", scope["method"], path, ctype)
                await self._refuse(scope, receive, send, 415, _CONTENT_TYPE_REFUSAL)
                return

        await self.app(scope, receive, send)

    async def _refuse(self, scope: dict[str, Any], receive: Any, send: Any, status: int, detail: str) -> None:
        if scope["type"] == "websocket":
            # Consume the connect event, then deny the handshake pre-accept.
            message = await receive()
            if message["type"] == "websocket.connect":
                await send({"type": "websocket.close", "code": 1008})  # policy violation
            return
        headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        response = JSONResponse(status_code=status, content={"detail": detail}, headers=headers)
        await response(scope, receive, send)


_SHUTDOWN_DETAIL = "The server is shutting down; this request was not completed. Try again once it is back."


class _ShutdownMiddleware:
    """Answer an HTTP request the server cancels before it responded with a 503, not uvicorn's bare 500 (#1902).

    uvicorn's graceful shutdown cancels every request still open when its wait runs out (an embedder's stop arrives
    mid-Talk-turn): the handler's await raises ``CancelledError``, which no exception handler sees, and uvicorn logged
    it as an application error and sent 500. Here the cancel is answered with 503 and the request ends normally; the
    turn's own thread carries on to the stop, which abandons its LLM call. A request that already started its response
    is left to uvicorn, and a cancel delivered while sending the 503 still propagates.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def _send(message: dict[str, Any]) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, _send)
        except asyncio.CancelledError:
            if started:
                raise
            task = asyncio.current_task()
            if task is not None and hasattr(task, "uncancel"):  # 3.11+: this cancel is answered, not pending
                task.uncancel()
            stop = current_stop()
            logger.info(
                "Answered %s %s with 503: the request was cancelled before it responded (stop: %s)",
                scope.get("method"),
                scope.get("path"),
                stop.reason if stop is not None else "none requested",
            )
            response = JSONResponse(
                status_code=503, content={"detail": _SHUTDOWN_DETAIL}, headers={"Connection": "close"}
            )
            await response(scope, receive, send)


# ── live verbs (wrap existing api.py facades) ───────────────────────────────


@api.get("/hello", response_model=HelloResponse, summary="Contract + auth scheme (no token needed)")
def get_hello(request: Request) -> HelloResponse:
    # The ONE unauthenticated API surface (design A6): just enough for a
    # client to detect contract skew and render the right login screen before
    # it holds a token. Everything else identity reports stays behind auth.
    return HelloResponse(
        contract_version=CONSOLE_CONTRACT_VERSION,
        auth="none" if _sandbox_of(request.app) is not None else "bearer",
        pairing="available" if _pairing_of(request.app) is not None else "none",
    )


# ── spoken-code pairing (A9.1) ──────────────────────────────────────────────
#
# The device sign-in path after the ⚙️-link premise died (the Pollen daemon
# reads custom_app_url by REGEX over main.py at LIST time — a boot-minted
# token cannot ride it). The robot ANNOUNCES a short-lived one-use code when
# the paste screen asks; the page exchanges code → token. The gate is being
# IN THE ROOM (you must hear the robot), which is strictly stronger than the
# dashboard gate the old link rode. The surface is embedder-gated: with no
# announcer registered (every plain `maxim serve`) no code can ever exist and
# both endpoints refuse — no new unauthenticated path in the default posture.
# A7 applies to the CODE exactly as to the token: announced, never logged,
# never returned by /request.

_PAIR_TTL_S = 120.0
_PAIR_MAX_ATTEMPTS = 5
_PAIR_MIN_REQUEST_INTERVAL_S = 10.0
_PAIR_MIN_CLAIM_INTERVAL_S = 1.5


class _PairingState:
    """Single active spoken code: replace-on-request, expire, count attempts.

    Timestamps init to -interval, NOT 0.0: ``time.monotonic()`` is
    seconds-since-boot on Linux/macOS, and the robot's first pairing request
    lands seconds after power-on — a 0.0 init made that FIRST request 429
    with a message telling the owner to listen for a code that was never
    announced (review fold, probe-confirmed).
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.code: str | None = None
        self.expires_at = 0.0
        self.attempts = 0
        self.last_request_at = -_PAIR_MIN_REQUEST_INTERVAL_S
        self.last_claim_at = -_PAIR_MIN_CLAIM_INTERVAL_S


async def _pump_ws_events(websocket: WebSocket, conn: Any, recv_task: "asyncio.Task[None]") -> None:
    """``/ws``'s sender loop (moved out of ``build_app``'s ``ws_events``): forward the connection's queued events,
    heartbeat when idle, report drops, and END the moment the client goes away.

    Each wait races the next event against ``recv_task`` (the receiver, which finishes when the client disconnects).
    The loop used to check the receiver only between waits, so a closed tab's handler lived until the next 15 s
    heartbeat, and uvicorn >= 0.40 waits for it on SIGTERM: ``maxim serve`` hung up to 15 s on shutdown.
    """
    try:
        while True:
            if recv_task.done():
                return  # client went away (receive raised/closed) — stop sending
            get = asyncio.ensure_future(conn.queue.get())
            try:
                await asyncio.wait({get, recv_task}, timeout=_HEARTBEAT_INTERVAL_S, return_when=asyncio.FIRST_COMPLETED)
            finally:
                # asyncio.wait never cancels what it waits on: without this, a handler cancelled while parked here
                # (a server shutdown, TestClient teardown) leaves the get running, to take a later event (review fold).
                idle = not get.done()
                if idle:
                    get.cancel()
            if idle:  # nothing queued: the receiver ended, or the stream went idle
                if recv_task.done():
                    return
                # Idle: enqueue the heartbeat so it flows the one path
                # (same seq counter — monotonicity holds on the wire).
                conn.enqueue(
                    ConsoleEvent(kind="heartbeat", tier="clean", seq=0, ts=time.time(), message="").model_dump()
                )
                continue
            evt = get.result()
            try:
                await websocket.send_json(evt)
            except TypeError:
                # Non-JSON-serializable producer data (review finding):
                # without this, ONE poison record fans out to every
                # matching connection and kills them all. Drop the event,
                # warn once per connection, keep the stream alive.
                if not conn.warned_unserializable:
                    conn.warned_unserializable = True
                    logger.warning("dropped non-JSON-serializable event kind=%r on /ws", evt.get("kind"), exc_info=True)
                continue
            if conn.dropped > conn.dropped_reported:
                count = conn.dropped - conn.dropped_reported
                conn.dropped_reported = conn.dropped
                conn.enqueue(
                    ConsoleEvent(
                        kind="dropped",
                        tier="clean",
                        seq=0,
                        ts=time.time(),
                        message=f"{count} event(s) dropped (slow consumer)",
                        data={"count": count, "total": conn.dropped},
                    ).model_dump()
                )
    except (WebSocketDisconnect, RuntimeError):
        # RuntimeError: starlette's send-after-close — same meaning here.
        return


def _install_auth_token(app: Any, auth_token: Any) -> None:
    """``build_app``'s credential state (extracted from it, with its comment, for rule T)."""
    # Fail-closed by construction: build_app READS the token (run_serve is the
    # one place that creates it); an embedder that never provisioned one gets
    # an app whose authed surfaces all refuse, not an open console. Tests and
    # embedders may inject via the keyword-only parameter. Disk-sourced
    # tokens are re-read PER REQUEST (acceptance A7: `--rotate-token` from a
    # second terminal logs every device out on its NEXT request, no restart —
    # one file read per authed request is nothing at console rates); injected
    # tokens are static for the app's lifetime.
    if auth_token is _READ_TOKEN_FROM_DISK:
        app.state.auth_token, app.state.auth_token_source = None, "disk"
    else:
        app.state.auth_token, app.state.auth_token_source = auth_token, "static"


def _install_pairing(
    app: Any, announcer: Any, ready: Callable[[], bool] | None, *, sandbox: Any, auth_token: Any
) -> None:
    """Validate and install ``build_app``'s spoken-code pairing arguments (see its docstring)."""
    from maxim.runtime.config_loader import ConfigurationError

    if announcer is not None and sandbox is not None:
        raise ConfigurationError(
            "build_app: pairing_announcer cannot be combined with console.sandbox — sandbox has "
            "no engine token to hand out; the authenticating proxy owns that edge"
        )
    if announcer is not None and auth_token is None:
        raise ConfigurationError(
            "build_app: pairing_announcer with auth_token=None is contradictory — the explicit "
            "fail-closed inject means there is no credential for a successful claim to hand out"
        )
    if ready is not None and announcer is None:
        raise ConfigurationError("build_app: pairing_ready without a pairing_announcer has nothing to arm")
    app.state.pairing_announcer = announcer
    app.state.pairing_ready = ready
    app.state.pairing = _PairingState()


def _pairing_of(app: Any) -> tuple[Any, _PairingState] | None:
    announcer = getattr(app.state, "pairing_announcer", None)
    if announcer is None:
        return None
    ready = getattr(app.state, "pairing_ready", None)
    if ready is not None:
        try:
            armed = bool(ready())
        except Exception:  # fail CLOSED: /api/hello is the unauthenticated surface the paste path needs
            from maxim.utils.logging import log_swallowed_exception

            log_swallowed_exception(site="server.py:_pairing_of:pairing_ready")
            armed = False
        if not armed:  # the device's voice is not provisioned yet: paste path only
            return None
    return announcer, app.state.pairing


# Client-visible refusal shapes, declared per A6's rule: errors a LEGITIMATE
# client must branch on enter the contract (the paste screen renders each of
# these); the trust guard's 400/403/415 stay out as before. 409 (not 404)
# for "not on this deployment": the route EXISTS and is understood — the
# deployment lacks the capability, which is 409's conflict-with-state
# reading, and a 404 would send a client into retry-the-URL heuristics.
_PAIR_DETAIL = {
    "content": {"application/json": {"schema": {"type": "object", "properties": {"detail": {"type": "string"}}}}}
}


@api.post(
    "/pair/request",
    response_model=PairRequestAccepted,
    status_code=202,
    summary="Ask the robot to speak a pairing code (device deployments only; no token needed)",
    responses={
        409: {"description": "Pairing is not available on this deployment (no announcer).", **_PAIR_DETAIL},
        429: {"description": "A code was announced within the last 10 s — listen, or retry shortly.", **_PAIR_DETAIL},
    },
)
def post_pair_request(request: Request) -> PairRequestAccepted:
    pairing = _pairing_of(request.app)
    if pairing is None:
        raise HTTPException(status_code=409, detail="Pairing is not available on this deployment.")
    announcer, state = pairing
    with state.lock:
        now = time.monotonic()
        if now - state.last_request_at < _PAIR_MIN_REQUEST_INTERVAL_S:
            # Keeps a LAN prankster from making the robot babble codes.
            raise HTTPException(status_code=429, detail="A code was just announced — listen, or retry shortly.")
        code = f"{secrets.randbelow(1_000_000):06d}"
        # Replace-on-request: at most ONE claimable code exists at a time.
        state.code, state.expires_at, state.attempts, state.last_request_at = code, now + _PAIR_TTL_S, 0, now

    # The 202 returns whether or not the speaker works: a response that
    # varied with announcer health would leak device state to tokenless
    # callers. A silent robot with a live code self-heals via TTL + retry.
    def _announce() -> None:
        try:
            announcer(code)
        except Exception as e:  # the embedder's speaker — never let it 500 the request
            # Type only: neither exc message nor traceback locals may carry the code (A7).
            logger.warning("pairing announcer raised %s", type(e).__name__)

    threading.Thread(target=_announce, name="pairing-announce", daemon=True).start()
    return PairRequestAccepted(detail="Listen: the robot is speaking a 6-digit code. Enter it within 2 minutes.")


@api.post(
    "/pair/claim",
    response_model=PairClaimResult,
    summary="Exchange the spoken code for the console token (single use; no token needed)",
    responses={
        403: {"description": "Wrong code (5 wrong attempts void the active code).", **_PAIR_DETAIL},
        409: {"description": "Pairing is not available on this deployment (no announcer).", **_PAIR_DETAIL},
        410: {"description": "No active code — expired, consumed, or never announced.", **_PAIR_DETAIL},
        429: {"description": "Claims are paced (~1.5 s apart) — retry momentarily.", **_PAIR_DETAIL},
        503: {
            "description": "The device's console token file is unusable (the code is consumed; fix, then re-request).",
            **_PAIR_DETAIL,
        },
    },
)
def post_pair_claim(body: PairClaimRequest, request: Request) -> PairClaimResult:
    pairing = _pairing_of(request.app)
    if pairing is None:
        raise HTTPException(status_code=409, detail="Pairing is not available on this deployment.")
    _announcer, state = pairing
    with state.lock:
        now = time.monotonic()
        # Pace claims (review fold): 5 junk claims took milliseconds and let a
        # LAN attacker BURN each announced code before the owner finished
        # typing. Pacing raises a burn to ~10 s per code; a sustained spammer
        # now shows as repeated 429s. Residual denial-of-pairing is accepted
        # and documented in A9.1's trust statement (SSH --show-token is the
        # fallback); this check does NOT update the timestamp, so being
        # rate-limited cannot extend the lockout.
        if now - state.last_claim_at < _PAIR_MIN_CLAIM_INTERVAL_S:
            raise HTTPException(status_code=429, detail="Claims are paced — retry momentarily.")
        state.last_claim_at = now
        if state.code is None or now > state.expires_at:
            state.code = None
            raise HTTPException(status_code=410, detail="No active pairing code — ask the robot to speak one.")
        if not secrets.compare_digest(body.code.strip().encode(), state.code.encode()):
            state.attempts += 1
            if state.attempts >= _PAIR_MAX_ATTEMPTS:
                state.code = None  # burn the code: brute force gets 5 tries per announcement
                raise HTTPException(status_code=403, detail="Too many wrong codes — that code is now void.")
            raise HTTPException(status_code=403, detail="Wrong code.")
        state.code = None  # single use, consumed BEFORE the token leaves
    # Hand out the credential THIS app actually accepts: the disk token on a
    # disk-sourced app (the device deployment), the injected one on a
    # static-token app — a paired owner must never receive a token the very
    # app refuses (caught by the happy-path test's sign-in assertion).
    if getattr(request.app.state, "auth_token_source", "static") == "disk":
        from maxim.exceptions import KeyFileUnusable
        from maxim.tunnel.keys import ensure_console_token

        try:
            return PairClaimResult(token=ensure_console_token())
        except KeyFileUnusable as e:
            # The code is already burned (owner decision 2026-10-25: it was spoken aloud). The path stays in the
            # host's log; the network answer names only the reason (#1402).
            logger.warning("pairing: console token unusable (%s): %s — %s", e.reason, e.path, e.fix_hint)
            raise HTTPException(
                status_code=503,
                detail=f"The console token file on this device is unusable ({e.reason}); fix it on the device, "
                "then ask the robot for a new code.",
            ) from e
    return PairClaimResult(token=request.app.state.auth_token)


# ── run history + health (contract 0.6.0) ───────────────────────────────────
#
# Read-only views for exploring what an agent did and why (maxim-pulse
# docs/plans/log_explorer.md). Every route: GET only, bearer-gated by the
# guard middleware, refused under sandbox mode (a public visitor must never
# read the host's run history or health), and NO route takes a path — run ids
# go through `run_store.open_console_run`, never `utils/paths.resolve_run_dir`.
# Every refusal of a run id is a 404, so the routes are not an existence oracle.


def _finite(name: str, value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise HTTPException(status_code=400, detail=f"{name} must be a finite number")
    return value


def _error_detail(e: BaseException, *, typed: bool = True, prefix: str = "") -> str:
    """The one way an exception's text becomes an ``HTTPException`` detail or a run-failure event (#1801 S2): URLs
    reduced, since httpx (and ``apply_mesh_setup(leader_url, ...)``) put the request URL in their errors."""
    text = f"{type(e).__name__}: {e}" if typed else str(e)
    return redact_urls(prefix + text)


def _run_call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    from maxim.console.run_store import BadCursor, RunNotFound

    try:
        return fn(*args, **kwargs)
    except RunNotFound as e:
        raise HTTPException(status_code=404, detail="No such run.") from e
    except BadCursor as e:
        raise HTTPException(status_code=400, detail=_error_detail(e, typed=False, prefix="Bad cursor: ")) from e


@api.get(
    "/runs",
    response_model=RunPage,
    summary="Past runs, newest first (read-only)",
    dependencies=[Depends(_refuse_in_sandbox)],
    tags=["facade", "history"],
)
def get_runs(
    request: Request,
    cursor: str | None = Query(default=None, max_length=1024),
    limit: int = Query(default=50, ge=1, le=100),
) -> RunPage:
    from maxim.console import run_store

    return RunPage(**_run_call(run_store.list_runs, cursor=cursor, limit=limit, signer=request.app.state.cursor_signer))


@api.get(
    "/runs/{session_id}",
    response_model=RunReport,
    summary="One run's report (never its substrate files)",
    dependencies=[Depends(_refuse_in_sandbox)],
    tags=["facade", "history"],
)
def get_run(session_id: str) -> RunReport:
    """``session_id`` is the SIM session id (the sim_reports dir name), not the
    console's own run id — the two share a format. The join from a console run
    is the /ws ``run`` event's ``sim_session_id``."""
    from maxim.console import run_store

    return RunReport(**_run_call(run_store.read_report, session_id))


@api.get(
    "/runs/{session_id}/actions",
    response_model=ActionPage,
    summary="One run's actions in order, with per-action credit where recorded",
    dependencies=[Depends(_refuse_in_sandbox)],
    tags=["facade", "history"],
)
def get_run_actions(
    session_id: str,
    request: Request,
    cursor: str | None = Query(default=None, max_length=1024),
    limit: int = Query(default=200, ge=1, le=500),
) -> ActionPage:
    from maxim.console import run_store

    return ActionPage(
        **_run_call(
            run_store.page_actions, session_id, cursor=cursor, limit=limit, signer=request.app.state.cursor_signer
        )
    )


@api.get(
    "/health",
    response_model=HealthResponse,
    summary="This server's health: latest snapshot, stalls and a downsampled series",
    dependencies=[Depends(_refuse_in_sandbox)],
    tags=["facade", "history"],
)
def get_health(request: Request, since: float = 0.0) -> HealthResponse:
    _finite("since", since)
    return HealthResponse(**request.app.state.health_log.view(since=since))


@api.get(
    "/health/degraded",
    response_model=DegradedResponse,
    summary="swallowed_exception fires grouped by site — what degraded silently",
    dependencies=[Depends(_refuse_in_sandbox)],
    tags=["facade", "history"],
)
def get_health_degraded(request: Request, since: float = 0.0) -> DegradedResponse:
    _finite("since", since)
    return DegradedResponse(**request.app.state.health_log.degraded(since=since))


@api.get("/models", response_model=ModelsResponse, summary="List LLM profiles")
def get_models() -> ModelsResponse:
    import maxim

    groups = maxim.list_models()  # dict[str, list[ModelInfo]]

    def _wire(m: Any) -> ModelInfoWire:
        d = dataclasses.asdict(m)
        return ModelInfoWire(**d, curated=d.get("name") in _CURATED_PROFILES)

    return ModelsResponse(groups={group: [_wire(m) for m in members] for group, members in groups.items()})


# A hand-maintained MANIFEST of console surfaces — deliberately NOT a probe.
# Nothing here is measured: `live` is declared. It is named `_SEAM_DECLARATIONS`
# rather than `_SEAM_PROBES` because shipping a hardcoded liveness claim under a
# probing name is the same "instrument that asserts instead of measuring"
# failure this branch exists to fix. Kept next to the endpoint it feeds so
# adding a seam without declaring it is visible in review; the `sim` 501 is
# pinned by a test, which is what actually keeps this honest.
_SEAM_DECLARATIONS: tuple[tuple[str, str], ...] = (
    ("probe", "/api/probe"),
    ("setup", "/api/setup/mesh + /api/setup/cloud"),
    ("recall", "/api/recall"),
    ("campaigns", "/api/campaigns"),
    ("event", "/ws"),
    ("talk", "/api/run mode=talk"),
    ("adventure", "/api/run mode=adventure"),
    ("rest", "/api/run mode=rest"),
    ("sim", "/api/run mode=sim"),
    ("runs", "/api/runs (run history, read-only)"),
    ("health", "/api/health + /ws kind=health (sampling)"),
    ("degraded", "/api/health/degraded (live whenever the server serves)"),
)


def _git_identity() -> tuple[str | None, str | None]:
    """(sha, branch) of the checked-out source, or (None, None).

    Load-bearing for an EDITABLE install: `maxim serve` follows the working
    tree, so the branch IS the capability set. Best-effort — a wheel install
    has no repo and simply reports None.
    """
    import subprocess

    root = Path(__file__).resolve().parents[3]
    # Only trust a real checkout. For a pip install this path is
    # .../lib/python3.12 and `git` walks ANCESTORS, so a venv inside the
    # user's project reported THEIR branch as pymaxim's identity — strictly
    # worse than None, in the one field the docstring calls load-bearing.
    if not (root / ".git").exists():
        _GIT_IDENTITY_CACHE = (None, None)
        return _GIT_IDENTITY_CACHE

    def _run(args: list[str]) -> str | None:
        try:
            out = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=2.0)
            return out.stdout.strip() or None if out.returncode == 0 else None
        except Exception:
            return None

    return _run(["git", "rev-parse", "--short", "HEAD"]), _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])


def build_identity(
    ui_dist: Path | str | None = None,
    ui_source: str = "none",
    *,
    sandbox: _SandboxPolicy | None = None,
    health_live: bool = False,
) -> IdentityResponse:
    """Assemble the backend's self-description (shared by /api/identity + /ws)."""
    import sys as _sys

    import maxim as _maxim
    from maxim.console.ui_bundle import CONSOLE_CONTRACT_VERSION, read_ui_manifest

    sha, branch = _git_identity()
    # Sandbox mode closes the host-acting seams (see `_refuse_in_sandbox`);
    # identity says so rather than declaring them live and letting the client
    # discover the 403. Both are HALF-closed — `probe`'s provider form and
    # `setup`'s cloud half stay open so the cloud wizard still works — which
    # the detail spells out; a consumer gating the cloud wizard on these two
    # seams would be wrong, and `live` here is value-level (no contract change).
    _sandbox_closed = {
        "probe": "url form closed in sandbox mode",
        "setup": "mesh closed in sandbox mode",
        "runs": "closed in sandbox mode",
        "health": "closed in sandbox mode",
        "degraded": "closed in sandbox mode",
    }

    def _seam(n: str, d: str) -> SeamStatus:
        if n == "sim":
            return SeamStatus(name=n, live=False, detail=f"{d} — use the CLI (`maxim --sim`)")
        if sandbox is not None and n in _sandbox_closed:
            return SeamStatus(name=n, live=False, detail=f"{d} — {_sandbox_closed[n]}")
        if n == "runs":
            from maxim.console.run_store import HISTORY_SUPPORTED

            if not HISTORY_SUPPORTED:
                return SeamStatus(name=n, live=False, detail=f"{d} — needs a POSIX host (anchored opens)")
        if n == "health" and not health_live:
            # Live only while this server SAMPLES: an embedder that built the
            # app without the monitor serves an empty health view forever.
            return SeamStatus(name=n, live=False, detail=f"{d} — this server is not sampling health")
        return SeamStatus(name=n, live=True, detail=d)

    seams = [_seam(n, d) for n, d in _SEAM_DECLARATIONS]
    return IdentityResponse(
        package_version=getattr(_maxim, "__version__", "unknown"),
        contract_version=CONSOLE_CONTRACT_VERSION,
        git_sha=sha,
        git_branch=branch,
        python_version=f"{_sys.version_info.major}.{_sys.version_info.minor}.{_sys.version_info.micro}",
        ui_source=ui_source,  # type: ignore[arg-type]
        ui_dist=str(ui_dist) if ui_dist else None,
        ui_manifest=(read_ui_manifest(ui_dist) or {}) if ui_dist else {},
        seams=seams,
    )


def _identity_for(app: Any) -> IdentityResponse:
    """The served identity, as /api/identity and the /ws identity frame report it."""
    return build_identity(
        _SERVED_UI_DIST[0],
        _SERVED_UI_DIST[1],
        sandbox=_sandbox_of(app),
        health_live=app.state.health_log.monitoring,
    )


@api.get("/identity", response_model=IdentityResponse, summary="Which backend is this?")
def get_identity(request: Request) -> IdentityResponse:
    # Answers the question a debugging session would otherwise have to guess:
    # which pymaxim, which branch, which contract, which seams are live, and
    # which UI bundle is being served.
    return _identity_for(request.app)


@api.get(
    "/diagnose",
    response_model=DiagnoseResponse,
    summary="Environment diagnostics",
    dependencies=[Depends(_refuse_in_sandbox)],
)
def get_diagnose() -> DiagnoseResponse:
    import maxim

    report = maxim.diagnose()
    sections: list[DiagnoseSection] = []
    # `report.sections` is a list of (group_name, [CheckResult, ...]) TUPLES —
    # not dataclasses. The previous mapping treated each entry as a dataclass /
    # dict, so `.get("name")` always missed: the console rendered one blank row
    # per GROUP and dropped every actual check. Flatten to one row per check,
    # which is what a traffic-light view wants, and keep the group + fix hint.
    for entry in getattr(report, "sections", []) or []:
        group, checks = ("", entry)
        if isinstance(entry, tuple) and len(entry) == 2:
            group, checks = entry
        if not isinstance(checks, (list, tuple)):
            checks = [checks]
        for check in checks:
            if dataclasses.is_dataclass(check) and not isinstance(check, type):
                d = dataclasses.asdict(check)
            elif isinstance(check, dict):
                d = dict(check)
            else:
                d = {"name": str(check)}
            extra: dict[str, Any] = {"group": str(group)}
            if d.get("fix"):
                extra["fix"] = d["fix"]
            if d.get("retry_id"):
                extra["retry_id"] = d["retry_id"]
            sections.append(
                DiagnoseSection(
                    name=str(d.get("name", "") or ""),
                    status=str(d.get("status", "") or ""),
                    detail=d.get("message") or d.get("detail"),
                    extra=extra,
                )
            )
    p = getattr(report, "platform", None)
    platform = PlatformWire(
        os=str(getattr(p, "os", "") or ""),
        arch=str(getattr(p, "arch", "") or ""),
        os_release=str(getattr(p, "os_release", "") or ""),
        runtime=str(getattr(p, "runtime", "") or ""),
    )
    return DiagnoseResponse(platform=platform, sections=sections)


# ── seam stubs (typed; 501 until Phase 1) ───────────────────────────────────


@api.post("/probe", response_model=ProbeResult, summary="Test a mesh/cloud connection")
def post_probe(body: ProbeRequest, request: Request) -> ProbeResult:
    # PROBE seam. Dispatches on the request shape (contract fix): a MESH probe
    # (``url`` present) goes through the canonical peer-probe entry point + the
    # shared classifier — the same path `maxim doctor` uses, so console and
    # doctor agree on verdicts. A CLOUD probe (``provider`` present, no ``url``)
    # is a cheap pre-save key check.
    if body.url:
        # The URL form is the SSRF surface (arbitrary host + bearer, latency
        # echoed back); the provider form below is a local key-shape check and
        # stays open so the cloud wizard still works for a sandbox visitor.
        _refuse_in_sandbox(request)
        from maxim.models.language.maxim_peer_backend import _MaximPeerBackend
        from maxim.peer.probe_classify import classify_probe_outcome

        backend = _MaximPeerBackend.for_url(body.url, api_key=body.api_key, model=body.model)
        result = backend.health_check()  # runtime.llm_server.ProbeResult(url, outcome, detail, latency_ms)
        cls = classify_probe_outcome(result.outcome, result.detail, result.latency_ms, result.url)
        return ProbeResult(
            status=cls.status,
            outcome=result.outcome,
            message=cls.message,
            fix_hint=cls.fix,
            latency_ms=result.latency_ms,
        )

    if body.provider:
        # Cloud pre-save check. A live provider round-trip is deliberately NOT
        # faked here — returning "ok" without a real call would be a false green
        # that lets a bad key sail through the wizard. We validate what we can
        # locally (a key was supplied) and return a WARN so the wizard may
        # proceed to save but the operator isn't told the key is verified.
        # A live cheap cloud-key round-trip is tracked follow-up (needs a
        # per-provider models-list/1-token probe surface).
        if not body.api_key:
            return ProbeResult(
                status="fail",
                outcome="missing_key",
                message=f"No API key supplied for cloud provider {body.provider!r}.",
                fix_hint="Paste the provider key to test before saving.",
            )
        from maxim.models.language.config import get_profile, missing_backend_dependency

        # A provider named by its profile (deepseek, groq) runs on that profile's backend.
        missing = missing_backend_dependency((get_profile(body.provider) or {}).get("backend") or body.provider)
        if missing is not None:  # saved anyway, every turn would fail (#2043)
            return ProbeResult(
                status="fail",
                outcome="missing_sdk",
                message=f"{body.provider!r} needs the {missing[0]!r} package, which is not installed here.",
                fix_hint=f"pip install 'pymaxim[{missing[1]}]', then restart.",
            )
        return ProbeResult(
            status="warn",
            outcome="cloud_key_not_live_tested",
            message=f"Key accepted for {body.provider!r}; a live cloud round-trip test is pending.",
            fix_hint=None,
        )

    raise HTTPException(status_code=422, detail="Probe requires either 'url' (mesh) or 'provider' (cloud).")


@api.post(
    "/setup/mesh",
    response_model=SetupResult,
    summary="Write mesh (peer→leader) config",
    dependencies=[Depends(_refuse_in_sandbox)],
)
def post_setup_mesh(body: MeshSetupRequest) -> SetupResult:
    # SETUP seam. Thin call into the sanctioned single-writer helper: writes a
    # resolvable large-tier PEER placement (role=peer + lanes.large.remote_*),
    # with the key stored as a REF (atomic_write_secret → 0600 file), never
    # inline. The app does not hand-assemble the lane dict or know the ref rules.
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_writer import apply_mesh_setup

    try:
        secret_path, written = apply_mesh_setup(body.leader_url, body.api_key)
    except ConfigurationError as e:
        raise HTTPException(status_code=400, detail=_error_detail(e, typed=False)) from e
    return SetupResult(
        ok=True,
        placement="mesh",
        # The ref PATH is deliberately not echoed: the client needs to know the
        # key is a 0600 ref, not where on the host it lives.
        detail=f"Wrote peer→leader config to {written}; key stored as a 0600 ref.",
    )


@api.post("/setup/cloud", response_model=SetupResult, summary="Write cloud provider config")
def post_setup_cloud(body: CloudSetupRequest) -> SetupResult:
    # SETUP seam. Thin call into the sanctioned single-writer helper: writes a
    # resolvable large-tier CLOUD placement (cloud.enabled + profile + budget),
    # key stored as a REF (0600 file), never inline. The placement's api_key_ref
    # is resolved into the provider env var at lane-build time.
    from maxim.exceptions import ConfigurationError
    from maxim.runtime.config_writer import apply_cloud_setup

    try:
        secret_path, written = apply_cloud_setup(
            body.provider, body.profile, body.api_key, session_budget_usd=body.monthly_budget_usd
        )
    except ConfigurationError as e:
        raise HTTPException(status_code=400, detail=_error_detail(e, typed=False)) from e
    return SetupResult(
        ok=True,
        placement="cloud",
        detail=f"Wrote {body.provider}/{body.profile} cloud config to {written}; key stored as a 0600 ref.",
    )


@api.get("/recall", response_model=RecallResponse, summary="What Maxim remembers about you")
def get_recall() -> RecallResponse:
    # RECALL seam: wrap the consumer-shaped api.recall() — a provenance-filtered,
    # salience-ranked, curated blend across pluggable recall sources. The console
    # never touches the bio-stack directly (thin-app rule); it maps the curated
    # dataclass to the wire shape.
    #
    # Post-merge review fix (Exec B1): the read MUST target the HANDLE agent's
    # home (~/.maxim/agents/<agent_id>/) — the home campaign runs write to —
    # not the api-session home (~/.maxim/memory/). Reading the wrong home made
    # "Adventure teaches Talk" silently invisible to MemoryView, and the
    # curator's honest-empty rule masked the loss as correct behavior. This is
    # a file-based read of last-SAVED state (campaign end runs full
    # consolidation + saves), which keeps the thin-app rule: no live bio-stack
    # objects cross the server boundary.
    import maxim
    from maxim.console.schemas import Preference, StoryMemory

    with _handle_lock:
        agent_id = _handle.agent_id if _handle is not None else _console_agent_id()
    r = maxim.recall(agent_id=agent_id)
    return RecallResponse(
        name=r.name,
        player_model=list(r.player_model),
        story_memories=[StoryMemory(summary=m.text, when=None, salience=m.salience) for m in r.story_memories],
        preferences=[Preference(about=p.text, learned_from=p.learned_from) for p in r.preferences],
    )


# ── RUN seam state (HANDLE seam a) ──────────────────────────────────────────
# One MaximHandle per server process (the console fronts ONE persistent
# agent), one campaign at a time. The handle is built lazily on the first
# adventure run so `maxim serve` startup stays instant.
# `_console_agent_id()` is the single source of the console agent's identity —
# get_recall reads the same agent home the handle writes (Exec B1). It is
# resolved LAZILY (config key `console.agent_id` / `MAXIM_CONSOLE_AGENT_ID`,
# default "console_agent") so `build_app()` embedders and tests get the
# configured value too, not only `run_serve`. A sandbox points it at a
# pre-seeded home without copying that home into the default slot.
_DEFAULT_HANDLE_AGENT_ID = "console_agent"
_handle_lock = threading.Lock()
_handle: Any | None = None
_active_run: dict[str, Any] = {"session_id": None, "thread": None}


def _console_agent_id() -> str:
    """The configured `console.agent_id`, or the default.

    Validation (single path segment, not the reserved sim AUT id) is the
    loader's — `config_loader.coerce_agent_id` — so `maxim config set`, the
    env form and this resolution all refuse the same values; a bad value
    surfaces as a `ConfigurationError` at `maxim serve` start (see
    `run_serve`), never as a 500 on the first Talk request.
    """
    raw = _resolve("console.agent_id", None)
    return str(raw).strip() if raw is not None and str(raw).strip() else _DEFAULT_HANDLE_AGENT_ID


def _get_handle() -> Any:
    global _handle
    with _handle_lock:
        if _handle is None:
            from maxim.console.handle import MaximHandle

            _handle = MaximHandle(agent_id=_console_agent_id())
        return _handle


def campaign_search_roots() -> list[tuple[Path, str]]:
    """Where ``GET /api/campaigns`` looks, in precedence order, with each
    root's ``source`` label.

    ``~/.maxim/campaigns/`` is the durable user location; ``./scenarios/
    campaigns/`` is the dev-checkout convenience (CWD-relative, the same
    convention ``api.benchmark`` documents per CC10). Nothing is bundled in
    the wheel today, so a pip-install user sees only their own campaigns.

    Returns (root, source) PAIRS rather than a bare list: a parallel label
    tuple at the call site silently truncated if a third root were ever added
    — that root would be neither searched nor reported (review finding).
    """
    from maxim.utils.paths import data_home

    return [(data_home() / "campaigns", "user"), (Path("scenarios") / "campaigns", "repo")]


def _is_within_search_root(path: Path) -> bool:
    """Is ``path`` inside one of the discovery roots?

    Discovery only ever yields ``iterdir()`` results, so this holds by
    construction today — making it explicit keeps the file-read below safe
    for ANY caller (and satisfies the path-injection analysis on a read
    reachable from an HTTP endpoint) rather than relying on that invariant
    living in the caller.
    """
    for root, _source in campaign_search_roots():
        try:
            path.resolve().relative_to(root.resolve())
            return True
        except (ValueError, OSError):
            continue
    return False


def _campaign_info(path: Path, source: str) -> CampaignInfo:
    """Read display metadata from a campaign YAML's ``campaign:`` head.

    Best-effort: a campaign that fails to parse still lists (by filename) so
    the picker shows it and the RUN call surfaces the real validation error —
    silently hiding a malformed campaign would be the confusing outcome.
    """
    name, goal = path.stem, None
    if not _is_within_search_root(path):
        return CampaignInfo(name=name, path=str(path), goal=None, source=source)  # type: ignore[arg-type]
    try:
        import yaml

        with open(path, encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        head = doc.get("campaign") or {}
        if isinstance(head, dict):
            name = str(head.get("name") or path.stem)
            goal = str(head.get("goal")) if head.get("goal") else None
    except Exception:
        logger.debug("campaign listing: could not parse %s", path, exc_info=True)
    return CampaignInfo(name=name, path=str(path), goal=goal, source=source)  # type: ignore[arg-type]


@api.get("/campaigns", response_model=CampaignsResponse, summary="Discoverable campaign YAMLs")
def get_campaigns() -> CampaignsResponse:
    # Backs the launcher's picker dropdown so the operator stops pasting
    # absolute YAML paths. Returns the path each entry should be RUN with.
    seen: set[Path] = set()
    out: list[CampaignInfo] = []
    searched: list[str] = []
    for root, source in campaign_search_roots():
        searched.append(str(root))
        if not root.is_dir():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            # An unreadable root (perms, removed mid-listing) must not 500 the
            # whole picker — report it as searched and move on (review finding).
            logger.warning("campaign listing: could not read %s", root, exc_info=True)
            continue
        for p in entries:
            if p.suffix.lower() not in (".yaml", ".yml") or not p.is_file():
                continue
            resolved = p.resolve()
            if resolved in seen:  # user dir wins over a repo file of the same target
                continue
            seen.add(resolved)
            out.append(_campaign_info(resolved, source))
    return CampaignsResponse(campaigns=out, searched=searched)


def _select_discovered_campaign(requested: str) -> Path | None:
    """Map a requested campaign to a DISCOVERY-DERIVED path, or ``None``.

    The returned Path is built by discovery (``iterdir`` under a known root),
    never constructed from request data — so no request-controlled string ever
    reaches a path expression. A request may name either the full path exactly
    as ``/api/campaigns`` reported it, or the campaign's display name / file
    stem (convenient for humans and CLI callers).
    """
    if not requested:
        return None
    # Normalize the request to a comparable STRING (expanduser + abspath are
    # pure string/env operations — the result is only ever compared, never
    # opened or used as a path). This keeps a hand-typed "~/..." or a
    # CWD-relative path working, which the launcher's free-text box still
    # emits today, without letting request data reach a path expression.
    import os

    try:
        normalized = os.path.abspath(os.path.expanduser(requested))
    except (OSError, ValueError):
        normalized = requested

    listing = get_campaigns()
    for info in listing.campaigns:
        stem = Path(info.path).stem
        if requested in (info.path, info.name, stem) or normalized == info.path:
            return Path(info.path)
    return None


def _refuse_premise_without_arc(premise: str) -> None:
    """A premise that selects no builtin arc is refused with 422 before a run thread exists, so the run is never
    "started", then "failed" (``MaximHandle.play_premise`` raises the same ``NoArcForGoal``; owner decision)."""
    from maxim.exceptions import NoArcForGoal
    from maxim.simulation.arcs import require_arc_for_goal

    try:
        require_arc_for_goal(premise)
    except NoArcForGoal as e:
        # The premise is echoed shortened: ``input`` has no length cap.
        shown = premise if len(premise) <= 80 else premise[:77] + "..."
        raise HTTPException(
            status_code=422, detail=f"the premise {shown!r} selects no builtin narrative arc. {e.fix_hint}"
        ) from e


def _run_campaign_thread(handle: Any, campaign_path: str, run_id: str, premise: str | None = None) -> None:
    import logging

    log = logging.getLogger(__name__)
    # EVENT seam: run lifecycle events close the RunAccepted.session_id ≠
    # sim-internal-session-id correlation gap — the binding (and the report
    # path) arrives on the stream at run end. Events emitted by the campaign
    # while this thread runs are stamped with run_id via set_run.
    _event_hub.set_run(run_id)
    _event_hub.publish(
        "run",
        f"run {run_id} started",
        {
            "run_id": run_id,
            "status": "started",
            "mode": "adventure",
            "campaign": campaign_path,
            "premise": premise,
        },
    )
    try:
        result = handle.play_premise(premise) if premise else handle.play_campaign(campaign_path)
        from maxim.simulation.sim_types import is_simulation_run_failure

        finish_reason = str(getattr(result, "finish_reason", "") or "")
        run_failed = is_simulation_run_failure(finish_reason)
        event_status = "failed" if run_failed else "ended"
        log_fn = log.error if run_failed else log.info
        log_fn("console run %s %s: %s", run_id, event_status, finish_reason or "?")
        # SimulationResult has session_id/session_dir (empty-string defaults),
        # NOT a report_path field — the report convention is
        # session_dir/report.json (review fold: getattr(result, "report_path")
        # was structurally always None, a dead wire field).
        session_dir = str(getattr(result, "session_dir", "") or "")
        _event_hub.publish(
            "run",
            f"run {run_id} {event_status}",
            {
                "run_id": run_id,
                "status": event_status,
                "finish_reason": finish_reason or None,
                "sim_session_id": str(getattr(result, "session_id", "") or "") or None,
                "report_path": str(Path(session_dir) / "report.json") if session_dir else None,
            },
        )
    except Exception as e:
        log.exception("console run %s failed", run_id)
        _event_hub.publish(
            "run",
            f"run {run_id} failed",
            {"run_id": run_id, "status": "failed", "error": _error_detail(e)},
        )
    finally:
        # After this, late emissions from the campaign's worker-pool threads
        # arrive with run_id=None (correlation loss only — the "ended" event
        # above is the run's wire boundary).
        _event_hub.set_run(None)


# Talk turns are serialized per process: the live loop is one agent, and two
# concurrent utterances would interleave into one settle window.
_talk_lock = threading.Lock()
_TALK_RUN_ID = "talk"
_REST_RUN_ID = "rest"


def _still_ending_detail(e: AdventureStillEnding, what: str) -> str:
    """The 409 body for a talk, rest or adventure refused while the previous adventure still ends (#1866 PR 3)."""
    if e.failed_step is not None:
        return (
            f"The previous adventure's {e.failed_step} step failed — {what} is unavailable. "
            "Restart the console to recover."
        )
    return f"The previous adventure is still ending — {what} is unavailable until its loop exits."


def _post_run_talk(body: RunRequest) -> RunAccepted:
    """HANDLE talk mode — one conversational turn against the live loop.

    Blocking by design: the turn's REPLY travels on ``/ws`` as CLEAN-tier
    records (``user`` then ``response``), so the chat surface renders from the
    stream; this response carries only the accept/reject + the run id used to
    scope those events. Events emitted during the turn are stamped
    ``run_id="talk"`` so a background adventure's narration cannot interleave
    into a conversation.
    """
    text = (body.input or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="mode='talk' requires 'input' (what to say).")

    with _handle_lock:
        prev = _active_run["thread"]
    if prev is not None and prev.is_alive():
        raise HTTPException(
            status_code=409,
            detail="An adventure is running — talk is unavailable until it ends.",
        )
    if not _talk_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A talk turn is already in flight.")
    turn_id = f"talk_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        handle = _get_handle()
        prev_run = _event_hub.set_run(_TALK_RUN_ID)
        try:
            result = handle.talk(text)
        finally:
            _event_hub.set_run(prev_run)
    except HTTPException:
        raise
    except AdventureStillEnding as e:
        raise HTTPException(status_code=409, detail=_still_ending_detail(e, "talk")) from e
    except Exception as e:
        logger.exception("talk turn failed")
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e
    finally:
        _talk_lock.release()

    if current_stop() is not None and not result.get("response"):
        # The process stop abandoned the turn's LLM call (`maxim serve` requests it before uvicorn waits on open
        # requests): the turn did not time out, the server is going away (#1902). A heuristic: the turn dict carries
        # no "stopped" flag, so a turn that ended empty for its own reason just as the stop landed also reads as 503.
        raise HTTPException(status_code=503, detail=_SHUTDOWN_DETAIL)
    timed_out = bool(result.get("timed_out"))
    from maxim.console.handle import (  # the wording's one home (#1743)
        LLM_UNREACHABLE_TEXT,
        llm_was_unavailable,
        nothing_done_text,
    )

    return RunAccepted(
        # Per-turn id so a client can correlate a turn with its event burst;
        # events during the turn carry run_id=_TALK_RUN_ID (the scope), while
        # this identifies the turn itself.
        session_id=turn_id,
        mode="talk",
        status="completed",
        reply=result.get("response"),
        detail=(
            f"No reply: {nothing_done_text(result.get('actions'))}."  # the loop's no-op marker settled it (#1743)
            if timed_out and result.get("noop_count")
            else "Turn timed out before a reply — the response may still arrive on /ws."
            if timed_out
            else f"No reply: {LLM_UNREACHABLE_TEXT}."
            if not result.get("response") and llm_was_unavailable(result.get("actions"))
            else f"Turn complete ({len(result.get('actions') or [])} action(s)); also on /ws as kind='response'."
        ),
    )


def _post_run_rest() -> RunAccepted:
    """HANDLE rest mode — consolidate memory without tearing the agent down.

    Blocking and usually quick, but a large store can take a while, so the
    counts come back in `detail` rather than as a bare "ok". Distinct from
    `stop()`: the agent stays usable afterwards, and the next talk turn sees
    the consolidated substrate.
    """
    with _handle_lock:
        prev = _active_run["thread"]
    if prev is not None and prev.is_alive():
        raise HTTPException(status_code=409, detail="An adventure is running — rest is unavailable until it ends.")
    if _talk_lock.locked():
        raise HTTPException(status_code=409, detail="A talk turn is in flight — try again in a moment.")

    prev_run = _event_hub.set_run(_REST_RUN_ID)
    try:
        results = _get_handle().rest()
    except HTTPException:
        raise
    except AdventureStillEnding as e:
        raise HTTPException(status_code=409, detail=_still_ending_detail(e, "rest")) from e
    except Exception as e:
        logger.exception("rest failed")
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e
    finally:
        _event_hub.set_run(prev_run)

    detail = (
        "Consolidated: " + ", ".join(f"{k}={v}" for k, v in sorted(results.items()))
        if results
        else "Nothing to consolidate (no memory store wired)."
    )
    return RunAccepted(session_id=_REST_RUN_ID, mode="rest", status="completed", detail=detail)


@api.post("/run", response_model=RunAccepted, summary="Run a mode (talk/adventure/sim/rest)")
def post_run(body: RunRequest, request: Request) -> RunAccepted:
    sandbox = _sandbox_of(request.app)
    if sandbox is not None and body.input is not None and len(body.input) > sandbox.max_input_chars:
        raise HTTPException(
            status_code=413,
            detail=f"'input' exceeds the sandbox cap of {sandbox.max_input_chars} characters.",
        )
    # HANDLE seam (a): mode="adventure" runs an adventure AS the persistent
    # agent (campaign injection — the "Adventure teaches Talk" surface), in
    # two flavors: an authored campaign YAML (`campaign`) or a premise that
    # selects a builtin arc the narrator plays (`input`). mode="talk" is the live-loop
    # conversational mode; mode="rest" consolidates without teardown.
    # mode="sim" stays 501 — see the note at RunRequest.
    if body.mode == "talk":
        return _post_run_talk(body)
    if body.mode == "rest":
        return _post_run_rest()
    if body.mode == "sim":
        # DELIBERATELY not served here, and not a "coming soon" either: a raw
        # goal-driven sim harness is a developer/research surface, and the CLI
        # already does it better (modes, seeds, research telemetry, fixture
        # paths). The console's modes are talk / adventure / rest. Kept in the
        # enum with a POINTER rather than removed, because removing an enum
        # value is a breaking wire change for the generated TS client — but the
        # message is specific so it can never read as an unfinished stub.
        raise HTTPException(
            status_code=501,
            detail=(
                "mode='sim' is not a console surface — it is a developer/research one. "
                'Use the CLI: `maxim --sim "<goal>" --interactive false` (add --sim-mode / '
                "--research / --seed as needed). The console serves talk, adventure and rest."
            ),
        )
    if body.mode != "adventure":
        raise HTTPException(status_code=501, detail=_NOT_IMPLEMENTED)

    premise = (body.input or "").strip() or None
    if bool(body.campaign) == bool(premise):
        raise HTTPException(
            status_code=422,
            detail=(
                "mode='adventure' requires EXACTLY ONE of 'campaign' (a campaign YAML path) "
                "or 'input' (a premise that selects a builtin arc)."
            ),
        )

    if premise:
        _refuse_premise_without_arc(premise)

    campaign_path: Path | None = None
    if body.campaign:
        # The request NAMES a campaign; the server SELECTS the path.
        #
        # 127.0.0.1-only is not sufficient justification for building a
        # filesystem path out of request data — a page in the operator's
        # browser can POST to localhost, so "the operator named the file" is
        # not guaranteed. Rather than construct-then-validate (which leaves
        # request data flowing into a path expression), we resolve the request
        # against the ALREADY-DISCOVERED set and use the discovery-derived
        # Path. The picker hands back exactly what /api/campaigns returned, so
        # the normal flow is unchanged; anything else is refused.
        # Dev escape hatch: drop or symlink the file into ~/.maxim/campaigns.
        requested = body.campaign.strip()
        campaign_path = _select_discovered_campaign(requested)
        if campaign_path is None:
            roots = ", ".join(str(r) for r, _ in campaign_search_roots())
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Unknown campaign {requested!r}. Runnable campaigns are the ones "
                    f"GET /api/campaigns lists (searched: {roots}). Copy or symlink yours there."
                ),
            )

    if _talk_lock.locked():
        # Symmetric to the talk path's adventure check — without this an
        # adventure could start under an in-flight talk turn and stop its
        # loop mid-send (review finding).
        raise HTTPException(status_code=409, detail="A talk turn is in flight — try again in a moment.")

    handle = _get_handle()
    with _handle_lock:
        prev = _active_run["thread"]
        if prev is not None and prev.is_alive():
            return RunAccepted(
                session_id=str(_active_run["session_id"]),
                mode="adventure",
                status="rejected",
                detail="A run is already active on this handle (one campaign at a time).",
            )
        try:  # before a thread exists: a run is never "started", then "failed" (wire SF-2, #1866 PR 3)
            handle.raise_if_adventure_still_ending()
        except AdventureStillEnding as e:
            raise HTTPException(status_code=409, detail=_still_ending_detail(e, "a new adventure")) from e
        # The sim generates its own internal session_id after boot; this run
        # id is the console-side tracking handle returned at accept time.
        run_id = time.strftime("%Y%m%d_%H%M%S")
        thread = threading.Thread(
            target=_run_campaign_thread,
            args=(handle, str(campaign_path) if campaign_path else "", run_id, premise),
            name=f"console.run.{run_id}",
            daemon=True,
        )
        _active_run["session_id"] = run_id
        _active_run["thread"] = thread
        thread.start()
    detail = (
        f"Playing the arc your premise selects as persistent agent {handle.agent_id!r}."
        if premise
        else f"Campaign {campaign_path.name} running as persistent agent {handle.agent_id!r}."  # type: ignore[union-attr]
    )
    return RunAccepted(session_id=run_id, mode="adventure", status="started", detail=detail)


@api.get(
    "/events/envelope",
    response_model=ConsoleEvent,
    summary="WS event envelope shape (type-gen only; live stream is /ws)",
)
def get_event_envelope() -> ConsoleEvent:
    # OpenAPI does not model WebSocket payloads, so this documents the /ws
    # envelope shape purely so the frontend can generate the ConsoleEvent type.
    raise HTTPException(status_code=501, detail="Envelope shape only — subscribe to /ws for the live stream.")


@api.get(
    "/events/subscribe-frame",
    response_model=SubscribeFrame,
    summary="WS filter frame shape (type-gen only; send frames on /ws)",
)
def get_subscribe_frame() -> SubscribeFrame:
    # Same type-gen trick as /events/envelope: documents the client→server
    # filter frame so the kit generates the SubscribeFrame type.
    raise HTTPException(status_code=501, detail="Frame shape only — send it as JSON on the /ws socket.")


# ── EVENT seam — the /ws bridge (sim_log records → ConsoleEvent stream) ──────
# reachy_app_maxim_seams.md § EVENT. One _EventHub per process: sim_log's
# publishing thread hands records to `sink()` (registered via
# register_sim_sink at app startup), which crosses into the event loop with
# call_soon_threadsafe and fans out to bounded per-connection queues.
# Backpressure: drop-oldest + a "dropped" meta-event; the publishing thread
# NEVER blocks. Filtering is per-connection via SubscribeFrame; meta-kinds
# (heartbeat/run/dropped/display) bypass filters — they carry stream/UI state.

_META_KINDS = frozenset({"heartbeat", "run", "dropped", "display", "identity"})
# OPT-IN kinds (contract 0.6.0): delivered ONLY to a connection whose
# SubscribeFrame names them in `kinds`. A new clean-tier kind is otherwise a
# broadcast to every unfiltered client, and existing consumers switch on
# "kind != X" — pulse's TurnStatus treats any non-heartbeat event as proof a
# turn is moving, so a health sample every 10 s would make a hung run look
# alive, and 360 samples an hour would crowd its 2000-event history ring.
# These are host samples, not run events: published without a run_id.
_OPT_IN_KINDS = frozenset({"health", "health_stall"})
_WS_QUEUE_MAXSIZE = 512
_TIER_ORDER = {"clean": 0, "bio": 1, "debug": 2}


class _WsConn:
    """One /ws connection: bounded queue + compiled filter + monotonic seq.

    All mutable state is touched ONLY on the event loop (enqueue via
    call_soon_threadsafe, filter updates from the receive task, drains from
    the sender loop) — no lock needed.
    """

    def __init__(self) -> None:
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_WS_QUEUE_MAXSIZE)
        self._seq = 0
        self.dropped = 0
        self.dropped_reported = 0
        self.warned_unserializable = False
        # Compiled filter (None on every axis = everything).
        self._tier_max: int | None = None
        self._subsystems: set[str] | None = None  # subsystem names, uppercased for matching
        self._kinds: set[str] | None = None  # lowercase ORDINARY kinds (a filter)
        self._opt_in: set[str] = set()  # opt-in kinds this connection asked for (additive)

    def apply_frame(self, frame: SubscribeFrame) -> None:
        """Each frame REPLACES the filter (send a full frame; all-None resets)."""
        from maxim.simulation.sim_logger import expand_channels

        self._tier_max = _TIER_ORDER[frame.tier] if frame.tier is not None else None
        # Uppercase for CASE-INSENSITIVE subsystem matching (review finding:
        # the one mixed-case canonical subsystem, "NAc", was unreachable via
        # raw-name channels — "nac"→"NAC" never equaled "NAc").
        self._subsystems = {s.upper() for s in expand_channels(frame.channels)} if frame.channels is not None else None
        kinds = {k.strip().lower() for k in frame.kinds} if frame.kinds is not None else None
        # Opt-in kinds named in `kinds` are ADDED to the stream, never a filter:
        # {kinds:["health"]} = everything plus health; {tier:"clean",
        # kinds:["health"]} = the clean tier plus health. Only the remaining
        # (ordinary) kinds narrow. Otherwise opting into health would starve a
        # client of every other event (delta review B-1).
        self._opt_in = (kinds & _OPT_IN_KINDS) if kinds is not None else set()
        if kinds is None:
            self._kinds = None
        else:
            ordinary = kinds - _OPT_IN_KINDS
            # Only-opt-ins → no ordinary filter (everything plus health). An
            # EXPLICITLY empty list keeps its 0.5.0 meaning: no ordinary events.
            self._kinds = None if (not ordinary and self._opt_in) else ordinary

    def matches(self, kind: str, tier: str, subsystem: str) -> bool:
        if kind in _OPT_IN_KINDS:
            return kind in self._opt_in
        if kind in _META_KINDS:
            return True
        if self._tier_max is not None and _TIER_ORDER.get(tier, 1) > self._tier_max:
            return False
        if self._subsystems is not None or self._kinds is not None:
            in_subsystems = self._subsystems is not None and subsystem.upper() in self._subsystems
            in_kinds = self._kinds is not None and kind in self._kinds
            if not (in_subsystems or in_kinds):
                return False
        return True

    def enqueue(self, evt: dict[str, Any]) -> None:
        """Assign seq + put; on full, drop the OLDEST (a seq gap = drops)."""
        evt["seq"] = self._seq
        self._seq += 1
        while True:
            try:
                self.queue.put_nowait(evt)
                return
            except asyncio.QueueFull:
                try:
                    self.queue.get_nowait()
                    self.dropped += 1
                except asyncio.QueueEmpty:  # pragma: no cover — single-threaded on the loop
                    pass


class _EventHub:
    """Process-wide fan-out point between sim_log's thread and /ws clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._conns: set[_WsConn] = set()
        self._run_id: str | None = None

    # ── lifecycle (event loop side) ──
    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            if self._loop is not None and self._loop is not loop:
                # Two live apps sharing the process-wide hub would fan out to
                # the first app's queues from the second app's loop —
                # violating _WsConn's loop-only contract. One server per
                # process by design; make the violation loud.
                logger.warning("EventHub.attach: replacing a live loop — two concurrent build_app() servers?")
            self._loop = loop

    def detach(self) -> None:
        with self._lock:
            self._loop = None

    def add_conn(self, conn: _WsConn) -> None:
        with self._lock:
            self._conns.add(conn)

    def remove_conn(self, conn: _WsConn) -> None:
        with self._lock:
            self._conns.discard(conn)

    # ── run correlation (run-thread side) ──
    def set_run(self, run_id: str | None) -> str | None:
        """Set the active run id; returns the PREVIOUS one so a nested scope
        (a talk turn) can restore rather than clobber a live adventure's id
        (review finding: an unconditional clear stranded the rest of a
        campaign's events with run_id=None)."""
        with self._lock:
            prev, self._run_id = self._run_id, run_id
        return prev

    # ── producers ──
    def sink(self, record: dict[str, Any]) -> None:
        """sim_log sink — runs on the PUBLISHING thread; enqueue-and-return."""
        from maxim.simulation.sim_logger import subsystem_wire_tier

        with self._lock:
            loop = self._loop
            run_id = self._run_id
            has_conns = bool(self._conns)
        if loop is None or not has_conns or loop.is_closed():
            return
        subsystem = str(record.get("subsystem", ""))
        evt = {
            "kind": subsystem.lower(),
            "tier": subsystem_wire_tier(subsystem),
            "seq": 0,  # per-connection; assigned at enqueue
            "run_id": run_id,
            "ts": time.time(),
            "elapsed_s": record.get("t"),
            "agent_id": record.get("agent_id"),
            "agent": record.get("agent"),
            "message": str(record.get("message", "")),
            # Shallow-copy at bridge time (review finding): the record's data
            # dict is the PRODUCER'S object; sim_log takes it by reference. A
            # producer mutating it after sim_log returns would race
            # send_json's iteration on the loop thread.
            "data": dict(record.get("data") or {}),
        }
        try:
            loop.call_soon_threadsafe(self._fanout, subsystem, evt)
        except RuntimeError:  # loop shut down between the check and the call
            return

    def publish(self, kind: str, message: str, data: dict[str, Any], *, run_scoped: bool = True) -> None:
        """Console-side events (kind='run', the opt-in health kinds), from any thread.

        ``run_scoped=False`` for events that are not about the active run (host
        health): stamping the run id would attribute a host sample to a run.
        """
        with self._lock:
            loop = self._loop
            run_id = self._run_id if run_scoped else None
        if loop is None or loop.is_closed():
            return
        evt = {
            "kind": kind,
            "tier": "clean",
            "seq": 0,
            "run_id": run_id,
            "ts": time.time(),
            "elapsed_s": None,
            "agent_id": None,
            "agent": None,
            "message": message,
            "data": data,
        }
        try:
            loop.call_soon_threadsafe(self._fanout, "", evt)
        except RuntimeError:
            return

    # ── fan-out (event loop side) ──
    def _fanout(self, subsystem: str, evt: dict[str, Any]) -> None:
        from maxim.simulation.sim_logger import CONVERSATION_SUBSYSTEMS

        # The one choke point both ``sink`` and ``publish`` reach (#1801 S2): every string in the event is
        # URL-reduced before any connection sees it, except the conversation sim_log sends whole, so the person sees
        # full links in the chat (owner, 2026-11-25).
        if subsystem not in CONVERSATION_SUBSYSTEMS:
            evt = url_scrubbed(evt)
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            if conn.matches(evt["kind"], evt["tier"], subsystem):
                # Copy: seq is per-connection and queues must not share the dict.
                conn.enqueue(dict(evt))


_event_hub = _EventHub()


def _trust_with_extra_origins(extra_trusted_origins: Sequence[str], sandbox: _SandboxPolicy | None) -> _TrustPolicy:
    """The trust policy, widened by an embedder's ``extra_trusted_origins`` (A9). Extracted from build_app."""
    trust = _trust_policy()
    if extra_trusted_origins:
        from maxim.runtime.config_loader import ConfigurationError

        if isinstance(extra_trusted_origins, str):  # a bare string iterates as characters — baffle loudly
            raise ConfigurationError(
                "build_app: extra_trusted_origins must be a sequence of origins, not a bare string — "
                f"pass [{extra_trusted_origins!r}]"
            )
        if sandbox is not None:
            # Cross-confirmed review BLOCKER: sandbox mode is the ONE state
            # with bearer auth OFF (the authenticating proxy owns the edge);
            # admitting a LAN origin there serves a TOKENLESS console to that
            # LAN. The two deployment claims cannot both be true — refuse.
            raise ConfigurationError(
                "build_app: extra_trusted_origins cannot be combined with console.sandbox — sandbox "
                "turns engine auth OFF for an authenticating proxy's edge; a device embedder must "
                "run with sandbox off so the bearer token guards its LAN bind"
            )
        extra = _canonical_origin_list(
            extra_trusted_origins, source="build_app(extra_trusted_origins=…)"
        )  # loud on junk, like the config list
        extra_hosts = {h for origin in extra if (h := urlsplit(origin).hostname)}
        trust = _TrustPolicy(
            allowed_origins=trust.allowed_origins | extra,
            allowed_hosts=trust.allowed_hosts | frozenset(extra_hosts),
        )
    return trust


def _install_history_state(app: Any, *, sandbox: _SandboxPolicy | None, health_monitor: bool) -> None:
    """Run history + health state (contract 0.6.0), set once at build_app."""
    from maxim.console.health import shared_health_log
    from maxim.console.run_store import CursorSigner
    from maxim.utils.paths import console_health_log

    app.state.cursor_signer = CursorSigner()  # per app: a cursor never outlives its server
    app.state.health_monitor = bool(health_monitor)
    # ONE log per file per process: two apps on one data home share it. Each
    # app acquires with its own entry (none under sandbox), so the first app
    # on a path cannot decide whether a later one streams health.
    app.state.health_log = shared_health_log(console_health_log())
    # Not about the active run → no run_id. `_event_hub` is process-global, so
    # every non-sandbox app's entry is the SAME publisher (F3) and the shared
    # log fans an event out once per hub. The producer gate is still exact only
    # for one app per process, the deployment shape: the hub reaches every
    # app's /ws connections (#1291).
    app.state.health_publish = None if sandbox is not None else _publish_health


@contextlib.contextmanager
def _health_serving(app: Any) -> Any:
    """Health capture for the life of the server (contract 0.6.0).

    Swallowed exceptions are captured whenever the app is serving (the degraded
    view needs every fire); the sampler only when asked — it shells out
    (nvidia-smi, memory probes) every interval, so `maxim serve` opts in and
    tests/embedders do not by default. NEVER under sandbox: health is closed to
    a public visitor on every surface, and the producer is where that gate
    belongs — a REST refusal is no refusal if the same data rides /ws.

    A context manager of its own so its teardown can never skip the lifespan's
    drain/stop of the handle, which persists a Talk-only session's substrate.
    """
    health_log = app.state.health_log
    sample = bool(app.state.health_monitor) and _sandbox_of(app) is None
    publish = app.state.health_publish
    health_log.acquire(sample=sample, publish=publish)
    try:
        yield
    finally:
        health_log.release(sample=sample, publish=publish)


def _publish_health(kind: str, data: dict[str, Any]) -> None:
    """The /ws publisher for health events: one function for the one process-wide hub."""
    _event_hub.publish(kind, _health_message(kind, data), data, run_scoped=False)


def _health_message(kind: str, data: dict[str, Any]) -> str:
    """One human line for a health event on /ws (the payload is in ``data``)."""
    if kind == "health_stall":
        wedged = data.get("wedged_s")
        why = "no call in flight" if wedged is None else f"its call wedged {wedged:.0f}s"
        return f"stall: a planning turn outstanding {data.get('outstanding_s', 0):.0f}s ({why})"
    return ""


# ── app factory ─────────────────────────────────────────────────────────────


def _drain_and_stop_handle(
    *,
    deadline: Deadline | None = None,
    run_join_s: float = 30.0,
    campaign_wait_s: float = 60.0,
    talk_join_s: float = 20.0,
) -> bool:
    """Join a live run (bounded), then stop the handle. Blocking; call off-loop. True when the stop finished.

    Module-level (not a closure in the lifespan) so the shutdown contract can
    be tested without driving uvicorn, and so an operator wrapper — the
    sandbox broker's "end session" — can call the same thing the lifespan does.

    ``deadline`` (#1438 PR 1b) makes this a PROCESS OWNER's stop, for a caller that is ending the process (the
    lifespan, a broker ending the session): an overrun leaves the request set, and every loop or LLM worker started in
    this process afterwards is born stopped until the next console start refuses. A caller that keeps serving passes
    no ``deadline``. It requests the process stop first (a running loop ends at its next tick, an in-flight LLM call
    is abandoned), each wait takes ``min(its cap, a share)``, and the request (made here, or inherited from the
    lifespan or a signal through first-wins) is cleared only if the stop FINISHED — the run thread gone and
    ``handle.stop`` returning True.
    Without ``deadline``: today's caps, no request.
    """
    request = request_stop("console stop", deadline) if deadline is not None else None
    # The tighter of the caller's deadline and the (possibly inherited, first-wins) request's.
    bound = request.deadline.sub(deadline.remaining()) if request is not None and deadline is not None else None
    with _handle_lock:
        handle = _handle
        run_thread = _active_run["thread"]
    if run_thread is not None and run_thread.is_alive():
        run_thread.join(timeout=bound.share(0.4).cap(run_join_s) if bound is not None else run_join_s)
    finished = True
    if handle is not None:
        if bound is None:
            stopped = handle.stop(campaign_wait_s=campaign_wait_s, talk_join_s=talk_join_s)
        else:
            stopped = handle.stop(deadline=bound, campaign_wait_s=campaign_wait_s, talk_join_s=talk_join_s)
        finished = stopped is True
    # Judged AFTER handle.stop: a run that outlived its join share usually ends inside the campaign-lock wait.
    finished = finished and (run_thread is None or not run_thread.is_alive())
    if request is not None:
        if finished:
            clear_stop_request(expected=request)
        else:
            logger.error(
                "Console stop overran (%s): a run, campaign or session end is still running, a session end was "
                "abandoned and dropped the stop's after-steps (session_after_steps_dropped), or an adventure's "
                "AUT-live walk is still owed or its lease restore failed (#1866 PR 3)",
                request.reason,
            )
    return finished


def _resolve_stop_budget(stop_budget_s: float | None) -> float:
    """The console's stop budget (#1438 PR 1b): the embedder's ``build_app(stop_budget_s=)``, else config
    ``console.stop_budget_s`` (default 15 s, inside pulse's ~20 s kill)."""
    if stop_budget_s is None:
        return float(_resolve("console.stop_budget_s", None))
    budget = float(stop_budget_s)
    if not (0 < budget < math.inf):  # as the config path refuses: zero skips every wait, NaN passes a `< 0` check
        raise ValueError(f"stop_budget_s must be a finite number of seconds above 0, got {stop_budget_s!r}")
    return budget


def _make_lifespan(stop_budget_s: float) -> Callable[[FastAPI], Any]:
    """The console app's lifespan: the event sink up, the health monitor, and on shutdown the bounded stop."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> Any:
        pending = current_stop()
        if pending is not None:  # an earlier stop overran: loops and LLM workers built now would be born stopped
            raise StopStillPending(pending.reason)
        # EVENT seam: bridge sim_log records into the hub for /ws fan-out.
        from maxim.simulation.sim_logger import register_sim_sink, unregister_sim_sink

        _event_hub.attach(asyncio.get_running_loop())
        # Registering the sink is SUFFICIENT: sim_log dispatches to sinks
        # independently of `_sim_active` (the terminal-verbosity switch a sim
        # owns and turns OFF at every campaign end). The console deliberately
        # does NOT call enable_sim_logging — that would also opt this
        # long-lived process into the in-memory record trail and the stdout
        # print path, neither of which a server wants.
        register_sim_sink(_event_hub.sink)
        try:
            with _health_serving(app):
                yield
        finally:
            # Shutdown: server exit mid-campaign would otherwise kill the
            # daemon run thread with the hippocampus capture queue unflushed —
            # silent learning loss. Join the live run (bounded) BEFORE stopping
            # so the campaign's own session-end wins when it can (post-merge
            # review Exec #4); then stop() — idempotent, safe when no adventure
            # ever ran. Both live INSIDE the finally (sandbox audit): the sink
            # unregistration was already exception-safe, but the drain/stop sat
            # after the block, so an exception through shutdown skipped the
            # one step that persists a Talk-only session's substrate — a Talk
            # loop writes nothing to disk until it is stopped. The stop runs
            # before the sink is released (uvicorn has already closed every
            # /ws connection by the time lifespan shutdown is delivered, so
            # nothing is listening — the order is about the sink's own
            # finally: a raising stop() cannot strand the registration).
            try:
                await _lifespan_shutdown(stop_budget_s)
            finally:
                unregister_sim_sink(_event_hub.sink)
                _event_hub.detach()

    return _lifespan


def _install_middleware_and_api(app: FastAPI) -> None:
    """The guard, the shutdown answer and the API router, in that order (extracted from ``build_app``, #1902)."""
    app.add_middleware(_GuardMiddleware)
    app.add_middleware(_ShutdownMiddleware)  # added last = outermost: a cancel anywhere inside is answered
    app.include_router(api)


async def _lifespan_shutdown(stop_budget_s: float) -> None:
    """Request the process stop and run the drain within its deadline; RETURN at the deadline (#1438 PR 1b).

    A signal's earlier request wins, and its deadline is the one used. The drain runs on a dedicated daemon thread,
    never ``asyncio.to_thread``: that executor is joined at loop close (up to 300 s, unbounded on 3.10) and again at
    exit. On overrun the request stays set, so the next console start in this process refuses (``StopStillPending``).
    """
    request = request_stop("console lifespan", Deadline.after(stop_budget_s))
    loop = asyncio.get_running_loop()
    done: asyncio.Future[bool] = loop.create_future()

    def _settle(result: bool) -> None:
        if not done.done():
            done.set_result(result)

    def _run() -> None:
        result = False
        try:
            result = _drain_and_stop_handle(deadline=drain_deadline)
        except Exception:
            logger.exception("Console stop failed")
        finally:
            try:
                loop.call_soon_threadsafe(_settle, result)
            except RuntimeError:  # the loop closed after an overrun; nothing is waiting
                logger.warning("Console stop finished after the server's event loop closed (complete=%s)", result)

    # The drain finishes a moment before the lifespan stops waiting, so a stop that finished in budget is never
    # reported as an overrun by the race between the two.
    drain_deadline = request.deadline.sub(max(0.0, request.deadline.remaining() - _STOP_REPORT_RESERVE_S))
    threading.Thread(target=_run, name="console-stop", daemon=True).start()
    try:
        await asyncio.wait_for(asyncio.shield(done), timeout=max(0.0, request.deadline.remaining()))
    except asyncio.TimeoutError:
        logger.error(
            "console_stop_overran: the stop did not finish within its budget (%s); it continues on a daemon thread "
            "and the stop request stays set",
            request.reason,
        )


def build_app(
    ui_dist: Path | None = None,
    ui_source: str = "none",
    *,
    auth_token: Any = _READ_TOKEN_FROM_DISK,
    extra_trusted_origins: Sequence[str] = (),
    pairing_announcer: Any = None,
    pairing_ready: Callable[[], bool] | None = None,
    health_monitor: bool = False,
    stop_budget_s: float | None = None,
) -> FastAPI:
    """Construct the Console FastAPI app. ``ui_dist`` = the built static bundle.

    ``ui_source`` records HOW that bundle was chosen (flag / config / packaged)
    so /api/identity can report it — "which UI am I serving, and why" is half
    of any contract-mismatch investigation. The sandbox policy is resolved
    here, once, and carried on ``app.state.sandbox``. ``auth_token``
    (keyword-only) is the console bearer credential: leave it defaulted to
    read ``~/.config/maxim/console_token`` from disk (``run_serve`` ensures
    that file exists first), or inject a value directly (tests, embedders).
    ``None`` — injected or read from an absent file — FAILS CLOSED: every
    authed surface refuses.

    ``extra_trusted_origins`` (keyword-only) is for an EMBEDDER that
    deliberately serves this app on a non-loopback interface (the Reachy
    device app binding its LAN address): each entry is admitted to the trust
    policy as a ``console.allowed_origins`` entry would be — its host passes
    the Host guard, the origin passes the CSRF/``/ws`` Origin guard. Entries
    canonicalize LOUDLY (junk raises ``ConfigurationError`` at build time,
    same as the config list). This widens the browser-relay trust guard
    ONLY — bearer auth is unaffected and stays fail-closed, which is exactly
    why the parameter REFUSES to combine with sandbox mode below: sandbox is
    the one state with bearer auth OFF (a proxy owns that edge), so a
    device-embedder edge and a proxy-owned edge are contradictory deployment
    claims — composed, a leftover ``console.sandbox=true`` would turn the
    LAN bind into a tokenless open console (two-lens review, both lenses
    independently). Default ``()`` keeps every existing caller
    byte-identical.

    ``pairing_announcer`` (keyword-only) arms the spoken-code pairing surface
    (A9.1): a callable ``(code: str) -> None`` that makes the DEVICE announce
    the 6-digit code in the room (TTS on the robot). ``None`` (default) keeps
    ``/api/pair/*`` refusing on every plain ``maxim serve`` — the surface only
    exists where an embedder explicitly wires a speaker. The callable runs on
    a daemon thread; it MUST NOT log the code (A7). Refused under sandbox
    mode for the same reason as ``extra_trusted_origins``: sandbox has no
    engine token to hand out.

    ``pairing_ready`` (keyword-only, needs ``pairing_announcer``) is read on
    every request: while it returns False, ``/api/hello`` reports ``pairing:
    "none"`` and ``/api/pair/*`` refuse with 409, exactly as without an
    announcer. A device whose voice is still provisioning (no network at boot)
    thus offers only the paste path, and the by-ear path appears once the voice
    has spoken (it loaded AND synthesized audible audio once: standard R1,
    #1334), without a restart (``models/audio/tts.py::VoiceProvisioner``,
    #1268 follow-up F1). It reveals only that coarse pairing state, which
    ``/api/hello`` already reports.
    """
    sandbox = _sandbox_policy()
    if sandbox is not None:
        logger.info(
            "console sandbox mode ON: probe(url)/setup/mesh/diagnose closed; /ws origins=%s; input cap=%d chars",
            sorted(sandbox.allowed_origins),
            sandbox.max_input_chars,
        )
    global _SERVED_UI_DIST
    # Recorded only if the bundle is ACTUALLY servable. Recording the requested
    # path unconditionally meant a typo'd --ui-dist reported ui_source="flag"
    # with a path, while `/` served the "no UI installed" page — identity
    # lying about precisely the thing it exists to explain.
    _mountable = bool(ui_dist) and Path(ui_dist).is_dir()
    _SERVED_UI_DIST = (Path(ui_dist) if _mountable else None, ui_source if _mountable else "none")
    app = FastAPI(
        title="Maxim Console",
        # Single source of truth with the UI contract check — a bundle's
        # maxim-ui.json::contract_version is compared against this exact value.
        version=CONSOLE_CONTRACT_VERSION,
        summary="Localhost Console backend + the OpenAPI facade contract for maxim-pulse.",
        lifespan=_make_lifespan(_resolve_stop_budget(stop_budget_s)),
    )
    app.state.sandbox = sandbox
    _install_history_state(app, sandbox=sandbox, health_monitor=health_monitor)
    app.state.trust = _trust_with_extra_origins(extra_trusted_origins, sandbox)
    _install_pairing(app, pairing_announcer, pairing_ready, sandbox=sandbox, auth_token=auth_token)
    _install_auth_token(app, auth_token)
    _install_middleware_and_api(app)

    @app.websocket("/ws")
    async def ws_events(websocket: WebSocket) -> None:
        """EventClient stream (EVENT seam) — sim_log records + meta-kinds.

        Server→client: ConsoleEvent envelopes (v2). Client→server: optional
        SubscribeFrame JSON messages; each frame REPLACES the connection's
        filter. Heartbeats fire when the stream is idle; a "dropped" meta-event
        reports backpressure losses (seq gaps mark where). Host, bearer-auth
        and non-sandbox Origin rules already ran in _GuardMiddleware (before
        accept); only sandbox's stricter origin-REQUIRED rule lives here,
        beside the policy it belongs to.
        """
        sandbox = _sandbox_of(websocket.app)
        if sandbox is not None:
            # Browsers cannot set headers on a WebSocket upgrade, but they DO
            # send Origin and a page cannot forge it — so under sandbox mode a
            # stray page on the visitor's browser cannot read the session
            # stream. Refused BEFORE accept: the handshake itself fails.
            # Stricter than the trust guard: sandbox REQUIRES a listed origin
            # (a missing Origin is refused too — every legitimate sandbox
            # client is a browser page on a listed origin).
            origin = _canonical_origin(websocket.headers.get("origin") or "")
            if origin is None or origin not in sandbox.allowed_origins:
                logger.warning("refusing /ws upgrade from origin %r (sandbox mode)", origin or "<none>")
                await websocket.close(code=1008)  # policy violation
                return
        # Subprotocol negotiation. The browser token transport offers
        # ["maxim-console-v1", "maxim.bearer.<t>"]; the RFC obliges the server
        # to select from the offered list, and browsers FAIL the connection
        # when they offered protocols and the server selected none — so a
        # client that offered subprotocols WITHOUT the app protocol would
        # authenticate, be accepted, and then die client-side looking exactly
        # like an auth failure (review fold, executor lens). Refuse it loudly
        # at the handshake instead; the token subprotocol is never echoed
        # back. Native clients that offered nothing get a plain accept.
        offered = websocket.headers.get("sec-websocket-protocol", "")
        offered_set = {p.strip() for p in offered.split(",") if p.strip()}
        if offered_set and _WS_APP_SUBPROTOCOL not in offered_set:
            logger.warning(
                "refusing /ws upgrade: subprotocols offered without %r — a browser would drop the "
                "accepted socket client-side; offer the app subprotocol beside the bearer entry",
                _WS_APP_SUBPROTOCOL,
            )
            await websocket.close(code=1008)  # policy violation
            return
        await websocket.accept(subprotocol=_WS_APP_SUBPROTOCOL if offered_set else None)
        conn = _WsConn()

        # Identity FIRST, before any stream event: a client should know what it
        # is attached to before it starts interpreting what that thing says.
        # ENQUEUED (not sent directly) so its seq comes from the connection
        # counter — a hardcoded seq=0 collided with the first real event's
        # seq 0 and made every client's gap detector report a phantom drop on
        # every connection, violating the monotonic-seq contract this branch
        # itself bumped. Enqueued BEFORE add_conn so it cannot be overtaken.
        try:
            ident = _identity_for(websocket.app)
            conn.enqueue(
                ConsoleEvent(
                    kind="identity",
                    tier="clean",
                    seq=0,  # replaced by enqueue()
                    ts=time.time(),
                    message=f"pymaxim {ident.package_version} (contract {ident.contract_version})",
                    data=ident.model_dump(),
                ).model_dump()
            )
        except Exception:
            logger.warning("could not build /ws identity frame", exc_info=True)
        _event_hub.add_conn(conn)

        async def _recv_frames() -> None:
            while True:
                try:
                    msg = await websocket.receive_json()
                    frame = SubscribeFrame.model_validate(msg)
                except (ValueError, KeyError):
                    # Malformed frame — keep the current filter. ValueError
                    # covers both json.JSONDecodeError (non-JSON text) and
                    # pydantic ValidationError; KeyError is starlette's raise
                    # for a binary frame. Cross-confirmed review finding: any
                    # of these previously killed the recv task and escaped the
                    # endpoint as an unhandled ASGI exception.
                    continue
                conn.apply_frame(frame)

        recv_task = asyncio.create_task(_recv_frames())
        try:
            await _pump_ws_events(websocket, conn, recv_task)
        finally:
            _event_hub.remove_conn(conn)
            recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                await recv_task

    # Static Console bundle at "/", or a clear "not installed" page.
    if ui_dist is not None and Path(ui_dist).is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dist), html=True), name="console")
    else:

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def _no_ui() -> str:
            where = f" (looked in {ui_dist})" if ui_dist else ""
            packaged = packaged_ui_dist()
            why = (
                ""
                if packaged is not None
                else (
                    "<p>This build ships no vendored bundle — that is normal for a "
                    "source checkout (the release wheel includes one).</p>"
                )
            )
            return (
                "<h1>Maxim Console API is running</h1>"
                f"<p>No Console UI bundle installed{where}. The API + OpenAPI schema are live at "
                "<a href='/docs'>/docs</a> and <a href='/openapi.json'>/openapi.json</a>.</p>"
                f"{why}"
                "<p>Point at a built bundle with <code>maxim serve --ui-dist &lt;path&gt;</code>, "
                "persist it with <code>maxim config set console.ui_dist &lt;path&gt;</code>, "
                "or vendor one in with <code>python scripts/vendor_console_ui.py &lt;path&gt;</code>.</p>"
            )

    # OpenAPI: declare the bearer scheme + 401 shape (contract 0.4.0, design
    # A6). Enforcement is _GuardMiddleware's — this block only makes the
    # contract SAY so, per-operation, with /api/hello left security-free. The
    # trust guard's 400/403/415 stay out (legitimate clients never see them).
    _base_openapi = app.openapi

    def _openapi_with_auth() -> dict[str, Any]:
        schema = _base_openapi()  # FastAPI caches on app.openapi_schema
        components = schema.setdefault("components", {})
        components.setdefault("securitySchemes", {})["consoleToken"] = {
            "type": "http",
            "scheme": "bearer",
            "description": (
                "The console token (maxim serve --show-token). Browser /ws clients offer the "
                f"'{_WS_BEARER_PREFIX}<token>' subprotocol instead — upgrade headers are unavailable there."
            ),
        }
        unauthorized = {
            "description": "Missing or invalid console token.",
            "content": {
                "application/json": {"schema": {"type": "object", "properties": {"detail": {"type": "string"}}}}
            },
        }
        for path, ops in schema.get("paths", {}).items():
            if path in _AUTH_EXEMPT_PATHS:
                continue
            for op in ops.values():
                if isinstance(op, dict) and "responses" in op:
                    op["security"] = [{"consoleToken": []}]
                    op["responses"].setdefault("401", unauthorized)
        return schema

    app.openapi = _openapi_with_auth  # type: ignore[method-assign]

    return app


# ── device (embedder) handoff ───────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class ConsoleHandoff:
    """The sign-in handoff for a device-embedded console (Reachy app).

    ``url`` carries the console token in the URL FRAGMENT (``/#token=…``) —
    a fragment never leaves the browser, so it cannot reach access logs
    (design A5); the UI's fragment bootstrap consumes it, stores it, and
    strips the address bar. ``origin`` is the matching ``scheme://host:port``
    to pass to :func:`build_app` as ``extra_trusted_origins``.

    A7 contract: ``url`` CONTAINS the token. Hand it only to the deliberate
    owner-facing surface (the Pollen dashboard's ``custom_app_url`` — the ⚙️
    icon on the running app's tile); never a logger. ``repr()``/``str()``
    redact it so an accidental log of the OBJECT leaks nothing.
    """

    url: str
    origin: str

    def __repr__(self) -> str:  # tokens must not leak through debug output
        from maxim.runtime.config_loader import SECRET_REDACTED

        return f"ConsoleHandoff(url='{self.origin}/#token={SECRET_REDACTED}', origin={self.origin!r})"

    __str__ = __repr__


def device_console_handoff(host: str, port: int = 8765) -> ConsoleHandoff:
    """Mint-or-reuse the console token and return the device sign-in handoff.

    The seam a device bootstrap (maxim-pulse ``apps/reachy``) calls so the
    bootstrap stays thin glue: ONE call here, pass ``[handoff.origin]`` to
    ``build_app`` — all auth logic stays in pymaxim.

    A9.1 AMENDMENT (2026-09-04, vendor fact from reachy_mini 1.8.3): on the
    real robot the Pollen daemon obtains ``custom_app_url`` by REGEX over the
    app's ``main.py`` at dashboard LIST time (``local_common_venv.py::
    _get_custom_app_url_from_file``) — a runtime assignment is read by
    NOTHING there, so ``handoff.url`` CANNOT ride the ⚙️ link on-device; only
    a build-time string literal can. The consumer sign-in path is therefore
    the spoken-code pairing surface (``/api/pair/*`` + ``pairing_announcer``,
    decision A9.1); this seam remains correct and REQUIRED for the rest: the
    token exists before the first request, and ``origin`` feeds
    ``extra_trusted_origins``. ``url`` still works wherever the class
    attribute is read by import (shared-venv desktop daemons) or a human is
    handed the link directly. Token storage is the same
    ``~/.config/maxim/console_token`` file ``maxim serve`` uses
    (:func:`maxim.tunnel.keys.ensure_console_token`; 0600 from creation), so
    ``--show-token`` / ``--rotate-token`` and per-request disk re-read (A7
    rotation) all keep working on-device — with ONE rotation caveat (review
    fold): the ⚙️ link was assigned at bootstrap, so after ``--rotate-token``
    it carries the DEAD token and lands on the paste screen until the app
    restarts and re-calls this seam. Rotation still locks every device out
    immediately; re-minting the link just needs the restart.

    Trust statement (the embedder MUST declare this in its privacy notes):
    anyone who can open the robot's dashboard can click the app's ⚙️ link and
    is signed in to the console. That is Pollen's existing dashboard trust
    boundary — whoever reaches the dashboard already commands the robot —
    and it is the vendor's ONLY owner-facing app surface (no per-app secret
    store, no log panel), so the credential rides it rather than a wider one
    (contrast: a first-comer LAN pairing window would ADD an unauthenticated
    network path; this adds none).

    Raises :class:`maxim.exceptions.KeyFileUnusable` when a token file exists but cannot be used (unreadable, a
    directory, oversized): it is never overwritten, since that would log out every device with no message (#1402).
    """
    from maxim.tunnel.keys import ensure_console_token

    # Trailing-dot FQDNs (mDNS/avahi hand back the absolute form) are stripped
    # to mirror _request_host — kept, "reachy.local." matches NEITHER the Host
    # a browser sends nor its own stripped form: every request 400s, including
    # from the handoff URL itself (review fold, probe-confirmed lockout).
    host = (host or "").strip().rstrip(".")
    if not 0 < int(port) < 65536:
        from maxim.runtime.config_loader import ConfigurationError

        raise ConfigurationError(f"device_console_handoff: port {port!r} is not a connectable TCP port")
    origin = _canonical_origin(f"http://{host}:{port}" if ":" not in host else f"http://[{host}]:{port}")
    if origin is None:
        from maxim.runtime.config_loader import ConfigurationError

        raise ConfigurationError(f"device_console_handoff: {host!r}:{port!r} does not form a valid origin")
    return ConsoleHandoff(url=f"{origin}/#token={ensure_console_token()}", origin=origin)


# ── CLI runner ──────────────────────────────────────────────────────────────


def _print_console_token(*, rotate: bool) -> int:
    """`maxim serve --show-token` / `--rotate-token`: print the token, or why it cannot be read or rotated (#1402)."""
    from maxim.exceptions import KeyFileUnusable
    from maxim.tunnel.keys import rotate_console_token

    if not rotate:
        shown = _ensure_token_or_report()
        if shown is None:
            return 2
        print(shown)
        return 0
    try:
        rotated = rotate_console_token()
    except KeyFileUnusable as e:  # the creation lock is held by another maxim process
        print(f"maxim serve: {e}\nmaxim serve: {e.fix_hint}", flush=True)
        return 2
    print("maxim serve: console token ROTATED — every signed-in device is now logged out.")
    print(rotated)
    return 0


def _ensure_token_or_report() -> str | None:
    """`maxim serve`'s console token, or None after printing why an existing token file cannot be used (#1402)."""
    from maxim.exceptions import KeyFileUnusable
    from maxim.tunnel.keys import ensure_console_token

    try:
        return ensure_console_token()
    except KeyFileUnusable as e:
        print(f"maxim serve: {e}", flush=True)
        print(f"maxim serve: {e.fix_hint}", flush=True)
        return None


def _resolve(field_path: str, cli_value: Any) -> Any:
    from maxim.runtime.config_loader import resolve_setting

    # resolve_setting returns (value, source); we only need the value here.
    result = resolve_setting(field_path, cli_value=cli_value)
    return result[0] if isinstance(result, tuple) else result


class _MaximServer(uvicorn.Server):
    """``maxim serve``'s uvicorn server: its shutdown requests the process stop FIRST (#1438 PR 1b).

    uvicorn swaps in its own SIGINT/SIGTERM handlers while serving and re-raises the signal only after lifespan
    shutdown (``Server.capture_signals``), so handlers installed before ``run`` never fire in time. ``handle_exit``
    (signal context) only records the signal; ``shutdown`` (run by uvicorn once its main loop sees ``should_exit``,
    BEFORE it closes connections and waits for open requests) makes the request, so running loops and in-flight LLM
    calls start abandoning at the signal, not at lifespan time. With no signal recorded (an embedder or a test set
    ``should_exit``) the reason is ``"server shutdown"``. The request can never keep ``super().shutdown()`` from
    running."""

    def __init__(self, config: uvicorn.Config, *, stop_budget_s: float) -> None:
        super().__init__(config)
        self._stop_budget_s = stop_budget_s
        self._stop_signal: int | None = None

    def handle_exit(self, sig: int, frame: Any) -> None:
        if self._stop_signal is None:
            self._stop_signal = sig
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets: Any = None) -> None:
        try:
            sig = self._stop_signal
            reason = "server shutdown" if sig is None else f"signal {signal.Signals(sig).name}"
            request_stop(reason, Deadline.after(self._stop_budget_s))
        except Exception:
            logger.exception("Could not request the process stop at server shutdown")
        finally:
            await super().shutdown(sockets=sockets)


def _serve(app: FastAPI, *, port: int, stop_budget_s: float) -> int:
    """Run ``app`` on 127.0.0.1 like ``uvicorn.run`` (Ctrl+C swallowed; a failed startup exits 3), under
    :class:`_MaximServer` with uvicorn's own wait for open requests bounded to a quarter of the stop budget."""
    config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="info", timeout_graceful_shutdown=max(1, int(stop_budget_s / 4))
    )
    server = _MaximServer(config, stop_budget_s=stop_budget_s)
    with contextlib.suppress(KeyboardInterrupt):
        server.run()
    if not server.started:
        sys.exit(STARTUP_FAILURE)  # uvicorn.run's exit code when the server never started
    return 0


def _token_not_shown() -> str:
    """Where to read the token instead. The path is the token file's real one (``maxim_config_dir``: XDG_CONFIG_HOME,
    APPDATA), never a hardcoded ``~/.config``; ``--show-token`` prints to any stdout, so it is not called terminal-only."""
    from maxim.tunnel.keys import CONSOLE_KEY_NAME, key_file_path

    return (
        "maxim serve → the console token is not printed here: stdout is not a terminal, so this line may be kept in a "
        "log (on a robot, the journal its daemon serves on the LAN). Get it with `maxim serve --show-token`, or read "
        f"{key_file_path(CONSOLE_KEY_NAME)} (0600)."
    )


def _print_serve_banner(*, port: int, token: str | None, ui_dist: Path | None) -> None:
    """``maxim serve``'s sign-in banner. The token is printed only to a terminal: a redirected
    stdout (a log file, launchd, the Reachy app runner, whose stdout is the journal its daemon serves unauthenticated on
    the LAN) gets the URL without it and where to read it."""
    if token is not None and not sys.stdout.isatty():
        print(f"maxim serve → http://127.0.0.1:{port}  (sign in with the console token)", flush=True)
        print(_token_not_shown(), flush=True)
        return
    if token is not None and ui_dist is not None:
        # FRAGMENT, not query: a #token never reaches the server, so it cannot
        # land in access logs (design A5). The UI reads it, stores it, and
        # strips it from the address bar; every later visit needs no token.
        print(f"maxim serve → http://127.0.0.1:{port}/#token={token}", flush=True)
        print(
            "maxim serve → open the URL above (the token signs this browser in once; --show-token reprints)",
            flush=True,
        )
        print(
            "maxim serve → /docs and /openapi.json require the Bearer token (API clients, not browsers)",
            flush=True,
        )
    elif token is not None:
        # No UI bundle: a #token= URL would land on the static fallback page,
        # which cannot consume it, and /docs 401s in a browser (review fold) —
        # hand the operator the working form instead.
        print(f"maxim serve → http://127.0.0.1:{port}  (no UI bundle; API is Bearer-authenticated)", flush=True)
        print(
            f'maxim serve → e.g.  curl -H "Authorization: Bearer {token}" http://127.0.0.1:{port}/api/identity',
            flush=True,
        )
    else:
        print(f"maxim serve → http://127.0.0.1:{port}  (API docs: /docs · schema: /openapi.json)", flush=True)


def run_serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="maxim serve",
        description="Run the localhost Maxim Console.",
        epilog=(
            "Sandbox mode (for a proxied, single-visitor deployment): set "
            f"{_SANDBOX_ENV}=1 to close /api/probe (url form), /api/setup/mesh and "
            f"/api/diagnose, refuse /ws upgrades whose Origin is not in {_SANDBOX_ORIGINS_ENV} "
            f"(comma-separated), and cap run input at {_SANDBOX_MAX_INPUT_ENV} characters "
            f"(default {_SANDBOX_DEFAULT_MAX_INPUT_CHARS}). The bind stays 127.0.0.1; "
            "under sandbox mode authentication is the proxy's job — in every other mode the "
            "console requires its bearer token (printed at start; --show-token / "
            "--rotate-token). A browser-relay guard is always on: Hosts and browser Origins "
            f"outside loopback + {_SANDBOX_ORIGINS_ENV} are refused (DNS-rebinding / "
            "cross-site request protection)."
        ),
    )
    ap.add_argument("--port", type=int, default=None, help="Port (default: config console.port / 8765).")
    ap.add_argument("--ui-dist", default=None, help="Path to the built Console static bundle.")
    ap.add_argument(
        "--show-token",
        action="store_true",
        help="Print the console token (creating it if absent) and exit — no server.",
    )
    ap.add_argument(
        "--rotate-token",
        action="store_true",
        help="Generate a NEW console token (logging out every device) and exit — no server.",
    )
    ap.add_argument(
        "--dump-openapi",
        nargs="?",
        const=str(_OPENAPI_SNAPSHOT),
        default=None,
        metavar="PATH",
        help="Write the OpenAPI schema to PATH (default: the committed snapshot) and exit — no server.",
    )
    args = ap.parse_args(argv)

    if args.dump_openapi is not None:
        out = Path(args.dump_openapi)
        out.write_text(json.dumps(openapi_schema(), indent=2, sort_keys=True) + "\n")
        print(f"wrote OpenAPI schema → {out}")
        return 0

    if args.show_token or args.rotate_token:
        return _print_console_token(rotate=args.rotate_token)

    port = int(_resolve("console.port", args.port))
    # Fail at start, not on the first Talk request, if the configured agent id
    # is unusable (reserved name / not a single path segment).
    try:
        agent_id = _console_agent_id()
        sandbox_on = _sandbox_policy() is not None
        _trust_policy()  # malformed console.allowed_origins fails HERE, not on the first request
    except Exception as e:  # ConfigurationError from the loader
        print(f"maxim serve: {e}")
        return 2
    # CLI > config > PACKAGED bundle. `_resolve` already applies CLI > env >
    # config; the packaged vendored bundle is the final fallback so a plain
    # `pip install pymaxim[console] && maxim serve` just works.
    config_ui_dist = _resolve("console.ui_dist", args.ui_dist)
    ui_dist = resolve_ui_dist(args.ui_dist, config_ui_dist)
    ui_source = "flag" if args.ui_dist else ("config" if config_ui_dist else ("packaged" if ui_dist else "none"))
    check_ui_contract(ui_dist)

    # Ensure the credential BEFORE building the app (build_app only READS —
    # fail-closed by construction); skipped under sandbox, where the proxy
    # owns the edge and the engine deliberately demands no token.
    token: str | None = None
    if not sandbox_on:
        token = _ensure_token_or_report()
        if token is None:
            return 2

    # `maxim serve` samples health (owner decision 2026-10-13: the console always
    # runs the heartbeat); build_app keeps it off for tests and embedders.
    stop_budget_s = _resolve_stop_budget(None)
    app = build_app(ui_dist, ui_source, health_monitor=True, stop_budget_s=stop_budget_s)

    # 127.0.0.1 ONLY — the console holds keys + can run/configure Maxim.
    # Every banner print flushes: under a redirected stdout (log file,
    # launchd, the Reachy app runner) block buffering would otherwise hold
    # the #token= URL until process EXIT while uvicorn's stderr appears
    # immediately — the operator's one sign-in handoff, invisible exactly
    # when the console runs unattended. The token stays on STDOUT on
    # purpose (A7): the banner is the deliberate handoff; a logger is not.
    # And only to a terminal (_print_serve_banner): a redirected stdout gets
    # where to read it. `--show-token` and device_console_handoff are explicit asks and still return it.
    if ui_dist is not None:
        print(f"maxim serve → serving Console UI from {ui_dist}", flush=True)
    _print_serve_banner(port=port, token=token, ui_dist=ui_dist)
    if agent_id != _DEFAULT_HANDLE_AGENT_ID:
        print(f"maxim serve → fronting agent {agent_id!r} (console.agent_id)", flush=True)
    if sandbox_on:
        print(
            "maxim serve → sandbox mode ON (console.sandbox) — engine auth OFF; the proxy owns the edge",
            flush=True,
        )
    return _serve(app, port=port, stop_budget_s=stop_budget_s)
