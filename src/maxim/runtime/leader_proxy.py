"""LeaderProxy — reverse proxy sitting in front of llama-cpp-server (Phase 7a).

Sits on port 8099, forwards inference requests to llama-cpp-server on :8100.
Tunnel ingress points here instead of directly at the inference server.

Responsibilities:
  - Authoritative Bearer auth BEFORE requests reach llama-cpp-server
  - Per-request logging: request-id, peer IP, model, latency, tokens
  - /v1/debug/status: GPU utilization, VRAM, temperature, uptime
  - /v1/debug/last-requests: ring buffer of last 100 requests
  - Injects X-Maxim-* response headers for peer-side trace enrichment

Design: stdlib http.server for the listener side, maxim.utils.http
(httpx) for upstream forwarding (post Plan 1 R1). No FastAPI/uvicorn dep.
Adds ~1-2ms per request vs direct llama-cpp-server access.

Supersedes debug_status_server.py (which only served /v1/debug/status).
"""

from __future__ import annotations

import collections
import copy
import io
import json
import logging
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from collections.abc import Callable
from typing import Literal, NamedTuple
from urllib.parse import urlsplit, urlunsplit

from maxim.exceptions import LeaderRefusal
from maxim.utils.child_env import child_env
from maxim.utils.logging import ensure_redacting_record_factory
from maxim.utils.net import redact_urls, url_scrubbed

# ── Input validation ─────────────────────────────────────────────────────────

_BRANCH_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")

# PEP 440 subset: 1.2.3, 1.2.3rc1, 1.2.3.post1, 1.2.3.dev0 etc.
# Rejects shell metacharacters; all pip commands use list args (no shell).
_VERSION_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+([a-zA-Z0-9.]+)?$")

# ── Extras / import mapping (shared by _handle_debug_deps + pip upgrade) ────

# Maps pymaxim extras to the import name used for detection.
# Keys MUST be a subset of _ALLOWED_EXTRAS below.
_EXTRA_IMPORT_MAP: dict[str, str] = {
    "semantic": "sentence_transformers",
    "llm-llama": "llama_cpp",
    "llm-torch": "torch",
    "llm-anthropic": "anthropic",
    "llm-openai": "openai",
    "vision": "cv2",
    "audio": "faster_whisper",  # the audio extra's own package (sounddevice is the tts extra's, #1437)
    "search": "duckduckgo_search",
    "tts": "piper",
    "yolo": "ultralytics",
}

# Canonical allowlist — authoritative for both /v1/admin/install and pip
# upgrade. Duplicated from _handle_admin_install() so the upgrade path can
# filter without reaching into a method body. Keep these in sync.
_ALLOWED_EXTRAS: frozenset[str] = frozenset(
    {
        "semantic",
        "llm-llama",
        "llm-server",
        "llm-torch",
        "llm-anthropic",
        "llm-openai",
        "vision",
        "audio",
        "reachy",
        "comms",
        "search",
        "temporal",
        "training",
        "tts",
        "yolo",
        "database",
    }
)

# Shared state for async install — written by the install thread, read by
# the /v1/debug/install-status endpoint. Dict (not dataclass) so the
# background thread can mutate in place without import gymnastics.
_install_status: dict[str, Any] = {
    "status": "idle",
    "installed": [],
    "pip_output": "",
    "error": "",
    "started_by": "",
}


def _remote_update_allowed() -> bool:
    """True iff the operator opted in to remote update/install/restart/llm-swap.

    The ONE check every ``/v1/admin/*`` handler calls, via
    ``resolve_setting("proxy.allow_remote_update")``: env
    ``MAXIM_PROXY_ALLOW_REMOTE_UPDATE`` (read per request) > ``config.json``
    (read through the cached config, so a change there needs a restart) >
    ``False``. While config.json on disk does not load, it is ``False``
    (:func:`_require_config_json_loads`). Nothing sets it by default; until 2026-10-14 every leader
    ``setdefault``-ed the legacy ``MAXIM_ALLOW_REMOTE_UPDATE``, which is now
    ignored (:func:`_warn_legacy_remote_update_env`). A malformed value fails closed.
    """
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE
    from maxim.runtime.config_loader import ConfigurationError, config_refusal_display, resolve_setting

    try:
        _require_config_json_loads()  # a file edited so it no longer loads refuses, whatever was cached (D1)
        value, _source = resolve_setting("proxy.allow_remote_update")
    except CONFIG_JSON_UNLOADABLE as e:  # the whole file, not this setting (D1)
        logger.warning("remote update refused: config.json does not load (%s)", config_refusal_display(e)[0])
        return False
    except ConfigurationError as e:
        logger.warning(
            "remote update refused: proxy.allow_remote_update is malformed (%s)", config_refusal_display(e)[0]
        )
        return False
    return value is True


_REMOTE_UPDATE_DISABLED = (
    "Remote admin is disabled on this leader. Opt in on the leader with "
    "`maxim config set proxy.allow_remote_update true` (or MAXIM_PROXY_ALLOW_REMOTE_UPDATE=1), then restart it."
)


def _stop_own_servers_for_restart() -> None:
    """Before ``admin/restart``'s ``os.execv`` (which fires no atexit handler): stop every LLM server this process
    spawned, a swap's server mid-readiness included, and none it did not (#1344 PR 3a). The registry is closed first,
    so a swap cannot start one past the sweep. The cloudflared daemon is left running: it survives the execv, and the
    new image finds it running and keeps it."""
    from maxim.utils.cancellation import close_child_registry, stop_children

    close_child_registry()
    try:
        from maxim.runtime.lane_backends import stop_active_spawner

        stop_active_spawner()
        logger.info("admin/restart: LLM server stopped")
    except Exception as e:
        logger.warning("admin/restart: failed to stop LLM server: %s", e)
    stop_children("llm_server")


class ProxyAuthError(LeaderRefusal):
    """The proxy was asked to serve in a way its auth does not allow."""


@dataclass(frozen=True)
class ProxyAuth:
    """How the LeaderProxy authenticates callers. Runtime-only: never persisted, never on a wire.

    Two kinds, and no way to build a third:

    - ``ProxyAuth.bearer(key)``: every route needs ``Authorization: Bearer <key>``.
    - ``ProxyAuth.insecure_no_auth()``: every inference and debug route is open.
      Only ``maxim oasis serve --insecure`` builds it, and an operator typed that flag.

    A loopback peer address is never treated as authentication. A cloudflared tunnel
    (ingress ``http://localhost:<port>``) and any ``ssh -R`` forward arrive from 127.0.0.1,
    so "local" would mean "anyone on the internet". ``/v1/admin/*`` additionally requires the
    bearer kind, so an insecure proxy never exposes update/install/restart/llm-swap.
    """

    kind: Literal["bearer", "insecure"]
    key: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "bearer":
            if not isinstance(self.key, str) or not self.key or not self.key.isascii():
                raise ValueError("ProxyAuth.bearer needs a non-empty ASCII key")
            if any(c.isspace() for c in self.key):
                raise ValueError("ProxyAuth.bearer key must not contain whitespace")
        elif self.kind == "insecure":
            if self.key is not None:
                raise ValueError("ProxyAuth.insecure_no_auth carries no key")
        else:
            raise ValueError(f"unknown ProxyAuth kind {self.kind!r}")

    @classmethod
    def bearer(cls, key: str) -> "ProxyAuth":
        return cls(kind="bearer", key=key)

    @classmethod
    def insecure_no_auth(cls) -> "ProxyAuth":
        return cls(kind="insecure")

    @property
    def is_bearer(self) -> bool:
        return self.kind == "bearer"

    def __repr__(self) -> str:  # never print the key
        return f"ProxyAuth(kind={self.kind!r})"


def _validate_branch(branch: str) -> str:
    """Validate and return a sanitized branch name.

    Raises ``ValueError`` for names that could cause unexpected git behavior:
    path traversal (``..``), flag injection (leading ``-``), or invalid chars.
    """
    branch = str(branch).strip()
    if not branch:
        raise ValueError("Empty branch name")
    if ".." in branch:
        raise ValueError(f"Branch name contains '..': {branch!r}")
    if branch.startswith("-"):
        raise ValueError(f"Branch name starts with '-': {branch!r}")
    if not _BRANCH_RE.match(branch):
        raise ValueError(f"Invalid branch name: {branch!r}")
    return branch


def _sanitize_git_output(text: str | None, max_len: int = 300) -> str:
    """Remove file system paths and truncate for safe error reporting."""
    if not text:
        return ""
    # Replace absolute paths that could leak system info
    text = re.sub(r"/[\w./-]{5,}", "<path>", text)
    return text[-max_len:] if len(text) > max_len else text


import shutil
import tempfile


def _detect_install_mode() -> str:
    """Return ``'dev'`` if running from a git checkout, ``'pip'`` otherwise."""
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / ".git").is_dir():
        return "dev"
    return "pip"


def _try_import(module_name: str) -> bool:
    """Return True if *module_name* is importable.

    Thin back-compat wrapper over the shared
    :func:`maxim.utils.optional_deps.optional_dependency_available` probe (this
    is a capability check for the ``maxim doctor`` extras table, not a
    requested-feature gate). A package that is missing or cannot load here
    reports False; an unrelated error at import is a defect and propagates.
    """
    from maxim.utils.optional_deps import optional_dependency_available

    return optional_dependency_available(module_name)


def _detect_installed_extras() -> list[str]:
    """Return pymaxim extras that are importable AND in the allowlist."""
    detected = [name for name, mod in _EXTRA_IMPORT_MAP.items() if _try_import(mod)]
    return [e for e in detected if e in _ALLOWED_EXTRAS]


def _get_current_version() -> str:
    """Return the installed pymaxim version, or ``'unknown'``."""
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("pymaxim")
    except Exception:
        return "unknown"


def _get_latest_pypi_version() -> str | None:
    """Query PyPI for the latest pymaxim version. Returns None on any failure.

    Uses ``pip index versions`` (pip >= 21.2) with a 15s timeout.
    Gracefully returns None if pip is too old or PyPI is unreachable.
    """
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "index", "versions", "pymaxim"],
            capture_output=True,
            text=True,
            timeout=15,
            env=child_env(),
        )
        if result.returncode == 0 and result.stdout:
            # Output: "pymaxim (0.3.1)\n  ..."  — version in first parens.
            m = re.search(r"\(([0-9][0-9a-zA-Z.]+)\)", result.stdout)
            if m:
                return m.group(1)
    except Exception:
        pass
    return None


from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from pathlib import Path
from typing import Any

logger = logging.getLogger("maxim.leader_proxy")

DEFAULT_PROXY_PORT = 8099
DEFAULT_UPSTREAM_PORT = 8100
_MAX_RECENT_REQUESTS = 100
_INFERENCE_PROXY_TIMEOUT_S = 300.0

# #1609 (review fold): the proxy re-reads its cached ``/v1/models`` keyed at most this often, and only with nothing
# in flight, so a model swapped by another process shows within this window of an idle moment.
_MODELS_REFRESH_MIN_S = 30.0
"""Timeout for leader-proxy → llama-cpp-server inference calls.

60s (the former value) is too short for Qwen-14B on long-context prompts —
prefill alone can take 10-20s, leaving <40s for generation. 300s covers
worst-case long-context + long-output on mid-range hardware and matches the
peer backend's default ``timeout_s``.
"""

# ─── TTFT keepalive (llm_timeout_scalability.md Stage 3) ──────────────────
#
# Cloudflare tunnels enforce a ~100s idle timeout on the origin connection.
# When the agent hits a self-hosted leader through a cloudflared tunnel and
# the upstream LLM's time-to-first-token exceeds the idle window (common on
# 30B+ models with long prompts on edge hardware), the tunnel closes
# silently — the proxy doesn't notice until it tries to write the first
# real chunk and gets EPIPE. Sending an SSE comment frame at regular
# intervals during the silent window resets the idle timer without
# affecting the response semantics (clients ignore lines beginning with
# ":" per the SSE spec).
_PROXY_KEEPALIVE_DEFAULT_INTERVAL_S = 30.0
_PROXY_KEEPALIVE_MIN_INTERVAL_S = 5.0
_PROXY_KEEPALIVE_MAX_INTERVAL_S = 90.0

# Pre-formatted HTTP/1.1 chunked frame carrying an SSE keepalive comment.
# Inner payload ``: keepalive\n\n`` is 13 bytes (0xd in hex). Total frame:
# ``d\r\n`` (chunk size) + ``: keepalive\n\n`` (payload) + ``\r\n`` (trailer)
# = 18 bytes. Compile-time constant so the hot path doesn't re-encode it.
_KEEPALIVE_CHUNK_FRAME: bytes = b"d\r\n: keepalive\n\n\r\n"


def _resolve_keepalive_interval_s() -> float:
    """Parse ``MAXIM_PROXY_KEEPALIVE_INTERVAL_S`` with bounds.

    Invalid / unparseable values fall back to the default rather than
    bricking every streaming response with a 0-second interval.
    """
    raw = os.environ.get("MAXIM_PROXY_KEEPALIVE_INTERVAL_S")
    if raw is None or raw.strip() == "":
        return _PROXY_KEEPALIVE_DEFAULT_INTERVAL_S
    try:
        value = float(raw)
    except (ValueError, TypeError):
        return _PROXY_KEEPALIVE_DEFAULT_INTERVAL_S
    if value != value:  # "nan" parses but passes both bound checks: invalid input (D9, B2 #1352)
        return _PROXY_KEEPALIVE_DEFAULT_INTERVAL_S
    if value < _PROXY_KEEPALIVE_MIN_INTERVAL_S:
        return _PROXY_KEEPALIVE_MIN_INTERVAL_S
    if value > _PROXY_KEEPALIVE_MAX_INTERVAL_S:
        return _PROXY_KEEPALIVE_MAX_INTERVAL_S
    return value


def _is_event_stream_response(response_headers: dict[str, str]) -> bool:
    """Check whether the upstream response is a Server-Sent-Events stream.

    Returns True iff Content-Type indicates ``text/event-stream``
    (case-insensitive header lookup; value may include parameters like
    ``charset=utf-8``). Buffered (``application/json``) responses must
    skip keepalive injection — there's no in-band slot for SSE comment
    frames in a single JSON body.
    """
    for key, val in response_headers.items():
        if key.lower() == "content-type":
            return "text/event-stream" in val.lower()
    return False


# ─── Proxy context-overflow admission (llm_timeout_scalability.md F/U) ──
#
# The heavy stress test on 2026-06-03 (Stage 3 validation) surfaced a
# second failure class: prompts larger than the upstream model's context
# window cause llama-cpp-server to silently abort generation, producing a
# stream that limps along with keepalives until the upstream gives up.
# The agent gets no actionable error.
#
# The fix is admission control at the proxy. Before forwarding an
# inference request, we estimate prompt tokens from the request body and
# compare against the configured context window. Oversize requests get a
# clean HTTP 413 with a typed error carrying the numbers the operator
# needs to debug.
#
# Token counting is char-based (no new dep, no extra HTTP call). English
# averages ~4 chars/token; we use 3.5 to slightly overestimate tokens
# (defensive). For Qwen / Llama tokenizers on code or markdown, the ratio
# can drop to ~3.0 — the overhead margin (default 256 tokens) covers the
# slop. Operators on tight budgets can tune both knobs.
_PROXY_CONTEXT_OVERHEAD_DEFAULT = 256
_PROXY_CONTEXT_OVERHEAD_MIN = 0
_PROXY_CONTEXT_OVERHEAD_MAX = 4096
_PROXY_CHAR_TO_TOKEN_RATIO = 3.5
# Fallback for the admission gate when an incoming request omits
# ``max_tokens``. Calibrated to match the upper bound of typical
# ``LLMMode.max_response_tokens`` values in src/maxim/utils/prompts.py
# (2048 — the autonomous-mode ceiling) so the gate stays conservative
# for non-PromptBuilder clients (curl probes, external API scripts).
# Maxim-internal traffic always sends explicit ``max_tokens`` — it's a
# required keyword parameter on every backend's ``complete*`` method —
# so this fallback is structurally unreachable for normal agent calls.
# Pinned by ``TestBackendsAlwaysSendMaxTokens`` in test_leader_proxy.py.
_PROXY_DEFAULT_MAX_TOKENS = 2048

# Endpoints subject to admission. Other ``/v1/*`` paths (e.g. ``/v1/models``,
# ``/v1/embeddings``) pass through unchecked — admission only applies to
# generation calls where context-window violations are a real failure mode.
_PROXY_INFERENCE_PATHS: frozenset[str] = frozenset({"/v1/chat/completions", "/v1/completions"})


# ─── request target and body framing (parsed once, in parse_request) ─────

_CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,18}")

# The largest request body the proxy accepts on any route, refused from the Content-Length header before any byte
# is read. A fixed bound for now; a bound derived from the context window waits for #1762.
_MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024


class _RequestTarget(NamedTuple):
    """A request target in origin form, parsed once per request by ``_ProxyHandler.parse_request``.

    ``path`` is the raw path with one trailing slash dropped (``"/"`` stays ``"/"``); the strict rule refuses
    every percent escape and ``;`` in it, so there is no second spelling of a route. Every route match, every
    check, every log line and the upstream URL use this one value, so what a check sees is what is forwarded.
    ``query`` is the raw query string, ``""`` when absent.
    """

    path: str
    query: str


def _parse_request_target(raw: str) -> _RequestTarget | None:
    """Parse a request target, or return None when it is not a plain origin-form target.

    Refused: anything not starting with exactly one ``/`` (absolute form, authority form, ``*``, a ``//`` prefix),
    non-ASCII or control characters, a fragment, a backslash, any ``%`` or ``;`` in the path, and an empty, ``.``
    or ``..`` path segment. One trailing slash is tolerated and dropped. The query is kept raw.
    """
    if not raw.startswith("/") or raw.startswith("//"):
        return None
    if not raw.isascii() or any(ord(c) < 0x21 or ord(c) == 0x7F for c in raw) or "#" in raw or "\\" in raw:
        return None
    path, _, query = raw.partition("?")
    if "%" in path or ";" in path:
        return None
    segments = path.split("/")[1:]
    if segments and segments[-1] == "":
        segments.pop()
    if any(s in ("", ".", "..") for s in segments):
        return None
    return _RequestTarget(path="/" + "/".join(segments), query=query)


def _upstream_url_for(upstream_base: str, target: _RequestTarget) -> str | None:
    """Build the upstream URL from its parts: the configured scheme and host, then the parsed target.

    Never a string join of the base and the raw target. Returns None if the result would name any host other
    than the configured upstream's (not expected for a parsed target; the caller refuses the request).
    """
    base = urlsplit(upstream_base)
    url = urlunsplit((base.scheme, base.netloc, base.path.rstrip("/") + target.path, target.query, ""))
    if urlsplit(url).netloc != base.netloc:
        return None
    return url


def _framing_refusal(headers: Any) -> tuple[int, str] | None:
    """The status and reason to refuse a request's headers or body framing with, or None when they are sound.

    Every header line must parse (no header parse defect, no whitespace in a header name), so no framing header
    can hide from the checks below. Only ``Content-Length`` framing is accepted: any ``Transfer-Encoding`` gets
    411; every ``Content-Length`` value must be the same plain decimal number (400) no larger than
    ``_MAX_REQUEST_BODY_BYTES`` (413). Anything else would leave bytes on a kept-alive connection to be read as a
    further request, or ask the proxy to buffer an unbounded body.
    """
    if getattr(headers, "defects", None) or any(any(c.isspace() for c in name) for name in headers.keys()):
        return 400, "Malformed header"
    if headers.get_all("Transfer-Encoding"):
        return 411, "Transfer-Encoding is not supported; send the body with a Content-Length"
    lengths = [v.strip() for v in headers.get_all("Content-Length") or []]
    if any(not _CONTENT_LENGTH_RE.fullmatch(v) for v in lengths) or len(set(lengths)) > 1:
        return 400, "Malformed Content-Length"
    if lengths and int(lengths[0]) > _MAX_REQUEST_BODY_BYTES:
        return 413, f"Request body too large (max {_MAX_REQUEST_BODY_BYTES} bytes)"
    return None


def _resolve_context_overhead_tokens() -> int:
    """Parse ``MAXIM_PROXY_CONTEXT_OVERHEAD_TOKENS`` with bounds."""
    raw = os.environ.get("MAXIM_PROXY_CONTEXT_OVERHEAD_TOKENS")
    if raw is None or raw.strip() == "":
        return _PROXY_CONTEXT_OVERHEAD_DEFAULT
    try:
        value = int(raw)
    except (ValueError, TypeError):
        return _PROXY_CONTEXT_OVERHEAD_DEFAULT
    return max(_PROXY_CONTEXT_OVERHEAD_MIN, min(_PROXY_CONTEXT_OVERHEAD_MAX, value))


def _is_admission_enabled() -> bool:
    """Operator opt-out via ``MAXIM_PROXY_CONTEXT_ADMISSION``.

    Default ON when ``MAXIM_LLM_N_CTX`` is resolvable, OFF otherwise (the
    proxy emits a one-time startup WARNING when it can't determine the
    context window, then passes through). Setting the var to ``0`` /
    ``false`` / ``no`` / ``off`` forces OFF even if n_ctx is known.
    """
    raw = os.environ.get("MAXIM_PROXY_CONTEXT_ADMISSION")
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _resolve_proxy_context_window() -> int | None:
    """Resolve the upstream model's runtime context window.

    Reads through the standard ``resolve_setting`` precedence chain
    (CLI > env > config.json > default). ``MAXIM_LLM_N_CTX`` is what
    the leader sets when launching llama-cpp-server, so it's the
    authoritative runtime value (vs llama-cpp's ``/v1/models`` which
    reports the *model's* training context, not the runtime ``-c`` arg).

    Returns ``None`` if no value is configured anywhere — the caller
    should treat this as "skip admission, log a warning, pass through".
    A config.json that does not load raises (``CONFIG_JSON_UNLOADABLE``,
    D1): it is not "not configured", so the request fails closed and
    nothing is cached. Reads the cached config the startup gate validated,
    which ``config_writer`` refreshes on every write.
    """
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE

    try:
        from maxim.runtime.config_loader import resolve_setting

        value, source = resolve_setting("llm.n_ctx")
        if value is not None and source != "default":
            return int(value)
    except CONFIG_JSON_UNLOADABLE:
        raise
    except Exception:
        return None
    return None


def _estimate_inference_input_tokens(body: bytes) -> tuple[int, int]:
    """Estimate prompt tokens + read ``max_tokens`` from a request body.

    Handles both ``/v1/chat/completions`` (messages list with role/content
    objects, content may be a string OR a multipart list) and the legacy
    ``/v1/completions`` shape (single ``prompt`` string or list of strings).

    Returns ``(estimated_prompt_tokens, max_tokens)``. Either may be 0
    if the body is malformed or the field is missing — the caller
    decides whether to (a) pass through on a 0 (let upstream handle the
    malformed body) or (b) apply a default ``max_tokens`` for admission
    arithmetic.

    The +16 chars per message is the per-role JSON+template overhead
    (e.g. ``<|im_start|>user\\n...<|im_end|>``) — chat templates eat
    roughly 8-12 tokens per turn beyond the raw content; 16 chars ≈ 4-5
    tokens at our ratio, defensively rounded up.
    """
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return 0, 0
    if not isinstance(data, dict):
        return 0, 0

    char_count = 0
    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                char_count += len(content)
            elif isinstance(content, list):
                # Multipart content (vision / mixed media). Sum the
                # text parts only — image / audio parts contribute
                # different token costs that this estimator doesn't
                # try to model. The admission gate is a safety net,
                # not a precise predictor.
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        char_count += len(part["text"])
            char_count += 16  # role + chat-template scaffolding overhead

    # Legacy /v1/completions: "prompt" may be string or list-of-strings.
    prompt = data.get("prompt")
    if isinstance(prompt, str):
        char_count += len(prompt)
    elif isinstance(prompt, list):
        for p in prompt:
            if isinstance(p, str):
                char_count += len(p)

    estimated_tokens = int(char_count / _PROXY_CHAR_TO_TOKEN_RATIO)
    raw_max = data.get("max_tokens")
    if raw_max is None:
        max_tokens = 0
    else:
        try:
            max_tokens = max(0, int(raw_max))
        except (ValueError, TypeError):
            max_tokens = 0
    return estimated_tokens, max_tokens


# Cached resolution of the upstream context window. ``MAXIM_LLM_N_CTX``
# doesn't change at runtime (the leader sets it when launching
# llama-cpp-server), so we resolve once and cache. Tests reset via
# ``_reset_proxy_context_window_cache_for_test``.
#
# State shape: ``(resolved: bool, value: int | None)`` — the explicit
# ``resolved`` flag distinguishes "haven't checked yet" from "checked,
# nothing configured" so we don't re-walk the loader on every request
# in the disabled-by-config case.
_proxy_context_window_state: tuple[bool, int | None] = (False, None)
_proxy_context_window_lock = threading.Lock()


def _get_proxy_context_window() -> int | None:
    """Thread-safe cached resolution of the upstream context window.

    Returns the resolved value (int) or ``None`` if no value is
    configured anywhere. On the first None resolution, logs a WARNING
    that admission is disabled; on the first resolved value, logs an
    INFO with the active window + overhead so operators see the gate
    is on. The double-checked locking pattern is safe here because the
    state tuple is replaced atomically (Python tuple assignment is
    atomic; the lock only prevents redundant loader walks).
    """
    global _proxy_context_window_state
    resolved, value = _proxy_context_window_state
    if resolved:
        return value
    with _proxy_context_window_lock:
        resolved, value = _proxy_context_window_state
        if resolved:
            return value
        value = _resolve_proxy_context_window()
        _proxy_context_window_state = (True, value)
        if value is None:
            logger.warning(
                "Proxy context-overflow admission disabled: MAXIM_LLM_N_CTX "
                "is not configured (env or config.json::llm.n_ctx). "
                "Set MAXIM_LLM_N_CTX explicitly to enable the gate; "
                "oversize prompts may otherwise hang the upstream model. "
                "Set MAXIM_PROXY_CONTEXT_ADMISSION=0 to silence this warning."
            )
        else:
            logger.info(
                "Proxy context-overflow admission enabled (context_window=%d, "
                "overhead=%d tokens, char_to_token_ratio=%.1f)",
                value,
                _resolve_context_overhead_tokens(),
                _PROXY_CHAR_TO_TOKEN_RATIO,
            )
        return value


_config_json_check: tuple[tuple[int, int, int, int] | None, BaseException | None] | None = None
_config_json_check_lock = threading.Lock()


def _require_config_json_loads() -> None:
    """Raise config.json's own refusal (``CONFIG_JSON_UNLOADABLE``) when the file on disk does not load now (D1).

    Asked before every inference request (``_ProxyHandler._refused_config``, whatever the context-admission
    settings) and by :func:`_remote_update_allowed`, so a hand edit that leaves the file invalid after the leader
    started fails the next one closed instead of serving on a file that no longer loads. The file is validated
    again only when its mtime, ctime, size or inode moves (every time while it cannot be statted): an unchanged file
    costs one ``stat``. Nothing else is cached from the read: the window keeps its own resolution
    (:func:`_get_proxy_context_window`).
    """
    global _config_json_check
    from maxim.exceptions import CONFIG_JSON_UNLOADABLE
    from maxim.runtime.config_loader import config_path, load_config

    path = config_path()
    key: tuple[int, int, int, int] | None
    statted = True
    try:
        st = path.stat()
        key = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    except FileNotFoundError:
        key = None  # absent: load_config answers with the defaults, as at startup
    except OSError:
        key, statted = None, False  # cannot be statted: never reuse an earlier verdict, validate on every request
    with _config_json_check_lock:
        if not statted or _config_json_check is None or _config_json_check[0] != key:
            error: BaseException | None = None
            try:
                load_config(path)
            except CONFIG_JSON_UNLOADABLE as e:
                error = e.with_traceback(None)  # recorded, and raised below until the file changes
                error.__cause__ = error.__context__ = None  # the parse error's frames are not kept either
            _config_json_check = (key, error)
        error = _config_json_check[1]
    if error is not None:
        raise copy.copy(error)  # a fresh object per request: no thread shares one, nor pins another's frames


def _reset_proxy_context_window_cache_for_test() -> None:
    """Test helper: clear the cached context-window resolution.

    Production code never calls this. The autouse env-scrub fixture in
    ``tests/conftest.py`` invokes it so per-test env-var changes to
    ``MAXIM_LLM_N_CTX`` actually take effect. Clears the config.json check
    (:func:`_require_config_json_loads`) too.
    """
    global _proxy_context_window_state, _config_json_check
    with _proxy_context_window_lock:
        _proxy_context_window_state = (False, None)
    with _config_json_check_lock:
        _config_json_check = None


def _check_context_admission(
    body: bytes,
    n_ctx: int,
    overhead: int,
) -> dict[str, Any] | None:
    """Decide whether a request would fit in the model's context window.

    Returns ``None`` if admitted (or if the body can't be parsed —
    don't false-reject on malformed input, let upstream return a
    cleaner 400). Returns an error dict suitable for JSON serialisation
    if rejected: the dict carries the numbers the operator needs to
    debug (``estimated_prompt_tokens``, ``max_tokens``,
    ``context_window``, ``safety_overhead_tokens``) plus an
    OpenAI-compatible ``error`` envelope so agent-side error-handlers
    that key on ``error.code`` / ``error.type`` work without
    Maxim-specific code.
    """
    prompt_tokens, max_tokens = _estimate_inference_input_tokens(body)
    if prompt_tokens == 0:
        return None
    effective_max = max_tokens if max_tokens > 0 else _PROXY_DEFAULT_MAX_TOKENS
    total = prompt_tokens + effective_max + overhead
    if total <= n_ctx:
        return None
    return {
        "error": {
            "code": "context_overflow",
            "type": "invalid_request_error",
            "message": (
                f"Estimated prompt tokens ({prompt_tokens}) + max_tokens "
                f"({effective_max}) + safety overhead ({overhead}) = {total} "
                f"exceeds the model's context window ({n_ctx}). Shrink the "
                f"prompt, reduce max_tokens, or run a model with a larger "
                f"context window."
            ),
            "estimated_prompt_tokens": prompt_tokens,
            "max_tokens": effective_max,
            "context_window": n_ctx,
            "safety_overhead_tokens": overhead,
        }
    }


def _run_keepalive_emitter(
    wfile: Any,
    write_lock: threading.Lock,
    stop_event: threading.Event,
    interval_s: float,
) -> None:
    """Emit SSE keepalive frames to ``wfile`` until ``stop_event`` is set.

    Runs in a daemon thread alongside the main proxy streaming loop.
    Acquires ``write_lock`` around each frame so writes serialise with
    the main thread's chunk forwarder — ``wfile`` is backed by a single
    socket and concurrent writes would interleave bytes.

    Exits silently on any write failure: a broken pipe means the client
    has already closed; the main thread will detect the same error when
    it tries to write the first real chunk and handle logging there.

    The wait-then-check ordering is deliberate: we want to emit a
    keepalive AFTER each interval elapses, not before. So
    ``stop_event.wait(timeout=interval_s)`` returns False on timeout
    (still streaming, emit a frame), True if stopped (exit).
    """
    while True:
        if stop_event.wait(timeout=interval_s):
            return
        with write_lock:
            if stop_event.is_set():
                # Race: main thread set the event between our wait()
                # returning False and our lock acquisition. The first
                # real chunk is about to write; skip this keepalive.
                return
            try:
                wfile.write(_KEEPALIVE_CHUNK_FRAME)
                wfile.flush()
            except Exception:
                stop_event.set()
                return


class _SseDataDetector:
    """Does a relayed ``text/event-stream`` chunk carry an SSE ``data`` field line? (#1609 fold 3).

    llama_cpp's server sends sse-starlette comment pings (``: ping - <ts>``, every 15 s by default) from its first
    byte, even while the request still waits on the generation lock, so a comment line is not progress: only a line
    starting with the ``data`` field is. A field name split across two chunks (``da`` + ``ta:``) is matched through a
    short head of the current line kept between chunks.
    """

    _FIELD = b"data"

    def __init__(self) -> None:
        self._head = b""  # the start of the current, unfinished line (at most len(_FIELD) bytes)

    def feed(self, chunk: bytes) -> bool:
        found = False
        pieces = chunk.split(b"\n")
        for i, piece in enumerate(pieces):
            line_start = (self._head + piece) if i == 0 else piece
            if line_start[: len(self._FIELD)] == self._FIELD:
                found = True
            if i == len(pieces) - 1:
                self._head = line_start[: len(self._FIELD)]
        return found


class _Relayed(NamedTuple):
    """What :func:`_relay_stream_body` relayed: the whole body, and whether it ended cleanly (terminator sent)."""

    body: bytes
    complete: bool


class _ClientStoppedReading(Exception):
    """A streamed relay's write to the client failed (closed, reset, or one slice unread for the client timeout)."""


def _relay_stream_body(
    stream: Any,
    wfile: Any,
    write_lock: threading.Lock,
    keepalive_stop: threading.Event,
    *,
    request_id: str,
    peer_ip: str,
    path: str,
    t0: float,
    on_progress: Callable[[], None] | None = None,
    sse: bool = False,
    data_idle_s: float | None = None,
) -> _Relayed:
    """Relay the upstream body to ``wfile`` as HTTP/1.1 chunks, each as it arrives; return the whole body and whether
    it completed.

    Only a clean upstream end gets the chunked terminator. A stream cut by ``data_idle_s`` or interrupted mid-way
    (#1609 fold 4) gets NONE, and the caller closes the connection, so the client's chunked decoder raises instead of
    reading a partial completion as a normal reply.

    ``on_progress`` (#1609, the wedge rule) is called once a stream ends cleanly and, while it runs, for every chunk
    of a buffered reply, or, when ``sse``, only for a chunk carrying an SSE ``data`` line (:class:`_SseDataDetector`):
    llama's comment pings are not progress. A stream that fails, times out or is cut is not progress.

    ``data_idle_s`` (with ``sse``): close the stream when no data event arrived for that long. The pings reset
    httpx's per-read timeout, so without this a wedged stream never ended and held its proxy slot and the in-flight
    count forever; this restores the read timeout's intent.

    ``chunk_size=None`` is load-bearing (#1898): with a size, httpx re-chunks the stream and holds bytes until it has
    that many, so a streamed completion reached the peer in 16 KB bursts (a short reply all at once, at the end)
    instead of token by token. Without one, each network read from upstream is forwarded and flushed at once.
    """
    # Stream body — write each chunk in HTTP/1.1 chunked format so
    # the peer receives tokens progressively.  Accumulate locally
    # for post-send usage logging (a few KB for a non-streaming chat
    # completion; a long stream's whole body otherwise).
    body_chunks: list[bytes] = []
    detector = _SseDataDetector() if sse else None
    last_data = time.monotonic()
    cut = False
    failed = False
    try:
        for chunk in stream.iter_bytes(chunk_size=None):
            if chunk:
                # First non-empty chunk: stop the keepalive
                # emitter BEFORE acquiring the write lock so the
                # emitter sees the stop signal on its next
                # wakeup. Order matters — if we acquired the lock
                # first, the emitter could already be parked at
                # ``with write_lock`` and would emit one more
                # keepalive after our first real chunk.
                keepalive_stop.set()
                if detector is None or detector.feed(chunk):
                    last_data = time.monotonic()
                    if on_progress is not None:
                        on_progress()
                with write_lock:
                    body_chunks.append(chunk)
                    # One write per frame: per token, three small writes could each wait on Nagle and
                    # the peer's delayed ACK.
                    try:
                        wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        wfile.flush()
                    except OSError as client_err:
                        raise _ClientStoppedReading(client_err) from client_err
            if detector is not None and data_idle_s is not None and time.monotonic() - last_data > data_idle_s:
                cut = True
                logger.warning(
                    "Upstream stream cut: no data event for %.0fs, only pings (req=%s peer=%s path=%s)",
                    data_idle_s,
                    request_id[:8] if request_id else "none",
                    peer_ip,
                    path,
                )
                break
        if on_progress is not None and not cut:
            on_progress()  # a clean end: the request completed
    except _ClientStoppedReading as gone:
        failed = True
        # The client, not the upstream: it closed, or did not read one write slice in _CLIENT_IO_TIMEOUT_S.
        logger.warning(
            "Client stopped reading the stream (req=%s peer=%s path=%s chunks=%d elapsed_ms=%.0f): %s",
            request_id[:8] if request_id else "none",
            peer_ip,
            path,
            len(body_chunks),
            (time.time() - t0) * 1000,
            gone.__cause__,
        )
    except Exception as chunk_err:
        failed = True
        # Mid-stream failure: log with request context so operators
        # can correlate with the peer-side dispatch_exhausted and
        # distinguish upstream crashes from client disconnects.
        logger.warning(
            "Upstream stream interrupted (req=%s peer=%s path=%s chunks=%d elapsed_ms=%.0f): %s",
            request_id[:8] if request_id else "none",
            peer_ip,
            path,
            len(body_chunks),
            (time.time() - t0) * 1000,
            chunk_err,
        )
    body = b"".join(body_chunks)
    if cut or failed:
        return _Relayed(body, complete=False)  # no terminator: the client must see the cut, not a normal end
    # HTTP/1.1 chunked terminator
    wfile.write(b"0\r\n\r\n")
    wfile.flush()
    return _Relayed(body, complete=True)


# ─── GPU metrics ──────────────────────────────────────────────────────────


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query nvidia-smi for GPU metrics. Returns None if unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode != 0:
            return None
        line = result.stdout.strip().split("\n")[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return None
        return {
            "utilization_pct": float(parts[0]),
            "vram_used_gb": round(float(parts[1]) / 1024, 2),
            "vram_total_gb": round(float(parts[2]) / 1024, 2),
            "temperature_c": float(parts[3]),
        }
    except Exception:
        return None


# ─── log ring buffer ─────────────────────────────────────────────────────

_MAX_LOG_LINES = 500


class _LogBuffer(logging.Handler):
    """Logging handler that captures records into a thread-safe ring buffer.

    Installed on the root 'maxim' logger so all subsystem logs are captured.
    The /v1/debug/logs endpoint reads from this buffer.
    """

    def __init__(self, maxlen: int = _MAX_LOG_LINES) -> None:
        super().__init__()
        self._buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._seq = 0

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = {
                "seq": self._seq,
                "ts": record.created,
                "level": record.levelname,
                "logger": record.name,
                # Belt-and-braces on the highest-reach sink (#1801 R4): network-served, and it covers a handler
                # that re-renders ``exc_info`` itself.
                "message": redact_urls(self.format(record)),
            }
            with self._lock:
                self._buffer.append(entry)
                self._seq += 1
        except Exception:
            pass  # Never crash the logging system

    def get_since(self, since_ts: float = 0.0, since_seq: int = -1, limit: int = 200) -> list[dict[str, Any]]:
        """Return log entries after the given timestamp or sequence number."""
        with self._lock:
            if since_seq >= 0:
                entries = [e for e in self._buffer if e["seq"] > since_seq]
            else:
                entries = [e for e in self._buffer if e["ts"] > since_ts]
        return entries[-limit:]

    def latest_seq(self) -> int:
        with self._lock:
            return self._seq - 1 if self._seq > 0 else -1


# Singleton — installed once, shared across handler instances via class attr.
_log_buffer: _LogBuffer | None = None


def _reduced_error_body(body: bytes, content_type: str) -> bytes:
    """An error body with its URLs reduced (#1801 H5, J6, K6, L4). A JSON body is parsed, its string leaves scrubbed
    and re-encoded: ``redact_urls`` over the raw bytes could span compact-JSON field boundaries. Anything else is
    decoded and re-encoded as ``utf-8`` with ``surrogateescape`` (a strict re-encode raises on a ``\x80`` byte)."""
    if "json" in (content_type or "").lower():
        try:
            return json.dumps(url_scrubbed(json.loads(body))).encode()
        # Not JSON after all (``JSONDecodeError`` and ``UnicodeDecodeError`` are ValueErrors), or nested past the
        # parser's recursion limit: fail CLOSED to reducing the decoded text below (code review NIT).
        except (ValueError, RecursionError):
            pass
    return redact_urls(body.decode("utf-8", "surrogateescape")).encode("utf-8", "surrogateescape")


def _ensure_log_buffer() -> _LogBuffer:
    """Install the log buffer handler on the maxim logger (idempotent)."""
    global _log_buffer
    if _log_buffer is not None:
        return _log_buffer
    _log_buffer = _LogBuffer()
    _log_buffer.setFormatter(logging.Formatter("%(message)s"))
    # INFO cap (2026-08-12 privacy audit): this buffer is served to any
    # cluster-key holder via GET /v1/debug/logs (`maxim peer logs`), so a
    # DEBUG-level handler on the root `maxim` logger would remote-expose
    # every subsystem's debug stream (model paths, lane decisions, bio
    # traces) whenever the process runs at DEBUG (e.g. MAXIM_LOG_FILE).
    # Local DEBUG diagnostics belong in MAXIM_LOG_FILE, not on the wire.
    _log_buffer.setLevel(logging.INFO)
    logging.getLogger("maxim").addHandler(_log_buffer)
    ensure_redacting_record_factory()  # the behavioural chain check on each buffer install (#1801 R4)
    return _log_buffer


# ─── request ring buffer ──────────────────────────────────────────────────


class _RequestLog:
    """Thread-safe ring buffer of recent request records."""

    def __init__(self, maxlen: int = _MAX_RECENT_REQUESTS) -> None:
        self._buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._total: int = 0

    def record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._buffer.append(entry)
            self._total += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_requests": self._total,
                "recent": list(self._buffer),
            }


# ─── proxy handler ────────────────────────────────────────────────────────


class UpstreamInFlight:
    """How many requests this LeaderProxy has forwarded to its upstream LLM server and not yet finished, and how long
    since the upstream last made progress on any of them (#1609).

    The proxy's one honest in-flight count. ``_ProxyHandler._proxy_request`` enters it just before a request is
    forwarded upstream and leaves it once that upstream stream is closed, on every exit path. It counts every
    forwarded request, whatever its method or path, for as long as the upstream holds it, whether or not its client
    is still waiting: a peer's readiness probe that timed out at the peer but still waits in llama's queue is
    counted. It does not count the leader's own direct calls to the llama-cpp-server port, which bypass the proxy.

    **Progress** (owner decision 2026-12-05, the wedge rule): an SSE data event on an in-flight stream, a clean
    stream end, or a buffered (non-stream) reply's headers or bytes, which llama sends only at completion
    (:meth:`progress`). A stream's headers are NOT progress (llama's EventSourceResponse sends them before the
    generation lock is taken), nor are its comment pings (``: ping``, sent from the first byte while the request
    still waits on the lock). A failed, timed-out or cut stream is not progress. A start from idle (0 -> 1) restarts
    the clock; starts behind in-flight work never do, so requests piling onto a wedged upstream cannot make it look
    alive (worst case: a wedged upstream whose requests all hit the proxy's 300 s timeout buys at most the peer's
    120 s bound of ``busy`` per start from idle). :meth:`idle_s` is the time since the last
    progress while anything is in flight; a peer reads ``busy`` only while that stays within its bound, so an
    abandoned probe held by a wedged upstream cannot hide the wedge.

    Read the count only through :meth:`_ProxyHandler.upstream_in_flight`: ``/v1/debug/ping`` reports it with
    ``in_flight_idle_s``, ``X-Maxim-Queue-Depth`` (and the 429 body) carry it, and the admin llm-swap drain waits on
    it. #1762 (proxy admission) builds on this accessor rather than a second counter. ``LaneMetrics.current_in_flight``
    (fed by :class:`_UpstreamCall`) counts chat completions only.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0
        self._last_progress = time.monotonic()

    def enter(self) -> None:
        with self._lock:
            if self._count == 0:
                # A start from idle (0 -> 1) restarts the clock: nothing was waiting, so there was nothing to be
                # wedged on. A start behind in-flight work never does (review fold 2026-12-05).
                self._last_progress = time.monotonic()
            self._count += 1

    def exit(self) -> None:
        with self._lock:
            self._count = max(0, self._count - 1)

    def progress(self) -> None:
        """The upstream sent a header or body byte for an in-flight request, or one completed."""
        with self._lock:
            self._last_progress = time.monotonic()

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    def idle_s(self) -> float | None:
        """Seconds since the upstream's last progress, or ``None`` when nothing is in flight."""
        with self._lock:
            if self._count == 0:
                return None
            return round(time.monotonic() - self._last_progress, 1)


class _UpstreamCall:
    """One forwarded request's accounting (#1609): :class:`UpstreamInFlight` for the ping, and the large lane's
    ``LaneMetrics`` start/end pair for a completion, so ``current_in_flight`` (``/v1/debug/metrics``, the heartbeat,
    a report's lane breakdown) counts it while it runs. :meth:`end` runs from ``_proxy_request``'s ``finally``."""

    def __init__(self, in_flight: UpstreamInFlight | None, lane_metrics: Any, path: str) -> None:
        self._in_flight = in_flight
        self._metrics = lane_metrics if "/chat/completions" in path else None
        # Before ``enter``: if ``record_start`` raised, no count would be left behind for ``end`` to release.
        self._start = self._metrics.record_start() if self._metrics is not None else 0.0
        if in_flight is not None:
            in_flight.enter()

    def progress(self) -> None:
        if self._in_flight is not None:
            self._in_flight.progress()

    def end(self, resp_code: int) -> None:
        try:
            if self._metrics is not None:
                # Tokens are added after the body is parsed (``LaneMetrics.add_tokens``); latency here is the whole
                # forward, the stream included.
                self._metrics.record_end(self._start, success=(resp_code == 200), kind="remote")
        finally:  # a leaked count would read "busy" forever and hide a wedged leader from every peer
            if self._in_flight is not None:
                self._in_flight.exit()


class _UpstreamModelsCache:
    """The upstream's ``GET /v1/models`` body at its last good keyed read (#1609, owner decision 4).

    The proxy answers ``/v1/models`` itself from this, so a peer's liveness probe never waits behind a generation
    (with ``--interrupt_requests False`` a keyed upstream request queues until the running stream ends). It is read
    keyed while empty, re-read at most once per ``_MODELS_REFRESH_MIN_S`` while nothing is in flight, and cleared
    when the upstream stops answering and around every in-process model swap (success or failure); a read stores
    only if no clear came while it was in flight (the generation). It can still be stale while the leader is busy:
    a server swapped by another process keeps the old list until an idle refresh, and so does every reader of the
    proxy's ``/v1/models`` (a peer's served-model discovery, and ``LLMRouter.serving_probes``' ``fresh_served_id``,
    which is "fresh" from this cache, not from llama).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._body: bytes | None = None
        self._generation = 0
        self._last_read = float("-inf")  # monotonic time of the last keyed read attempt

    def get(self) -> bytes | None:
        with self._lock:
            return self._body

    def begin_read(self) -> int:
        """A keyed read starts: stamp its time (for :meth:`refresh_due`) and return the generation it must store
        under. Every :meth:`clear` bumps the generation, so a read taken before a clear cannot store."""
        with self._lock:
            self._last_read = time.monotonic()
            return self._generation

    def store(self, body: bytes, *, generation: int) -> bool:
        """Store ``body`` read under ``generation`` (from :meth:`begin_read`); refused (False) when a :meth:`clear`
        came in between (a swap or an outage while the read was in flight: the body may name the old model)."""
        with self._lock:
            if generation != self._generation:
                return False
            self._body = body
            return True

    def clear(self) -> None:
        with self._lock:
            self._body = None
            self._generation += 1

    def refresh_due(self, min_interval_s: float) -> bool:
        """True when no keyed read began in the last ``min_interval_s``."""
        with self._lock:
            return time.monotonic() - self._last_read >= min_interval_s


# ─── client-connection bounds ─────────────────────────────────────────
# What a client controls before it authenticates is when it sends a request, how slowly it sends the request head,
# and how many connections it opens; every body read comes after ``_check_auth``. Each is bounded here, so a client
# that never authenticates cannot hold a handler thread for long, nor many of them.
_CLIENT_IO_TIMEOUT_S = 30.0  # one recv of a body, or one write slice, on a client connection
_REQUEST_HEAD_DEADLINE_S = 30.0  # the request line and headers, from their first byte, however slowly they trickle
# A new connection's wait for its first byte; an authenticated keep-alive connection waits longer, past cloudflared's
# 90 s pooled-connection timeout, so the proxy does not close a connection cloudflared is about to reuse.
_FIRST_REQUEST_WAIT_S = 30.0
_KEEPALIVE_IDLE_S = 100.0
# The connection cap is this headroom plus the admission cap (MAXIM_PROXY_MAX_CONCURRENT, default 4: 128 in all):
# cloudflared's default idle pool (100) and the unadmitted GETs (/v1/models, debug, substrate) fit beside the admitted
# requests, so an operator who raises the admission cap raises this one with it. A request #1762's admission queue
# holds waiting also holds its connection here: that queue's depth must fit in the headroom.
_CONNECTION_HEADROOM = 124
_WRITE_SLICE_BYTES = 64 * 1024  # ``sendall``'s timeout bounds a whole call, so a large body is sent in slices


class _ClientSocketIO(socket.SocketIO):
    """A client connection's raw reader: while a request head is awaited, every recv waits only for the time left.

    ``arm(wait_s)`` starts a request: the first byte must arrive within ``wait_s``, then the whole head within
    ``_REQUEST_HEAD_DEADLINE_S`` of it; the socket timeout is set to the time left before EACH recv, so a head
    trickled a byte at a time is still cut at its deadline (a plain socket timeout restarts with every byte).
    ``disarm()`` ends the head and restores ``_CLIENT_IO_TIMEOUT_S`` for the body reads and the response writes,
    which share the socket's one timeout."""

    def __init__(self, sock: socket.socket) -> None:
        super().__init__(sock, "rb")
        self._conn = sock  # ``SocketIO._sock`` is not typed public
        self._until: float | None = None
        self._head_started = False

    def arm(self, wait_s: float) -> None:
        self._until = time.monotonic() + wait_s
        self._head_started = False

    def disarm(self) -> None:
        if self._until is not None:
            self._until = None
            self._conn.settimeout(_CLIENT_IO_TIMEOUT_S)

    def readinto(self, b: Any) -> int | None:
        if self._until is None:
            return super().readinto(b)
        left = self._until - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request head did not arrive in time")
        self._conn.settimeout(left)
        n = super().readinto(b)
        if n and not self._head_started:
            self._head_started = True
            self._until = time.monotonic() + _REQUEST_HEAD_DEADLINE_S
        return n


class _SlicedSocketWriter(io.BufferedIOBase):
    """A client connection's writer: ``sendall`` in ``_WRITE_SLICE_BYTES`` slices, so ``_CLIENT_IO_TIMEOUT_S``
    bounds each slice (a stalled reader) and not the whole body (a 16 MB bundle to a slow but live reader)."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock

    def writable(self) -> bool:
        return True

    def write(self, b: Any) -> int:
        with memoryview(b) as view, view.cast("B") as data:
            for start in range(0, len(data), _WRITE_SLICE_BYTES):
                self._sock.sendall(data[start : start + _WRITE_SLICE_BYTES])
            return len(data)

    def fileno(self) -> int:
        return self._sock.fileno()


class _LeaderProxyServer(ThreadingMixIn, HTTPServer):
    """The LeaderProxy's server: a thread per connection (cloudflared's HTTP/2 multiplexing arrives as concurrent
    connections; plain ``HTTPServer`` would block a POST behind a kept-alive GET), at most ``max_connections``
    at once. Over the cap a connection is closed unserved, with no thread. ``server_close`` ends every client
    connection still open: a handler waiting on its client (a kept-alive connection, which would otherwise wait out
    its idle timeout) exits at once; one waiting on the upstream is not interrupted, and ``server_close`` waits up to
    ``_CLOSE_WAIT_S`` for it, then logs a warning."""

    daemon_threads = True
    _CLOSE_WAIT_S = 2.0  # how long ``server_close`` waits for the handlers of the connections it closed

    def __init__(self, *args: Any, max_connections: int, **kwargs: Any) -> None:
        # Set before ``super().__init__``: a failed bind calls ``server_close`` from inside it.
        self._open_requests: set[Any] = set()
        self._open_changed = threading.Condition()
        self._closed = False
        super().__init__(*args, **kwargs)
        self.max_connections = max_connections
        self._connection_slots = threading.BoundedSemaphore(max_connections)
        self._last_refusal_log = 0.0

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._connection_slots.acquire(blocking=False):
            self.shutdown_request(request)
            now = time.monotonic()
            if now - self._last_refusal_log >= 60.0:
                self._last_refusal_log = now
                logger.warning("LeaderProxy: %d client connections open; refusing more", self.max_connections)
            return
        with self._open_changed:
            self._open_requests.add(request)
        try:
            super().process_request(request, client_address)  # starts the thread; it releases the slot
        except BaseException:
            self._forget(request)
            self._connection_slots.release()  # the thread never started (``can't start new thread``)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._forget(request)
            self._connection_slots.release()

    def shutdown_request(self, request: Any) -> None:
        self._forget(request)  # before the close, so ``server_close`` never shuts down a reused fd
        super().shutdown_request(request)

    def _forget(self, request: Any) -> None:
        with self._open_changed:
            self._open_requests.discard(request)
            self._open_changed.notify_all()

    def server_close(self) -> None:
        """Stop listening, then end every open client connection and wait (bounded) for its handler to exit. A
        second call only stops listening."""
        super().server_close()
        with self._open_changed:
            if self._closed:
                return
            self._closed = True
            open_requests = list(self._open_requests)
        for request in open_requests:
            try:
                request.shutdown(socket.SHUT_RDWR)  # wakes a handler blocked in recv or send
            except OSError as e:  # its handler closed it first
                logger.debug("LeaderProxy: a connection was already closed at server_close: %s", e)
        deadline = time.monotonic() + self._CLOSE_WAIT_S
        with self._open_changed:
            while self._open_requests and (left := deadline - time.monotonic()) > 0:
                self._open_changed.wait(left)
            if self._open_requests:
                logger.warning(
                    "LeaderProxy: %d connection handler(s) still running %.0f s after server_close",
                    len(self._open_requests),
                    self._CLOSE_WAIT_S,
                )


class _ProxyHandler(BaseHTTPRequestHandler):
    """Reverse-proxy handler with auth, logging, and debug endpoints."""

    # HTTP/1.1 is required for Transfer-Encoding: chunked.  Without this,
    # BaseHTTPRequestHandler defaults to HTTP/1.0 which doesn't support
    # chunked responses, and _proxy_request() would have to buffer the entire
    # llama-cpp response before sending — causing Cloudflare 524 timeouts on
    # long-inference requests (~105-125s generation time > Cloudflare's edge
    # timeout). HTTP/1.1 is a superset of HTTP/1.0 for all non-proxy paths.
    protocol_version = "HTTP/1.1"

    # Set by the server factory (class-level attrs). ``None`` means the factory
    # never configured auth: every request is refused (fail closed).
    auth: ProxyAuth | None = None
    upstream_url: str = "http://127.0.0.1:8100"
    request_log: _RequestLog | None = None
    lane_metrics: Any = None  # LaneMetrics instance for the large tier
    # #1609: set per server by the factory. ``None`` (a handler built without it) reads as 0 in flight and no cache.
    upstream_in_flight_counter: UpstreamInFlight | None = None
    models_cache: _UpstreamModelsCache | None = None
    concurrency_semaphore: threading.Semaphore | None = None  # Phase 7b
    rate_limiter: Any = None  # PeerRateLimiter instance (Phase 7b)
    start_time: float = 0.0
    # 1.2 P2P Slice B: an OasisStore enables the /v1/substrate/* exchange
    # endpoints. Default None → those routes 404 (no new always-on peer
    # surface on an ordinary leader; `maxim oasis serve` injects a store).
    oasis_store: Any = None
    # Per connection, set by ``setup``. The class defaults fail closed: a handler built without ``setup`` keeps no
    # connection alive.
    _authenticated: bool = False
    _client_io: _ClientSocketIO | None = None
    _last_error_log: float = 0.0  # class-wide: rate-limits ``log_error`` across every connection

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Route to structured logger instead of stderr
        pass

    def log_error(self, format: str, *args: Any) -> None:  # noqa: A002
        """http.server's own errors (a request head cut at its deadline, a malformed request): one INFO line per
        10 s at most, so slow or idle clients show in the log without a flood of them filling it."""
        now = time.monotonic()
        if now - _ProxyHandler._last_error_log >= 10.0:
            _ProxyHandler._last_error_log = now
            logger.info("LeaderProxy client %s: " + format, self.client_address[0], *args)

    # ─── the connection's bounds (``_ClientSocketIO``, ``_SlicedSocketWriter``) ──

    def setup(self) -> None:
        """A copy of ``socketserver.StreamRequestHandler.setup`` (CPython 3.10–3.13) with this proxy's reader and
        writer (the bounds above the class); it does not call ``super().setup()``, which would build a second reader."""
        self.connection = self.request
        self.connection.settimeout(_CLIENT_IO_TIMEOUT_S)
        if self.disable_nagle_algorithm:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, True)
        self._client_io = _ClientSocketIO(self.connection)
        conn: Any = self.connection
        conn._io_refs += 1  # as socket.makefile counts its readers (CPython's socket._io_refs)
        self.rfile = io.BufferedReader(self._client_io)
        self.wfile = _SlicedSocketWriter(self.connection)
        self._authenticated = False

    def handle_one_request(self) -> None:
        """One request, its head bounded in time; a connection stays open only once a request on it authenticated
        (an unauthenticated keep-alive, an OPTIONS every 29 s, would otherwise hold its thread for good)."""
        client_io = self._client_io
        if client_io is not None:
            client_io.arm(_KEEPALIVE_IDLE_S if self._authenticated else _FIRST_REQUEST_WAIT_S)
        try:
            super().handle_one_request()
        finally:
            if client_io is not None:
                client_io.disarm()
        if not self._authenticated:
            self.close_connection = True

    # ─── admission control (Phase 7b) ────────────────────────────────

    def _check_admission(self) -> bool:
        """Check concurrency cap + per-peer rate limit. Returns True if allowed."""
        # Per-peer rate limit
        if self.rate_limiter is not None:
            peer_key = self.client_address[0]  # bucket by IP; all peers share one cluster key
            if not self.rate_limiter.try_acquire(peer_key):
                self._send_json(
                    429,
                    {
                        "error": "Rate limit exceeded",
                        "retry_after_s": 1,
                    },
                    headers={"X-Maxim-Queue-Depth": str(self._queue_depth())},
                )
                logger.info(
                    "proxy: rate-limited peer=%s",
                    self.client_address[0],
                )
                return False
        # Concurrency cap
        if self.concurrency_semaphore is not None:
            if not self.concurrency_semaphore.acquire(blocking=False):
                queue_depth = self._queue_depth()
                self._send_json(
                    429,
                    {
                        "error": "Too many concurrent requests",
                        "queue_depth": queue_depth,
                    },
                    headers={"X-Maxim-Queue-Depth": str(queue_depth)},  # the peer reads the header (#1609)
                )
                logger.info(
                    "proxy: concurrency-limited peer=%s depth=%d",
                    self.client_address[0],
                    queue_depth,
                )
                return False
        return True

    def _release_concurrency(self) -> None:
        """Release the concurrency semaphore after a proxied request completes."""
        if self.concurrency_semaphore is not None:
            self.concurrency_semaphore.release()

    def _queue_depth(self) -> int:
        """The in-flight count for the X-Maxim-Queue-Depth header and the 429 body: :meth:`upstream_in_flight`
        (#1609: it read ``LaneMetrics.current_in_flight``, which nothing fed before #1609 and which counts chat
        completions only, so it was always 0)."""
        return self.upstream_in_flight()

    def upstream_in_flight_idle_s(self) -> float | None:
        """Seconds since the upstream's last progress on an in-flight request (:meth:`UpstreamInFlight.idle_s`);
        ``None`` when nothing is in flight or the handler was built without a counter."""
        counter = self.upstream_in_flight_counter
        return counter.idle_s() if counter is not None else None

    def upstream_in_flight(self) -> int:
        """Requests this proxy has forwarded upstream and not yet finished: the ONE accessor for that number.

        See :class:`UpstreamInFlight` for what it counts and what it does not (the leader's own direct calls).
        ``/v1/debug/ping`` reports it as ``in_flight``; #1762's admission reads it here too. 0 when the handler was
        built without a counter.
        """
        counter = self.upstream_in_flight_counter
        return counter.count if counter is not None else 0

    # Maximum request body size (1 MB). Prevents memory exhaustion from oversized payloads.
    MAX_BODY_SIZE = 1_048_576

    # A substrate bundle (nac.json + ec.json + manifest, ZIP-compressed) is
    # larger than an LLM request but still bounded — cap the /contribute body
    # well above a typical taught-want bundle yet far below anything that
    # threatens memory (the concurrency semaphore bounds how many land at once).
    SUBSTRATE_MAX_BUNDLE_BYTES = 16 * 1_048_576

    # This request's target, set once by ``parse_request``. ``None`` means not parsed (a handler built without
    # it); it then matches no route and ``_proxy_request`` refuses it.
    _request_target: _RequestTarget | None = None

    def parse_request(self) -> bool:
        """Parse the request line and headers, then refuse a malformed target, header or body framing.

        This is the one gate every method passes before routing or auth, and the one reader of the raw
        ``self.path``: a target that is not plain origin form gets 400, and a malformed header, a
        ``Transfer-Encoding``, a malformed ``Content-Length`` or an oversized body is refused, each with the
        connection closed (``_send_json`` closes on every error), so no unread bytes are parsed as a request.
        """
        self._request_target = None
        try:
            parsed = super().parse_request()
        finally:
            client_io = self._client_io
            if client_io is not None:
                client_io.disarm()  # the head is in: the body and the response get the per-operation timeout
        if not parsed:
            return False
        refusal = _framing_refusal(self.headers)
        if refusal is None:
            self._request_target = _parse_request_target(self.path)
            if self._request_target is None:
                refusal = (400, "Malformed request target")
        if refusal is None:
            return True
        logger.warning("Refused request: peer=%s status=%d %s", self.client_address[0], refusal[0], refusal[1])
        self._send_json(refusal[0], {"error": refusal[1]})
        return False

    def _route_path(self) -> str:
        """The path routes match on: the target ``parse_request`` stored, or ``""`` (no route) when unparsed."""
        return self._request_target.path if self._request_target is not None else ""

    def _read_body(self, max_size: int | None = None) -> bytes | None:
        """Read request body with size limit. Returns None if no body or over limit."""
        limit = max_size or self.MAX_BODY_SIZE
        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (ValueError, TypeError):
            # parse_request already refused a malformed Content-Length with a 400, so a served request never
            # reaches this; a handler built without parse_request treats it as "no readable body".
            return None
        if content_length <= 0:
            return None
        if content_length > limit:
            self._send_json(413, {"error": f"Request body too large (max {limit} bytes)"})
            return None
        return self.rfile.read(content_length)

    # ─── auth ─────────────────────────────────────────────────────────

    def _check_auth(self) -> bool:
        """Enforce Authorization-header auth. Returns True if authorized.

        Parses the auth *scheme* (the first whitespace-delimited token)
        before the credential, then dispatches on it. 1.0 supports
        ``Bearer`` only — but an unknown scheme (a future
        ``Signature`` / RFC 9421, ``HSM-Sig``, or mTLS variant a peer
        might send) returns a clean ``401`` rather than being mistaken
        for a malformed Bearer token. The dispatch is structured so
        1.1+ adds a scheme by extending the branch table, not by
        special-casing a second string compare (CC13 auth
        format-freeze). Scheme names are matched case-insensitively per
        RFC 7235; the credential comparison stays constant-time.
        """
        if self.auth is None:
            logger.error("LeaderProxy has no auth configured; refusing peer=%s", self.client_address[0])
            self._send_json(500, {"error": "proxy auth not configured"})
            return False
        if not self.auth.is_bearer:
            self._authenticated = True  # the operator's --insecure: every request is admitted
            return True
        api_key = self.auth.key
        assert api_key is not None  # ProxyAuth.__post_init__ guarantees it for the bearer kind
        auth = self.headers.get("Authorization", "")
        scheme, _, credential = auth.partition(" ")

        if scheme.lower() == "bearer":
            # Constant-time compare on the credential only; the scheme is
            # not secret, so comparing it directly leaks nothing.
            # ``secrets.compare_digest`` raises TypeError on a non-ASCII
            # ``str`` credential — treat that as a non-match (a non-ASCII
            # credential can never equal an ASCII api_key) so a crafted
            # ``Authorization: Bearer <non-ascii>`` yields a clean 401
            # instead of an unhandled 500 from the request handler.
            try:
                credential_ok = secrets.compare_digest(credential, api_key)
            except TypeError:
                credential_ok = False
            if credential_ok:
                self._authenticated = True  # this connection may now be kept alive (handle_one_request)
                return True
            # Log ONLY the peer + a static reason — never key material, not
            # even a prefix or a hash of it. (Logging a prefix trips CodeQL
            # clear-text-logging; hashing the credential trips
            # weak-sensitive-data-hashing — an auth-failure log line simply
            # should not carry anything derived from the secret. Operators
            # diagnose key mismatches with `maxim doctor` / `maxim peer test`.)
            logger.warning(
                "Auth failed: peer=%s reason=invalid_bearer_credential",
                self.client_address[0],
            )
            self._send_json(401, {"error": "Invalid API key"})
            return False

        # Unknown or missing scheme. Return 401 (not 400, not silent
        # accept) so a future-scheme client gets an actionable response
        # and a 1.0 leader never mistakes a Signature/mTLS header for a
        # broken Bearer.
        logger.warning(
            "Auth failed: peer=%s unsupported authorization scheme=%s",
            self.client_address[0],
            scheme if scheme else "<none>",
        )
        self._send_json(401, {"error": "Unsupported or missing authorization scheme"})
        return False

    def _admin_refused(self, action: str) -> bool:
        """Send 403 and return True unless this proxy may run ``/v1/admin/<action>``.

        Called by every admin handler after ``_check_auth`` passed. Two conditions,
        both required: the proxy authenticates with a bearer key (an insecure
        proxy never exposes admin), and the operator opted in
        (:func:`_remote_update_allowed`). While config.json does not load, the
        answer is the 503 every inference request gets (D1): remote admin fails
        closed then, even with the env opt-in set, and advice to opt in would be
        wrong.
        """
        if self.auth is None or not self.auth.is_bearer:
            self._send_json(403, {"error": f"Remote {action} needs a bearer-authenticated proxy."})
            return True
        from maxim.exceptions import CONFIG_JSON_UNLOADABLE

        try:
            _require_config_json_loads()
        except CONFIG_JSON_UNLOADABLE as exc:
            self._send_config_refusal("admin", self.client_address[0], exc)
            return True
        if not _remote_update_allowed():
            self._send_json(403, {"error": _REMOTE_UPDATE_DISABLED})
            return True
        return False

    # ─── debug endpoints (served directly, not proxied) ───────────────

    def _handle_debug_status(self) -> None:
        """GET /v1/debug/status. Its ``infer_lane`` (read by ``maxim peer status``): ``in_flight`` is the proxy's
        own count of EVERY forwarded request, whatever its path (:meth:`upstream_in_flight`), while
        ``total_requests`` and ``avg_latency_ms`` come from the large lane's ``LaneMetrics``, which the proxy feeds
        for chat completions only (whole-forward latency, #1609)."""
        gpu = _query_nvidia_smi()
        # Include active LLM model info from lane_backends
        active_model = None
        llm_uptime_s = None
        try:
            import maxim.runtime.llm_server as _srv

            active_model = _srv._active_model
            if _srv._llm_start_time is not None:
                llm_uptime_s = round(time.time() - _srv._llm_start_time, 1)
        except Exception:
            pass

        # Lane metrics (infer lane)
        lane_metrics = None
        try:
            from maxim.models.language.lane_metrics import get_metrics_registry

            m = get_metrics_registry().get("large")
            lane_metrics = {
                # #1609: LaneMetrics has no ``total_requests``; reading it raised into the ``except`` below, so
                # ``infer_lane`` was always None.
                "total_requests": m.jobs_submitted,
                "in_flight": self.upstream_in_flight(),  # every forwarded path; the two others: completions only
                "avg_latency_ms": round(m.avg_latency_ms, 1) if m.avg_latency_ms else None,
            }
        except Exception:
            pass

        self._send_json(
            200,
            {
                "status": "ok",
                "maxim_uptime_s": round(time.time() - self.start_time, 1),
                "llm_model": active_model,
                "llm_uptime_s": llm_uptime_s,
                "gpu": gpu,
                "infer_lane": lane_metrics,
                "timestamp": time.time(),
            },
        )

    def _handle_debug_heartbeat(self) -> None:
        try:
            from maxim.runtime.heartbeat import get_heartbeat_monitor

            self._send_json(200, get_heartbeat_monitor().snapshot())
        except Exception:
            # Fallback: at least return system metrics
            try:
                from maxim.runtime.system_metrics import collect_all

                self._send_json(200, collect_all())
            except Exception:
                self._send_json(200, {"error": "heartbeat not available"})

    def _handle_debug_metrics(self) -> None:
        try:
            from maxim.models.language.lane_metrics import get_metrics_registry

            self._send_json(200, get_metrics_registry().snapshot())
        except Exception:
            self._send_json(200, {})

    def _handle_debug_version(self) -> None:
        try:
            from maxim import get_version_info

            self._send_json(200, get_version_info())
        except Exception:
            self._send_json(200, {"version": "unknown"})

    def _handle_debug_logs(self) -> None:
        """GET /v1/debug/logs?since_seq=N&limit=200 — return recent log lines."""
        buf = _ensure_log_buffer()

        # Parse query params
        from urllib.parse import parse_qs

        params = parse_qs(self._request_target.query if self._request_target is not None else "")
        since_seq = int(params.get("since_seq", ["-1"])[0])
        since_ts = float(params.get("since_ts", ["0"])[0])
        limit = min(int(params.get("limit", ["200"])[0]), 500)

        entries = buf.get_since(since_ts=since_ts, since_seq=since_seq, limit=limit)
        self._send_json(
            200,
            {
                "entries": entries,
                "count": len(entries),
                "latest_seq": buf.latest_seq(),
            },
        )

    def _handle_debug_ping(self) -> None:
        """GET /v1/debug/ping — identify this service as LeaderProxy.

        Unlike /v1/debug/version (which llama-cpp-server could also serve),
        this endpoint is ONLY served by LeaderProxy. Peers use it to confirm
        the tunnel is routing to the proxy (port 8099), not directly to the
        upstream inference server (port 8100).

        Includes ``llm_ready`` field so peers can distinguish "proxy up" from
        "LLM model loaded and ready to serve inference.", and ``server_llm``, server mode's startup verdict
        (``{"ready": false, "reason": ...}`` when its LLM never became ready, #1338; ``None`` outside server mode).
        """
        llm_ready = self._probe_upstream_ready()
        self._send_json(
            200,
            {
                "service": "LeaderProxy",
                "proxy_port": self.server.server_address[1],
                "upstream": self.upstream_url,
                "auth_enabled": self.auth is not None and self.auth.is_bearer,
                "uptime_s": round(time.time() - self.start_time, 1),
                "llm_ready": llm_ready,
                # #1609: requests forwarded upstream and not yet finished. A peer sends no readiness probe while
                # this is above 0 (its outcome is ``busy``), so an abandoned probe cannot pile up in llama's queue.
                "in_flight": self.upstream_in_flight(),
                # Owner decision 2026-12-05: seconds since the upstream last made progress (null when idle). A peer
                # reads ``busy`` only while this is within its bound; past it the leader is treated as wedged.
                "in_flight_idle_s": self.upstream_in_flight_idle_s(),
                "server_llm": server_llm_status(),
            },
        )

    def _probe_upstream_ready(self) -> bool:
        """Is the upstream LLM server up with its model loaded? A KEYLESS ``GET /v1/models`` (#1609).

        Keyless on purpose: llama-cpp-server authenticates every route before it takes its generation lock, so a
        keyless request gets its 401 at once even while a stream runs, where a keyed one would queue behind the
        stream (``--interrupt_requests False``). A cold server refuses connections (it loads the model before it
        listens), so a 401 means loaded. True on 200 (an unkeyed server) or 401/403, and on a READ timeout after the
        connection was accepted: an unkeyed upstream (``maxim oasis serve --insecure``, a hand-started server) has
        no auth step, so even this probe waits on the generation lock mid-stream, and a listener means loaded. False
        on a refused connection, a connect timeout or any other error. The "Auth in health probes" invariant in
        docs/agents/llm-routing.md owns this rule.
        """
        from maxim.utils import http as _http

        probe = f"{self.upstream_url}/v1/models"
        try:
            resp = _http.fetch_url(
                probe,
                method="GET",
                timeout=_http.TimeoutPolicy(connect_s=0.8, read_s=1.5, pool_s=2.0),
            )
            return resp.status == 200
        except _http.HTTPAuthError:
            # 401: the server is up and loaded, and refused a request that carries no key — "ready"
            return True
        except _http.HTTPTimeout as e:
            # Connected, then no answer: an unkeyed server busy generating (it listens only once loaded).
            return e.phase == "read"
        except Exception:
            return False

    def _handle_models(self) -> None:
        """GET /v1/models, answered by the proxy itself (#1609, owner decision 4), never forwarded.

        With ``--interrupt_requests False`` a keyed upstream ``/v1/models`` waits until a running stream ends, so a
        peer's liveness probe (stage 1) would time out on a busy leader. Instead the keyless liveness check
        (:meth:`_probe_upstream_ready`) decides up or down, and:

        - down: 502 (the forward path's own body), and the cache is cleared;
        - empty cache (first read, or after a swap or an outage): one keyed read, cached on success. If it times out
          (llama's lock is held) and this process runs its own server there, a minimal list naming that model;
          otherwise 503 with ``"type": "models_unread"``, which a peer reads as ``loading`` (or ``busy``);
        - cached list: served; it is re-read keyed at most once per ``_MODELS_REFRESH_MIN_S`` and only with nothing
          in flight (so it cannot queue behind this proxy's own traffic), and kept on a failed re-read. Between
          refreshes it can be stale (see :class:`_UpstreamModelsCache`).

        A read stores only if no clear (a swap, an outage) came while it was in flight.
        """
        cache = self.models_cache
        if not self._probe_upstream_ready():
            if cache is not None:
                cache.clear()
            self._send_json(
                502, {"error": "Upstream connection failed — LLM server may be restarting", "retry_after_s": 5}
            )
            return
        body = cache.get() if cache is not None else None
        if body is None or (
            cache is not None and self.upstream_in_flight() == 0 and cache.refresh_due(_MODELS_REFRESH_MIN_S)
        ):
            generation = cache.begin_read() if cache is not None else 0
            fresh, timed_out = self._read_upstream_models()
            if fresh is not None:
                if cache is not None:
                    cache.store(fresh, generation=generation)
                body = fresh
            elif body is None and timed_out:
                body = self._own_served_models()
        if body is None:
            from maxim.runtime.llm_server import MODELS_UNREAD_TYPE

            self._send_json(
                503,
                {
                    "error": "The LLM server is up but its model list has not been read yet",
                    "type": MODELS_UNREAD_TYPE,  # a peer reads it as ``loading`` (``busy`` when in flight)
                    "retry_after_s": 5,
                },
            )
            return
        self._send_bytes(200, body, "application/json")

    def _read_upstream_models(self) -> tuple[bytes | None, bool]:
        """A keyed ``GET /v1/models`` from the upstream: ``(body, timed_out)``, the body only when it is a 200
        OpenAI model list (else logged). Short timeouts: the generation lock may be held."""
        from maxim.utils import http as _http

        headers: dict[str, str] = {}
        if self.auth is not None and self.auth.is_bearer:
            headers["Authorization"] = f"Bearer {self.auth.key}"
        try:
            resp = _http.fetch_url(
                f"{self.upstream_url}/v1/models",
                method="GET",
                headers=headers,
                timeout=_http.TimeoutPolicy(connect_s=0.8, read_s=2.0, pool_s=3.0),
            )
        except _http.HTTPTimeout:
            logger.info("proxy: keyed upstream /v1/models read timed out (the generation lock is held)")
            return None, True
        except _http.HTTPError as e:
            logger.info("proxy: keyed upstream /v1/models read failed (%s)", type(e).__name__)
            return None, False
        body = resp.content or b""
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if resp.status != 200 or not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
            logger.info("proxy: upstream /v1/models answered %d without a model list", resp.status)
            return None, False
        return body, False

    def _own_served_models(self) -> bytes | None:
        """A minimal model list naming the model this process's own server serves on the upstream port (llama
        reports its ``--model`` value as the id), or ``None`` when this process runs no server there. Not cached:
        the next request with the lock free reads the real list."""
        from maxim.runtime.llm_server import active_spawner

        own = active_spawner()
        if own is None or own.base_url.rstrip("/").removesuffix("/v1") != self.upstream_url.rstrip("/"):
            return None
        return json.dumps(
            {"object": "list", "data": [{"id": own.model_path, "object": "model", "owned_by": "me"}]}
        ).encode()

    def _handle_debug_last_requests(self) -> None:
        if self.request_log is None:
            self._send_json(200, {"total_requests": 0, "recent": []})
            return
        # Restrict to localhost for security
        peer = self.client_address[0]
        if peer not in ("127.0.0.1", "::1"):
            self._send_json(403, {"error": "localhost only"})
            return
        self._send_json(200, self.request_log.snapshot())

    def _handle_debug_vram(self) -> None:
        """GET /v1/debug/vram — VRAM projection and live nvidia-smi metrics.

        Returns the leader's current VRAM state as JSON. Calls
        :func:`project_vram_usage` from ``runtime/lane_models.py`` (the
        pure-data helper that both ``check_vram_pressure`` and
        ``_check_vram_spillover_risk`` already delegate to) and formats
        the ``VRAMProjection`` dataclass + live nvidia-smi ratio into a
        JSON response.

        503 if nvidia-smi is unavailable (not a GPU node).
        """
        gpu = _query_nvidia_smi()
        if gpu is None:
            self._send_json(
                503,
                {
                    "error": "nvidia-smi unavailable",
                    "fix": "This endpoint requires an NVIDIA GPU with nvidia-smi installed.",
                },
            )
            return

        # Import thresholds from the single source of truth in lane_models.
        from maxim.runtime.lane_models import (
            _SPILLOVER_RATIO,
            _SPILLOVER_WARN_RATIO,
            project_vram_usage,
        )

        vram_used_gb = float(gpu.get("vram_used_gb") or 0.0)
        vram_total_gb = float(gpu.get("vram_total_gb") or 0.0)
        ratio = round(vram_used_gb / vram_total_gb, 4) if vram_total_gb > 0 else 0.0

        live = {
            "vram_used_gb": vram_used_gb,
            "vram_total_gb": vram_total_gb,
            "vram_utilization_pct": gpu.get("utilization_pct"),
            "temperature_c": gpu.get("temperature_c"),
            "ratio": ratio,
            "spillover": ratio > _SPILLOVER_RATIO,
            "warning": ratio > _SPILLOVER_WARN_RATIO,
        }

        # Build projection from active model + running n_ctx.
        projection = None
        try:
            import maxim.runtime.llm_server as _srv

            active_profile = _srv._active_model
            if active_profile:
                # Extract port from upstream_url (always http://127.0.0.1:{port}).
                try:
                    from urllib.parse import urlparse

                    upstream_port = urlparse(self.upstream_url).port or DEFAULT_UPSTREAM_PORT
                except Exception:
                    upstream_port = DEFAULT_UPSTREAM_PORT
                # A leader's server holds the mesh key, which is this proxy's bearer key (#1314); #1408 item 1
                # (a leader-local server key) would change that, and this line with it.
                upstream_key = self.auth.key if self.auth is not None and self.auth.is_bearer else None
                from maxim.runtime.local_server_spawner import served_n_ctx

                running_n_ctx = served_n_ctx(upstream_port, api_key=upstream_key)
                if running_n_ctx and running_n_ctx > 0:
                    from maxim.models.language.config import get_profile

                    profile_meta = get_profile(active_profile) or {}
                    vram_proj = project_vram_usage(
                        active_profile,
                        profile_meta,
                        running_n_ctx,
                        vram_total_gb,
                    )
                    if vram_proj is not None:
                        projection = {
                            "profile": vram_proj.profile,
                            "n_ctx": vram_proj.n_ctx,
                            "weights_gb": vram_proj.weights_gb,
                            "kv_cache_gb": round(vram_proj.kv_cache_gb, 3),
                            "headroom_gb": round(vram_proj.headroom_gb, 3),
                            "projected_total_gb": round(vram_proj.projected_total_gb, 3),
                            "physical_vram_gb": vram_proj.physical_vram_gb,
                            "spillover_risk": vram_proj.spillover_risk,
                            "recommended_n_ctx": vram_proj.recommended_n_ctx,
                        }
        except Exception:
            logger.debug("vram endpoint: projection unavailable", exc_info=True)

        self._send_json(
            200,
            {
                "live": live,
                "projection": projection,
                "thresholds": {
                    "spillover_ratio": _SPILLOVER_RATIO,
                    "warn_ratio": _SPILLOVER_WARN_RATIO,
                },
                "timestamp": time.time(),
            },
        )

    def _is_debug_path(self, path: str) -> bool:
        """True when ``path``, a parsed target's path (see ``_route_path``), is a debug route."""
        return path in (
            "/v1/debug/ping",
            "/v1/debug/status",
            "/v1/debug/heartbeat",
            "/v1/debug/metrics",
            "/v1/debug/version",
            "/v1/debug/logs",
            "/v1/debug/last-requests",
            "/v1/debug/vram",
            "/v1/debug/deps",
            "/v1/debug/install-status",
        )

    def _route_debug(self, path: str) -> None:
        """Dispatch ``path``, a parsed target's path (see ``_route_path``), to its debug handler."""
        stripped = path
        if stripped == "/v1/debug/ping":
            self._handle_debug_ping()
        elif stripped == "/v1/debug/status":
            self._handle_debug_status()
        elif stripped == "/v1/debug/heartbeat":
            self._handle_debug_heartbeat()
        elif stripped == "/v1/debug/metrics":
            self._handle_debug_metrics()
        elif stripped == "/v1/debug/version":
            self._handle_debug_version()
        elif stripped == "/v1/debug/logs":
            self._handle_debug_logs()
        elif stripped == "/v1/debug/last-requests":
            self._handle_debug_last_requests()
        elif stripped == "/v1/debug/vram":
            self._handle_debug_vram()
        elif stripped == "/v1/debug/deps":
            self._handle_debug_deps()
        elif stripped == "/v1/debug/install-status":
            self._send_json(200, dict(_install_status))
        else:
            self._send_json(404, {"error": "Not found"})

    # ─── reverse proxy ────────────────────────────────────────────────

    def _prepare_forward(
        self, request_id: str, peer_ip: str, t0: float
    ) -> tuple[_RequestTarget, bytes | None, str] | None:
        """Read the body and build the upstream URL, or send the refusal and return None.

        ``parse_request`` already refused any framing but one plain ``Content-Length`` within
        ``_MAX_REQUEST_BODY_BYTES``, so the read is bounded. The upstream URL is built from its parts, never
        joined with the raw target.
        """
        target = self._request_target
        if target is None:
            self._send_json(400, {"error": "Malformed request target"})
            return None
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length > 0 else None
        if self._refused_config(target, request_id, peer_ip):
            return None
        if self._refused_oversize(body, target, request_id, peer_ip, t0):
            return None
        upstream = _upstream_url_for(self.upstream_url, target)
        if upstream is None:
            logger.error("Refused request: peer=%s upstream URL left the configured host", peer_ip)
            self._send_json(400, {"error": "Malformed request target"})
            return None
        return target, body, upstream

    def _refused_config(self, target: _RequestTarget, request_id: str, peer_ip: str) -> bool:
        """Send a 503 and return True when config.json on this leader does not load (D1, owner decision): checked
        on every inference path, whatever the context-admission settings, so a hand edit after start that leaves
        the file invalid fails each request closed until it loads again (:func:`_require_config_json_loads`)."""
        if target.path not in _PROXY_INFERENCE_PATHS:
            return False
        from maxim.exceptions import CONFIG_JSON_UNLOADABLE

        try:
            _require_config_json_loads()
        except CONFIG_JSON_UNLOADABLE as exc:
            self._send_config_refusal(request_id, peer_ip, exc)
            return True
        return False

    def _send_config_refusal(self, request_id: str, peer_ip: str, exc: BaseException) -> None:
        from maxim.runtime.config_loader import config_refusal_display

        logger.error(
            "Refused request: req=%s peer=%s config.json does not load: %s",
            request_id[:8] if request_id else "none",
            peer_ip,
            config_refusal_display(exc)[0],  # once per refused request, and it can quote the file: bounded (#974)
        )
        from maxim.runtime.llm_server import CONFIG_JSON_UNLOADABLE_TYPE

        self._send_json(
            503,
            {
                "error": "config.json on this leader does not load; run `maxim doctor` on it",
                "type": CONFIG_JSON_UNLOADABLE_TYPE,  # a peer reports the leader-side fix, not "not responding"
            },
        )

    def _refused_oversize(
        self, body: bytes | None, target: _RequestTarget, request_id: str, peer_ip: str, t0: float
    ) -> bool:
        """Send a 413 and return True when an inference request would overflow the context window.

        llm_timeout_scalability.md follow-up: context-overflow admission. Reject prompts that would exceed the
        upstream model's context window with a typed 413 BEFORE forwarding. Without this gate, oversize prompts
        cause llama-cpp-server to silently abort mid-generation, producing a stream that limps along with
        keepalives until upstream gives up — terrible debugging UX and wasted upstream compute on a
        guaranteed-to-fail request.

        The gate is OFF when MAXIM_LLM_N_CTX is unset (graceful default for existing setups) or when
        MAXIM_PROXY_CONTEXT_ADMISSION=0 (explicit opt-out). It matches the canonical target path, the one that is
        forwarded, so no spelling of an inference path skips it.
        """
        if body is None or target.path not in _PROXY_INFERENCE_PATHS or not _is_admission_enabled():
            return False
        from maxim.exceptions import CONFIG_JSON_UNLOADABLE

        try:
            n_ctx = _get_proxy_context_window()
        except CONFIG_JSON_UNLOADABLE as exc:
            # Not "no context window configured": the gate cannot know it, so the request fails closed (D1).
            self._send_config_refusal(request_id, peer_ip, exc)
            return True
        if n_ctx is None:
            return False
        rejection = _check_context_admission(body, n_ctx, _resolve_context_overhead_tokens())
        if rejection is None:
            return False
        elapsed_ms = (time.time() - t0) * 1000
        err = rejection["error"]
        logger.warning(
            "Rejected oversize request: req=%s peer=%s path=%s prompt_tokens=%d max_tokens=%d ctx=%d",
            request_id[:8] if request_id else "none",
            peer_ip,
            target.path,
            err["estimated_prompt_tokens"],
            err["max_tokens"],
            n_ctx,
        )
        body_bytes = json.dumps(rejection).encode()
        self.send_response(413)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Maxim-Proxy-Ms", f"{elapsed_ms:.0f}")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)
        self.wfile.flush()
        return True

    # Hop-by-hop headers never forwarded upstream; httpx sets Content-Length from the body itself.
    _SKIP_FORWARD_HEADERS = frozenset(
        {
            "host",
            "connection",
            "transfer-encoding",
            "te",
            "trailer",
            "upgrade",
            "proxy-connection",
            "keep-alive",
            "content-length",
        }
    )

    def _forwarded_headers(self) -> dict[str, str]:
        """The client's headers to forward upstream verbatim, without the hop-by-hop ones: the fixed set, plus
        every header the request's own ``Connection`` header names (RFC 9110 §7.6.1)."""
        named = {t.strip().lower() for t in (self.headers.get("Connection") or "").split(",") if t.strip()}
        skip = self._SKIP_FORWARD_HEADERS | named
        return {k: v for k, v in self.headers.items() if k.lower() not in skip}

    def _proxy_request(self, method: str) -> None:
        """Forward the request to the upstream llama-cpp-server."""
        from maxim.utils import http as _http

        request_id = self.headers.get("X-Maxim-Request-Id", "")
        peer_ip = self.client_address[0]
        t0 = time.time()

        prepared = self._prepare_forward(request_id, peer_ip, t0)
        if prepared is None:
            return
        target, body, upstream = prepared
        forwarded_headers = self._forwarded_headers()

        # Forward to upstream — use raw_proxy_forward_streaming to stream
        # chunks as they arrive from llama-cpp-server.  This prevents
        # Cloudflare 524 timeouts: the edge sees the first byte of the
        # response as soon as the model starts generating (~0.5s), rather
        # than waiting for the full 105-125s inference to complete before
        # any data is sent downstream.  protocol_version="HTTP/1.1" (set
        # on the class) enables Transfer-Encoding: chunked on this path.
        #
        # For connection/timeout failures the stream never opens — fall
        # through to the buffered 502 path instead.
        resp_code = 502
        resp_headers: dict[str, str] = {}
        resp_body = b""
        server_ms: float | None = None
        gpu: dict | None = None
        elapsed_ms: float = 0.0

        stream: "_http.StreamingResponse | None" = None
        # Stage 3 keepalive state — declared at the same scope as
        # ``stream`` so the ``finally`` block can stop the emitter on
        # every exit path, including upstream errors that occur before
        # the SSE check.
        keepalive_thread: threading.Thread | None = None
        keepalive_stop = threading.Event()
        write_lock = threading.Lock()
        # #1609: counted from here until its upstream stream is closed, on every exit path (``finally`` below).
        call = _UpstreamCall(self.upstream_in_flight_counter, self.lane_metrics, target.path)
        try:
            stream = _http.raw_proxy_forward_streaming(
                upstream,
                method,
                headers=forwarded_headers,
                body=body,
                timeout=_INFERENCE_PROXY_TIMEOUT_S,
            )
            resp_code = stream.status
            resp_headers = dict(stream.headers)
            if not _is_event_stream_response(resp_headers):
                # #1609: llama sends a buffered reply's headers only at completion, so they are progress. A stream's
                # 200 headers are not: EventSourceResponse sends them BEFORE the generation lock is taken.
                call.progress()
            server_ms_raw = resp_headers.get("openai-processing-ms") or resp_headers.get("Openai-Processing-Ms")
            if server_ms_raw:
                try:
                    server_ms = float(server_ms_raw)
                except (ValueError, TypeError):
                    pass

            elapsed_ms = (time.time() - t0) * 1000

            # Headers are available immediately (before body) — send them
            # now so Cloudflare and the peer know the response has started.
            self.send_response(resp_code)
            # Forward upstream headers; strip hop-by-hop, content-length (we're using chunked encoding
            # so it is invalid) and content-encoding (the relayed body is decoded, #1898).
            skip_resp_headers = {"transfer-encoding", "connection", "keep-alive", "content-length", "content-encoding"}
            for key, val in resp_headers.items():
                if key.lower() not in skip_resp_headers:
                    self.send_header(key, val)
            # Inject Maxim trace headers
            self.send_header("X-Maxim-Proxy-Ms", f"{elapsed_ms:.0f}")
            self.send_header("X-Maxim-Queue-Depth", f"{self._queue_depth()}")
            if server_ms is not None:
                self.send_header("X-Maxim-Server-Ms", f"{server_ms:.0f}")
            gpu = _query_nvidia_smi()
            if gpu is not None:
                self.send_header("X-Maxim-GPU-Util", f"{gpu['utilization_pct']:.0f}")
                self.send_header("X-Maxim-GPU-VRAM", f"{gpu['vram_used_gb']:.1f}/{gpu['vram_total_gb']:.0f}")
                if gpu.get("temperature_c") is not None:
                    self.send_header("X-Maxim-GPU-Temp", f"{gpu['temperature_c']:.0f}")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            # Stage 3 (llm_timeout_scalability.md): start the TTFT
            # keepalive emitter if upstream responded with an SSE stream.
            # During the silent window between response headers and the
            # first generated token, the emitter writes ``: keepalive``
            # comment frames every ~30s to defeat cloudflared's ~100s
            # tunnel idle timeout. The stop_event is set on the first
            # real chunk (or any error path) so the daemon thread exits
            # cleanly. ``write_lock`` serialises the emitter and the
            # main chunk writer because both target ``self.wfile``.
            if _is_event_stream_response(resp_headers):
                keepalive_thread = threading.Thread(
                    target=_run_keepalive_emitter,
                    args=(
                        self.wfile,
                        write_lock,
                        keepalive_stop,
                        _resolve_keepalive_interval_s(),
                    ),
                    daemon=True,
                    name="proxy-keepalive",
                )
                keepalive_thread.start()

            relayed = _relay_stream_body(
                stream,
                self.wfile,
                write_lock,
                keepalive_stop,
                request_id=request_id,
                peer_ip=peer_ip,
                path=target.path,
                t0=t0,
                on_progress=call.progress,  # #1609: SSE data events (or a buffered reply's bytes), a clean end
                sse=_is_event_stream_response(resp_headers),
                data_idle_s=_INFERENCE_PROXY_TIMEOUT_S,  # pings defeat httpx's read timeout; restore its intent
            )
            resp_body = relayed.body
            if not relayed.complete:
                # #1609 fold 4: no terminator was sent; closing makes the client's chunked decoder raise. The client
                # already has 200 headers, so record the forward as failed here.
                self.close_connection = True
                resp_code = 502

        except _http.HTTPError as e:
            # Typed HTTP failure from httpx (connection error, timeout, etc.)
            # — stream never opened, return a 502 with our error body.
            err_type = type(e).__name__
            logger.warning("Upstream error: %s: %s", err_type, e.fix_hint)
            resp_code = 502
            resp_body = json.dumps(
                {
                    "error": "Upstream connection failed — LLM server may be restarting",
                    "retry_after_s": 5,
                }
            ).encode()
            resp_headers = {}
        except Exception as e:
            # Anything else — log single line (no traceback for transient
            # connect errors during server respawn).
            err_type = type(e).__name__
            err_msg = str(e)
            if "Connection refused" in err_msg or "Connection reset" in err_msg:
                logger.warning("Upstream unavailable: %s (server may be restarting)", err_type)
            else:
                logger.warning("Upstream connection error: %s: %s", err_type, err_msg)
            resp_code = 502
            resp_body = json.dumps(
                {
                    "error": "Upstream connection failed — LLM server may be restarting",
                    "retry_after_s": 5,
                }
            ).encode()
            resp_headers = {}
        finally:
            # Stop the keepalive emitter on every exit path. Setting the
            # event is sufficient — the daemon thread is a no-op once
            # the flag flips. Join with a short timeout so a stuck
            # emitter (e.g., blocked in a slow ``flush``) can't pin the
            # proxy worker; daemon=True lets it die with the process if
            # the join times out.
            keepalive_stop.set()
            if keepalive_thread is not None:
                keepalive_thread.join(timeout=1.0)
            try:
                if stream is not None:
                    stream.close()
            finally:
                call.end(resp_code)

        # Error paths: stream never opened — send buffered 502 response.
        if stream is None:
            elapsed_ms = (time.time() - t0) * 1000
            gpu = _query_nvidia_smi()
            self.send_response(resp_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Maxim-Proxy-Ms", f"{elapsed_ms:.0f}")
            self.send_header("X-Maxim-Queue-Depth", f"{self._queue_depth()}")
            if gpu is not None:
                self.send_header("X-Maxim-GPU-Util", f"{gpu['utilization_pct']:.0f}")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        self._log_proxied_request(method, target, request_id, peer_ip, resp_code, resp_body, elapsed_ms, server_ms, gpu)

    def _log_proxied_request(
        self,
        method: str,
        target: _RequestTarget,
        request_id: str,
        peer_ip: str,
        resp_code: int,
        resp_body: bytes,
        elapsed_ms: float,
        server_ms: float | None,
        gpu: dict | None,
    ) -> None:
        """Record one forwarded request: its token counts, the request log, ``LaneMetrics`` and the structured line.

        Moved verbatim out of ``_proxy_request`` (#1609, touch-it-shrink-it), which calls it after every forward.
        """
        # Extract token counts from response body
        input_tokens = 0
        output_tokens = 0
        cached_tokens = 0
        model = ""
        try:
            if resp_code == 200 and resp_body:
                data = json.loads(resp_body)
                usage = data.get("usage", {}) or {}
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)
                # OpenAI-compatible servers expose cached portion under
                # usage.prompt_tokens_details.cached_tokens. Surface it
                # under the public-contract name (CC12) so JSONL
                # consumers don't have to peek into nested
                # OpenAI-specific shapes.
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or 0)
                model = data.get("model", "")
        except Exception:
            pass

        # Log the request
        log_entry = {
            "request_id": request_id,
            "peer_ip": peer_ip,
            "method": method,
            "path": target.path,
            "model": model,
            "status": resp_code,
            "latency_ms": round(elapsed_ms, 1),
            "server_ms": round(server_ms, 1) if server_ms is not None else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            # CC12: standard-name token telemetry on JSONL emissions.
            "cached_tokens": cached_tokens,
            "gpu": gpu,
            "timestamp": time.time(),
        }

        if self.request_log is not None:
            self.request_log.record(log_entry)

        # Phase 8: the forward was timed and counted by ``_UpstreamCall`` (#1609); add its tokens here.
        if self.lane_metrics is not None and "/chat/completions" in target.path:
            self.lane_metrics.add_tokens(input_tokens=input_tokens, output_tokens=output_tokens)

        # Structured log line
        parts = [
            f"req={request_id[:8]}" if request_id else "req=none",
            f"peer={peer_ip}",
            f"{method} {target.path}",
            f"status={resp_code}",
            f"latency={elapsed_ms:.0f}ms",
        ]
        if server_ms is not None:
            parts.append(f"server={server_ms:.0f}ms")
        if input_tokens or output_tokens:
            parts.append(f"tokens={input_tokens}+{output_tokens}")
        if gpu:
            parts.append(f"gpu={gpu['utilization_pct']:.0f}%")
            parts.append(f"vram={gpu['vram_used_gb']:.1f}/{gpu['vram_total_gb']:.0f}G")
        logger.info("proxy: %s", " ".join(parts))

    # ─── admin endpoints ──────────────────────────────────────────────

    def _handle_admin_update(self) -> None:
        """POST /v1/admin/update — update the leader via git or pip.

        Requires a bearer-authenticated proxy and the remote-admin opt-in (``_admin_refused``).
        Accepts JSON body::

            {"mode": "auto", "branch": "main", "dry_run": true,
             "force": false, "version": null}

        Mode resolution:
        - ``"auto"`` — detect install mode (git checkout → dev, else pip)
        - ``"pip"``  — force pip upgrade path
        - ``"dev"``  — force git pull path (409 if no ``.git`` dir)

        dry_run defaults to True (safe-by-default).
        """
        if self._admin_refused("update"):
            return

        body = self._parse_admin_update_body()
        if body is None:
            return  # error response already sent

        branch = body["branch"]
        dry_run = body["dry_run"]
        force = body["force"]
        mode = body["mode"]

        # ── Mode resolution ──────────────────────────────────────────────
        resolved_mode = mode if mode != "auto" else _detect_install_mode()

        repo_root = str(Path(__file__).resolve().parents[3])

        if resolved_mode == "dev" and not (Path(repo_root) / ".git").is_dir():
            self._send_json(
                409,
                {
                    "error": "No git repository found on leader.",
                    "fix": "Clone the repo to use --dev mode, or omit --dev to update via pip.",
                },
            )
            return

        logger.info(
            "admin/update: peer=%s mode=%s (resolved=%s) branch=%s dry_run=%s force=%s",
            self.client_address[0],
            mode,
            resolved_mode,
            branch,
            dry_run,
            force,
        )

        if resolved_mode == "pip":
            self._handle_pip_update(body)
            return

        # ── Dev (git) path — unchanged from pre-plan behavior ────────────
        # 1. Stash dirty tree if --force; bail with 409 otherwise
        stashed = self._stash_if_dirty(repo_root, force)
        if stashed is None:
            return  # error response already sent

        # 2. Fetch latest from origin
        if not self._fetch_branch(repo_root, branch):
            return  # error response already sent

        # 3. Compute pending commits + handle dry-run / up-to-date paths
        pending = self._list_pending_commits(repo_root, branch)
        if not pending:
            self._send_json(
                200,
                {
                    "status": "up_to_date",
                    "install_mode": "dev",
                    "message": f"Already up to date with origin/{branch}.",
                    "commits": [],
                },
            )
            return
        if dry_run:
            self._send_json(
                200,
                {
                    "status": "preview",
                    "install_mode": "dev",
                    "branch": branch,
                    "pending_commits": pending,
                    "message": f"{len(pending)} commit(s) pending. Send dry_run=false to apply.",
                },
            )
            return

        # 4. Apply git pull (with stash restore on failure)
        if not self._apply_git_pull(repo_root, branch, stashed):
            return  # error response already sent

        if stashed:
            subprocess.run(
                ["git", "stash", "pop"],
                capture_output=True,
                timeout=10,
                cwd=repo_root,
            )
            logger.info("admin/update: restored stashed changes")

        # 5. pip install + rollback on failure
        pip_output = self._run_pip_install(repo_root)
        if pip_output is None:
            return  # error response already sent (with rollback status)

        # 6. Record + reply success
        if self.request_log is not None:
            self.request_log.record(
                {
                    "type": "admin_update",
                    "peer_ip": self.client_address[0],
                    "branch": branch,
                    "commits_applied": pending,
                    "timestamp": time.time(),
                }
            )
        logger.info("admin/update: SUCCESS — %d commits applied from origin/%s", len(pending), branch)
        self._send_json(
            200,
            {
                "status": "updated",
                "install_mode": "dev",
                "branch": branch,
                "commits_applied": pending,
                "pip_output": pip_output,
                "message": f"Applied {len(pending)} commit(s). Restart maxim to load new code.",
            },
        )

    def _parse_admin_update_body(self) -> dict[str, Any] | None:
        """Parse the JSON body for ``/v1/admin/update``.

        Returns the full parsed dict (with validated/defaulted fields) or
        ``None`` if an error response has already been sent.

        Parsed fields::

            branch   (str)  — validated git branch name, default ``"main"``
            dry_run  (bool) — default ``True`` (safe-by-default)
            force    (bool) — default ``False``
            mode     (str)  — ``"auto"`` | ``"pip"`` | ``"dev"``, default ``"auto"``
            version  (str|None) — pinned PyPI version, default ``None``
        """
        raw = self._read_body(max_size=4096)
        body: dict[str, Any] = {}
        if raw:
            try:
                body = json.loads(raw)
            except Exception as e:
                logger.debug("admin/update: ignoring malformed JSON body: %s", e)

        raw_branch = body.get("branch", "main")
        try:
            branch = _validate_branch(raw_branch)
        except ValueError as e:
            self._send_json(400, {"error": f"Invalid branch: {e}"})
            return None

        # Mode validation
        mode = body.get("mode", "auto")
        if mode not in ("auto", "pip", "dev"):
            self._send_json(400, {"error": f"Invalid mode: {mode!r}. Must be auto, pip, or dev."})
            return None

        # Version validation (pip mode only)
        version = body.get("version") or None
        if version is not None:
            version = str(version).strip()
            if not _VERSION_RE.match(version):
                self._send_json(
                    400,
                    {
                        "error": f"Invalid version: {version!r}. Expected format: X.Y.Z or X.Y.Zsuffix.",
                    },
                )
                return None

        return {
            "branch": branch,
            "dry_run": bool(body.get("dry_run", True)),
            "force": bool(body.get("force", False)),
            "mode": mode,
            "version": version,
        }

    def _stash_if_dirty(self, repo_root: str, force: bool) -> bool | None:
        """Stash dirty working tree under ``--force``; bail with 409 otherwise.

        Returns ``True`` if a stash was created, ``False`` if the tree was
        clean, or ``None`` if a 4xx/5xx error response has already been sent.
        """
        try:
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=repo_root,
            )
        except Exception as e:
            logger.exception("git status failed: %s", e)
            self._send_json(500, {"error": "git status check failed"})
            return None

        if not status.stdout.strip():
            return False

        if not force:
            self._send_json(
                409,
                {
                    "error": "Working tree is dirty. Commit or stash changes first.",
                    "hint": "Use: maxim peer update --force (stashes and restores automatically)",
                    "dirty_files": status.stdout.strip().split("\n"),
                },
            )
            return None

        stash_result = subprocess.run(
            ["git", "stash", "--include-untracked"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=repo_root,
        )
        stashed = stash_result.returncode == 0 and bool(stash_result.stdout.strip())
        logger.info("admin/update: stashed dirty tree (stashed=%s)", stashed)
        return stashed

    def _fetch_branch(self, repo_root: str, branch: str) -> bool:
        """``git fetch origin <branch>``. Returns False after sending a 500."""
        try:
            subprocess.run(
                ["git", "fetch", "origin", branch],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=repo_root,
                check=True,
            )
            return True
        except Exception as e:
            logger.exception("git fetch failed: %s", e)
            self._send_json(500, {"error": "git fetch failed"})
            return False

    @staticmethod
    def _list_pending_commits(repo_root: str, branch: str) -> list[str]:
        """Return the list of ``HEAD..origin/<branch>`` commit lines (oneline)."""
        try:
            log_result = subprocess.run(
                ["git", "log", f"HEAD..origin/{branch}", "--oneline"],
                capture_output=True,
                text=True,
                timeout=10,
                cwd=repo_root,
            )
            return log_result.stdout.strip().split("\n") if log_result.stdout.strip() else []
        except Exception as e:
            logger.debug("git log HEAD..origin/%s failed: %s", branch, e)
            return []

    def _apply_git_pull(self, repo_root: str, branch: str, stashed: bool) -> bool:
        """``git pull --rebase``. Restores stash and sends 500 on failure."""
        try:
            subprocess.run(
                ["git", "-c", "pull.rebase=true", "pull", "origin", branch],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=repo_root,
                check=True,
            )
            return True
        except subprocess.CalledProcessError as e:
            if stashed:
                subprocess.run(
                    ["git", "stash", "pop"],
                    capture_output=True,
                    timeout=10,
                    cwd=repo_root,
                )
            self._send_json(
                500,
                {
                    "error": "git pull failed",
                    "stdout": _sanitize_git_output(e.stdout),
                    "stderr": _sanitize_git_output(e.stderr),
                },
            )
            return False

    def _run_pip_install(self, repo_root: str) -> str | None:
        """Run ``pip install -e .`` and roll back on failure.

        Returns the (truncated) pip stdout on success, or ``None`` if an
        error response has already been sent (with rollback status).
        """
        try:
            pip_result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-e", "."],
                capture_output=True,
                text=True,
                timeout=120,
                cwd=repo_root,
                env=child_env(),
            )
        except Exception as e:
            logger.exception("pip install failed: %s", e)
            self._send_json(500, {"error": "pip install failed"})
            return None

        pip_output = redact_urls(pip_result.stdout)[-500:] if pip_result.stdout else ""  # reduce, then cut (#1801)
        if pip_result.returncode == 0:
            return pip_output

        # Rollback: revert git + reinstall
        rollback = subprocess.run(
            ["git", "checkout", "HEAD~1"],
            capture_output=True,
            timeout=10,
            cwd=repo_root,
        )
        rollback_ok = rollback.returncode == 0
        reinstall = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-e", "."],
            capture_output=True,
            timeout=120,
            cwd=repo_root,
            env=child_env(),
        )
        reinstall_ok = reinstall.returncode == 0
        if not rollback_ok or not reinstall_ok:
            logger.error(
                "admin/update: ROLLBACK INCOMPLETE — git=%s pip=%s",
                "ok" if rollback_ok else "FAILED",
                "ok" if reinstall_ok else "FAILED",
            )
        rollback_status = "complete" if (rollback_ok and reinstall_ok) else "INCOMPLETE"
        self._send_json(
            500,
            {
                "error": f"pip install failed, rollback {rollback_status}",
                "pip_stderr": _sanitize_git_output(pip_result.stderr),
                "rollback_git": "ok" if rollback_ok else "failed",
                "rollback_pip": "ok" if reinstall_ok else "failed",
            },
        )
        return None

    # ── Pip update path (peer_update_pip_mode plan) ────────────────────────

    def _handle_pip_update(self, body: dict[str, Any]) -> None:
        """Orchestrate a PyPI-based update. Called from _handle_admin_update
        when resolved mode is ``"pip"``.
        """
        version = body.get("version")
        dry_run = body.get("dry_run", True)

        old_version = _get_current_version()
        extras = _detect_installed_extras()

        if dry_run:
            latest = _get_latest_pypi_version()
            if latest is not None and latest == old_version:
                self._send_json(
                    200,
                    {
                        "status": "up_to_date",
                        "install_mode": "pip",
                        "current_version": old_version,
                        "message": "Already at latest version.",
                    },
                )
            else:
                display_latest = latest or "?"
                self._send_json(
                    200,
                    {
                        "status": "preview",
                        "install_mode": "pip",
                        "current_version": old_version,
                        "latest_version": latest,
                        "extras_detected": extras,
                        # Synthetic entry so old clients that read pending_commits
                        # display something informative instead of "0 pending".
                        "pending_commits": [f"{old_version} \u2192 {display_latest}"],
                        "message": f"{old_version} \u2192 {display_latest} available. Send dry_run=false to apply.",
                    },
                )
            return

        pip_output = self._run_pip_upgrade(version, extras)
        if pip_output is None:
            return  # error response already sent

        new_version = _get_current_version()
        if new_version == old_version:
            self._send_json(
                200,
                {
                    "status": "up_to_date",
                    "install_mode": "pip",
                    "current_version": old_version,
                    "message": "Already at latest version.",
                },
            )
        else:
            if self.request_log is not None:
                self.request_log.record(
                    {
                        "type": "admin_update",
                        "install_mode": "pip",
                        "peer_ip": self.client_address[0],
                        "from_version": old_version,
                        "to_version": new_version,
                        "timestamp": time.time(),
                    }
                )
            logger.info(
                "admin/update(pip): SUCCESS — %s → %s, extras=%s",
                old_version,
                new_version,
                extras,
            )
            self._send_json(
                200,
                {
                    "status": "updated",
                    "install_mode": "pip",
                    "from_version": old_version,
                    "to_version": new_version,
                    "extras_preserved": extras,
                    "message": f"Updated {old_version} \u2192 {new_version}. Restart maxim to load new code.",
                },
            )

    def _run_pip_upgrade(self, version: str | None, extras: list[str]) -> str | None:
        """Run ``pip install --upgrade pymaxim[...]`` with rollback on failure.

        Returns the (truncated) pip stdout on success, or ``None`` if an
        error response has already been sent.
        """
        old_version = _get_current_version()

        # ── Pre-flight: disk space check ─────────────────────────────────
        has_heavy = bool({"llm-torch", "vision", "yolo"} & set(extras))
        min_gb = 6.0 if has_heavy else 1.0
        try:
            usage = shutil.disk_usage(sys.prefix)
            free_gb = usage.free / (1 << 30)
            if free_gb < min_gb:
                self._send_json(
                    507,
                    {
                        "error": f"Insufficient disk space: {free_gb:.1f} GB free, need ~{min_gb:.0f} GB.",
                        "fix": "Free space or remove unused models with: maxim --delete-model <name>",
                    },
                )
                return None
        except OSError:
            pass  # non-fatal — proceed without space check

        # ── Pre-flight: cache old version for network-independent rollback
        rollback_dir = Path(tempfile.mkdtemp(prefix="maxim-rollback-"))
        rollback_spec = f"pymaxim=={old_version}"
        if extras:
            rollback_spec += f"[{','.join(extras)}]"
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "download",
                    rollback_spec,
                    "-d",
                    str(rollback_dir),
                    "--index-url",
                    "https://pypi.org/simple/",
                ],
                capture_output=True,
                timeout=120,
                env=child_env(),
            )
        except Exception:
            logger.debug("admin/update(pip): rollback pre-cache failed (non-fatal)")

        # ── Upgrade ──────────────────────────────────────────────────────
        spec = "pymaxim"
        if extras:
            spec += f"[{','.join(extras)}]"
        if version:
            spec += f"=={version}"

        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--index-url",
            "https://pypi.org/simple/",
            spec,
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=child_env())
        except subprocess.TimeoutExpired:
            logger.error("admin/update(pip): pip upgrade timed out (600s)")
            self._send_json(
                500,
                {
                    "error": "pip upgrade timed out (600s). Environment may be inconsistent.",
                    "fix": "Check `pip show pymaxim` on the leader and restart if needed.",
                },
            )
            shutil.rmtree(rollback_dir, ignore_errors=True)
            return None
        except Exception as e:
            logger.exception("admin/update(pip): pip upgrade failed: %s", e)
            self._send_json(500, {"error": f"pip upgrade failed: {e}"})
            shutil.rmtree(rollback_dir, ignore_errors=True)
            return None

        pip_output = redact_urls(result.stdout)[-500:] if result.stdout else ""  # reduce, then cut (#1801)
        if result.returncode == 0:
            shutil.rmtree(rollback_dir, ignore_errors=True)
            return pip_output

        # ── Rollback from local cache (network-independent) ──────────────
        logger.warning("admin/update(pip): upgrade failed (rc=%d), rolling back to %s", result.returncode, old_version)
        try:
            rollback = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--find-links",
                    str(rollback_dir),
                    rollback_spec,
                ],
                capture_output=True,
                timeout=120,
                env=child_env(),
            )
            rollback_ok = rollback.returncode == 0
        except Exception:
            rollback_ok = False

        shutil.rmtree(rollback_dir, ignore_errors=True)
        rollback_status = "complete" if rollback_ok else "INCOMPLETE"
        if not rollback_ok:
            logger.error("admin/update(pip): ROLLBACK INCOMPLETE — old version %s", old_version)
        self._send_json(
            500,
            {
                "error": f"pip upgrade failed, rollback {rollback_status}",
                "stderr": redact_urls(result.stderr or "")[-500:],
            },
        )
        return None

    def _handle_admin_install(self) -> None:
        """POST /v1/admin/install — install packages on the leader.

        Requires a bearer-authenticated proxy and the remote-admin opt-in (``_admin_refused``).
        Accepts JSON body: {"extras": ["semantic", "llm-torch"], "packages": ["some-pkg"]}
        Extras are installed as pymaxim[extra], raw packages via pip install.
        """
        if self._admin_refused("install"):
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(content_length) if content_length else b"{}"
            params = json.loads(raw)
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON body: {e}"})
            return

        extras = params.get("extras", [])
        packages = params.get("packages", [])

        if not extras and not packages:
            self._send_json(400, {"error": "No extras or packages specified."})
            return

        # ── Input validation — allowlist-only to prevent command injection ──
        # Uses module-level _ALLOWED_EXTRAS (single source of truth).
        # Strict pattern: alphanumeric, hyphens, dots, underscores only.
        # Rejects shell metacharacters, paths, URLs, version specifiers.
        _SAFE_PKG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,100}$")

        for extra in extras:
            if extra not in _ALLOWED_EXTRAS:
                self._send_json(
                    400,
                    {"error": f"Unknown extra: {extra!r}. Allowed: {sorted(_ALLOWED_EXTRAS)}"},
                )
                return

        for pkg in packages:
            if not _SAFE_PKG_RE.match(pkg):
                self._send_json(
                    400,
                    {"error": f"Invalid package name: {pkg!r}. Only alphanumeric, hyphens, dots, underscores allowed."},
                )
                return

        # ── Build pip install commands ────────────────────────────────────
        # SECURITY: rebuild values from allowlist lookups — never pass the
        # original user strings to subprocess. This severs the dataflow
        # chain that static analyzers trace from request body to exec.
        repo_root = str(Path(__file__).resolve().parents[3])
        installed: list[str] = []
        pip_cmds: list[list[str]] = []

        # Rebuild extras from the allowlist (not from user input)
        safe_extras = [e for e in _ALLOWED_EXTRAS if e in extras]
        if safe_extras:
            extra_str = ",".join(safe_extras)
            spec = f".[{extra_str}]"
            pip_cmds.append([sys.executable, "-m", "pip", "install", spec])
            installed.extend(f"pymaxim[{e}]" for e in safe_extras)

        # Rebuild package names via regex match groups (severs taint chain)
        safe_packages: list[str] = []
        for pkg in packages:
            m = _SAFE_PKG_RE.match(pkg)
            if m:
                safe_packages.append(m.group(0))
        if safe_packages:
            pip_cmds.append([sys.executable, "-m", "pip", "install", *safe_packages])
            installed.extend(safe_packages)

        # Respond immediately — pip runs in a background thread to avoid
        # Cloudflare tunnel timeouts (524) on long-running installs.
        # Peer polls /v1/debug/install-status for completion.
        def _run_pip_background() -> None:
            for cmd in pip_cmds:
                try:
                    r = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=600,
                        cwd=repo_root,
                        env=child_env(),
                    )
                    # Served in a 2xx body at /v1/debug/install-status, which _send_json's error reduction misses:
                    # reduced here, before the cut (#1801 F3).
                    _install_status["pip_output"] += redact_urls(r.stdout or "")[-500:]
                    if r.returncode != 0:
                        _install_status["status"] = "error"
                        _install_status["error"] = redact_urls(r.stderr)[-500:] if r.stderr else "pip failed"
                        return
                except Exception as exc:
                    _install_status["status"] = "error"
                    _install_status["error"] = redact_urls(str(exc))
                    return
            _install_status["status"] = "ok"

        # Store status in the module-level dict so the debug endpoint can read it
        _install_status.update(
            {
                "status": "running",
                "installed": installed,
                "pip_output": "",
                "error": "",
                "started_by": self.client_address[0],
            }
        )

        logger.info("admin/install: %s from peer %s (async)", installed, self.client_address[0])
        t = threading.Thread(target=_run_pip_background, name="admin.install", daemon=True)
        t.start()

        self._send_json(
            202,
            {
                "status": "started",
                "installed": installed,
                "message": "Install started. Poll /v1/debug/install-status for progress.",
            },
        )

    def _handle_debug_deps(self) -> None:
        """GET /v1/debug/deps — show installed packages relevant to maxim."""
        # Check which optional extras are importable (uses shared map).
        extras: dict[str, bool] = {}
        for extra_name, import_name in _EXTRA_IMPORT_MAP.items():
            extras[extra_name] = _try_import(import_name)

        # Key packages with versions
        key_packages = [
            "numpy",
            "scipy",
            "pyyaml",
            "torch",
            "sentence-transformers",
            "anthropic",
            "openai",
            "open-clip-torch",
            "opencv-python",
            "pymaxim",
        ]
        packages: dict[str, str] = {}
        try:
            from importlib.metadata import version as pkg_version

            for pkg in key_packages:
                try:
                    packages[pkg] = pkg_version(pkg)
                except Exception:
                    pass
        except ImportError:
            pass

        self._send_json(200, {"extras": extras, "packages": packages})

    def _handle_admin_restart(self) -> None:
        """POST /v1/admin/restart — soft-restart the maxim process via os.execv.

        Replaces the current process image with a fresh Python invocation,
        reloading all code. Same PID, clean import cycle. Gated like
        update (``_admin_refused``): if you trust remote code pulls, you
        trust remote restarts.

        Accepts JSON body: {"delay_s": 1.5} (default 1.5s delay so the
        HTTP response reaches the peer before the process replaces itself).
        """
        if self._admin_refused("restart"):
            return

        # Parse optional delay from body
        raw = self._read_body(max_size=4096)
        body: dict[str, Any] = {}
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                pass

        delay_s = max(0.5, min(float(body.get("delay_s", 1.5)), 10.0))

        uptime = round(time.time() - self.start_time, 1)
        logger.info(
            "admin/restart: peer=%s delay=%.1fs uptime=%.1fs",
            self.client_address[0],
            delay_s,
            uptime,
        )

        # Send response BEFORE restarting — the peer needs to receive this
        self._send_json(
            200,
            {
                "status": "restarting",
                "message": f"Restart initiated (delay {delay_s}s). Process will reload.",
                "uptime_s": uptime,
            },
        )

        # Schedule the restart on a background thread so the response
        # is fully flushed before os.execve replaces the process image.
        def _do_restart() -> None:
            time.sleep(delay_s)
            # os.execve() does NOT fire atexit handlers: this process's own LLM servers are stopped first (#1344 PR 3a).
            _stop_own_servers_for_restart()
            logger.info("admin/restart: executing os.execve — goodbye")
            # Re-exec with the original command line
            # execve with child_env: an execv would hand the re-exec'd leader a .pth-rewritten PYTHONPATH with
            # site-packages first, so it could come back importing a stray site-packages maxim (#1593).
            from maxim.runtime.lane_backends import restart_environ

            os.execve(sys.executable, [sys.executable] + sys.argv, child_env(restart_environ()))

        t = threading.Thread(target=_do_restart, name="admin.restart", daemon=True)
        t.start()

    def _handle_admin_llm_swap(self) -> None:
        """POST /v1/admin/llm-swap — hot-swap the LLM model.

        Stops the current llama-cpp-server, resolves the new profile to a
        GGUF path, and starts a fresh server.  Does NOT restart the Maxim
        process — LeaderProxy stays alive throughout.

        Body: {"model": "qwen2.5-14b"}
        """
        if self._admin_refused("llm-swap"):
            return

        raw = self._read_body(max_size=4096)  # Admin body should be tiny
        body: dict[str, Any] = {}
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

        model = str(body.get("model", "")).strip()
        if not model:
            self._send_json(400, {"error": "Missing 'model' field in request body"})
            return

        logger.info("admin/llm-swap: peer=%s model=%s", self.client_address[0], model)

        try:
            code, payload = self._run_llm_swap(model)
        finally:
            # #1609: the cached list named the old model; a failed swap may have stopped it too. Cleared BEFORE any
            # response goes out, so a client that reads /v1/models after the swap answer never gets the old list.
            if self.models_cache is not None:
                self.models_cache.clear()
        self._send_json(code, payload)

    def _run_llm_swap(self, model: str) -> tuple[int, dict[str, Any]]:
        """Run the swap and map its outcome to the admin response ``(status, body)``; sends nothing itself."""
        from maxim.exceptions import LLMSwapRefused
        from maxim.runtime.lane_backends import swap_llm_server

        try:
            # #1609: the drain waits on this proxy's own in-flight count, every forwarded path (LaneMetrics' counts
            # chat completions only).
            return 200, swap_llm_server(model, logger=logger, in_flight=self.upstream_in_flight)
        except ValueError as e:
            return 400, {"error": str(e)}
        except FileNotFoundError as e:
            msg = redact_urls(str(e))  # reduce, then split (#1801)
            parts = msg.split("|", 1)
            # Sanitize — don't leak file paths in error responses
            safe_error = re.sub(r"/[\w./-]{5,}", "<path>", parts[0])
            resp: dict[str, Any] = {"error": safe_error}
            if len(parts) > 1:
                resp["hint"] = re.sub(r"/[\w./-]{5,}", "<path>", parts[1])
            return 404, resp
        except LLMSwapRefused as e:
            # A refusal the operator can act on (#1408; LLMSwapInProgress included): its message and fix_hint are
            # static, so both are safe to return.
            return 409, {"error": e.message, "hint": e.fix_hint}
        except RuntimeError as e:
            logger.error("LLM swap failed: %s", e)
            return 500, {"error": "LLM swap failed. Check server logs."}

    # ─── HTTP method dispatchers ──────────────────────────────────────

    def do_GET(self) -> None:  # noqa: N802
        # Debug endpoints need auth like everything else. A loopback peer is NOT
        # local: a cloudflared tunnel's ingress is http://localhost:<port>, so
        # every request from the internet arrives from 127.0.0.1 (2026-10-14:
        # the old localhost bypass served /v1/debug/logs to the internet).
        stripped = self._route_path()
        if self._is_debug_path(stripped):
            if self._check_auth():
                self._route_debug(stripped)
            return
        if stripped == "/v1/substrate" or stripped.startswith("/v1/substrate/"):
            self._handle_substrate_get(stripped)
            return
        if not self._check_auth():
            return
        if stripped == "/v1/models":
            self._handle_models()  # #1609: answered here, never queued behind a generation
            return
        self._proxy_request("GET")

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_auth():
            return
        # One canonical path for every route (``_parse_request_target``): the query, a trailing slash and any
        # escaped spelling resolve the same way here, in do_GET and in _proxy_request's checks.
        stripped = self._route_path()
        if stripped == "/v1/admin/update":
            self._handle_admin_update()
            return
        if stripped == "/v1/admin/restart":
            self._handle_admin_restart()
            return
        if stripped == "/v1/admin/llm-swap":
            self._handle_admin_llm_swap()
            return
        if stripped == "/v1/admin/install":
            self._handle_admin_install()
            return
        if not self._check_admission():
            return
        try:
            if stripped == "/v1/substrate/contribute":
                self._handle_substrate_contribute()
            else:
                self._proxy_request("POST")
        finally:
            self._release_concurrency()

    def do_HEAD(self) -> None:  # noqa: N802
        if not self._check_auth():
            return
        self._proxy_request("HEAD")

    def do_OPTIONS(self) -> None:  # noqa: N802
        """Handle CORS preflight."""
        self.send_response(204)
        cors_origin = os.environ.get("MAXIM_CORS_ORIGIN", "")
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Maxim-Request-Id")
            self.send_header("Access-Control-Max-Age", "86400")
        if not self._authenticated:
            self.send_header("Connection", "close")  # unauthenticated: the connection is not kept (handle_one_request)
        self.end_headers()

    # ─── helpers ──────────────────────────────────────────────────────

    def _send_json(self, code: int, body: dict, *, headers: dict[str, str] | None = None) -> None:
        if code >= 400:
            # #1801 (S2, G2, H5): every string leaf of an error body is URL-reduced (the 500 reply's ``"stderr"`` too,
            # not only ``"error"``), keeping a dict-shaped OpenAI error's structure and its int ``code``, which
            # ``maxim_peer_backend._context_overflow_counts`` parses; before ``json.dumps``, which sizes the body.
            body = url_scrubbed(body)
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if code >= 400:
            # An error can be sent before the request body was read (an auth or
            # admin refusal). On a kept-alive HTTP/1.1 connection the unread body
            # would be parsed as the next request line, so close it, as
            # http.server's own send_error does.
            self.send_header("Connection", "close")
            self.close_connection = True
        # Security headers
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        cors_origin = os.environ.get("MAXIM_CORS_ORIGIN", "")
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
        """Send a raw byte body (bundle download) with the same security headers as _send_json. An error body
        (``code >= 400``) is URL-reduced first (#1801), before ``Content-Length`` is computed."""
        if code >= 400:
            body = _reduced_error_body(body, content_type)
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cache-Control", "no-store")
        cors_origin = os.environ.get("MAXIM_CORS_ORIGIN", "")
        if cors_origin:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
        self.end_headers()
        self.wfile.write(body)

    # ─── substrate exchange (1.2 P2P Slice B) ─────────────────────────────

    def _handle_substrate_get(self, stripped_path: str) -> None:
        """Serve GET /v1/substrate/releases and /v1/substrate/bundle/<id>.

        Auth + admission are applied here (a bundle download is bandwidth worth
        rate-limiting). When no OasisStore is configured the routes 404, so an
        ordinary leader exposes nothing new.
        """
        if not self._check_auth():
            return
        if self.oasis_store is None:
            self._send_json(404, {"error": "substrate exchange not enabled on this server"})
            return
        if not self._check_admission():
            return
        try:
            from maxim.hivemind import oasis_endpoints as ep

            if stripped_path == "/v1/substrate/releases":
                resp = ep.handle_list_releases(self.oasis_store)
            elif stripped_path.startswith("/v1/substrate/bundle/"):
                release_id = stripped_path[len("/v1/substrate/bundle/") :]
                resp = ep.handle_get_bundle(self.oasis_store, release_id)
            else:
                resp = ep.EndpointResponse.json_response(404, {"error": "unknown substrate endpoint"})
            self._send_bytes(resp.status, resp.body, resp.content_type)
        finally:
            self._release_concurrency()

    def _handle_substrate_contribute(self) -> None:
        """Accept POST /v1/substrate/contribute into the experimental tier.

        Called with the concurrency slot already held (do_POST releases it).
        """
        if self.oasis_store is None:
            self._send_json(404, {"error": "substrate exchange not enabled on this server"})
            return
        body = self._read_body(max_size=self.SUBSTRATE_MAX_BUNDLE_BYTES)
        if body is None:
            # _read_body returns None for an oversize body (having already sent
            # 413) OR for an absent/empty/malformed Content-Length. Only the
            # latter needs a 400 — sending one after the 413 would double-respond.
            try:
                declared = int(self.headers.get("Content-Length", 0))
            except (ValueError, TypeError):
                declared = 0
            if declared <= self.SUBSTRATE_MAX_BUNDLE_BYTES:
                self._send_json(400, {"error": "empty contribution body"})
            return
        from maxim.hivemind import oasis_endpoints as ep

        resp = ep.handle_contribute(self.oasis_store, body, source=self.client_address[0])
        self._send_bytes(resp.status, resp.body, resp.content_type)


# ─── server lifecycle ─────────────────────────────────────────────────────


_leader_proxy_server: HTTPServer | None = None

# Server mode's LLM startup verdict (#1338), served on /v1/debug/ping as ``server_llm``: ``None`` until server mode
# reports, else {"ready": bool, "reason": str, "at": epoch seconds}. ``llm_ready`` stays the live upstream probe.
_server_llm_status: dict[str, Any] | None = None


def leader_proxy_running() -> bool:
    """True when this process runs the default-port LeaderProxy (the leader's remote recovery surface)."""
    return _leader_proxy_server is not None


def peers_have_no_model_server() -> bool:
    """True when no model server answers this process's LeaderProxy: the leader's own model may be ready in process
    while every peer request fails (#2071: a model no chat format fits starts no server)."""
    if _leader_proxy_server is None:
        return False
    # start_leader_proxy puts the address on the running server's own handler class, and the probe reads nothing else.
    handler: Any = _leader_proxy_server.RequestHandlerClass
    return not handler._probe_upstream_ready(handler)


def set_server_llm_status(*, ready: bool, reason: str) -> None:
    """Record server mode's LLM startup verdict for ``/v1/debug/ping`` (#1338: not-ready is reported, not hidden)."""
    global _server_llm_status
    _server_llm_status = {"ready": bool(ready), "reason": str(reason), "at": round(time.time(), 1)}


def server_llm_status() -> dict[str, Any] | None:
    """A copy of server mode's LLM startup verdict, or ``None`` when server mode has not reported one."""
    return dict(_server_llm_status) if _server_llm_status is not None else None


def start_leader_proxy(
    *,
    auth: ProxyAuth,
    bind_host: str,
    proxy_port: int | None = None,
    upstream_port: int | None = None,
    oasis_store: Any = None,
) -> HTTPServer | None:
    """Start the LeaderProxy in a daemon thread.

    ``auth`` and ``bind_host`` are required keyword-only with no default: the
    caller decides how the proxy authenticates and where it listens, and an
    old ``api_key=`` call is a ``TypeError`` (2026-10-14: ``api_key=None``
    used to mean "serve everyone"). A leader goes through
    :func:`start_leader_proxy_for_role`, which reads the key fail-closed.

    Returns the HTTPServer instance (for shutdown), or None when the port is
    in use. Idempotent on the default port: returns the server this process
    already started, and raises :class:`ProxyAuthError` if that server was
    started with different auth.

    ``oasis_store`` (an :class:`maxim.hivemind.store.OasisStore`) enables the
    ``/v1/substrate/*`` exchange endpoints (1.2 P2P Slice B). Default ``None``
    leaves them 404 — an ordinary leader exposes no substrate surface; only
    ``maxim oasis serve`` passes a store.
    """
    global _leader_proxy_server
    if proxy_port is None:
        proxy_port = int(
            os.environ.get(
                "MAXIM_LEADER_PROXY_PORT",
                str(DEFAULT_PROXY_PORT),
            )
        )
    # Idempotent guard for the default port (production). Tests use custom
    # ports and should always get fresh servers.
    if not isinstance(auth, ProxyAuth):
        raise TypeError(f"start_leader_proxy: auth must be a ProxyAuth, not {type(auth).__name__}")
    if _leader_proxy_server is not None and proxy_port == DEFAULT_PROXY_PORT:
        existing = getattr(_leader_proxy_server.RequestHandlerClass, "auth", None)
        if existing != auth:
            raise ProxyAuthError(
                "a LeaderProxy already runs in this process on the default port with different auth; "
                "refusing to hand it out as if it had the auth asked for"
            )
        return _leader_proxy_server
    if upstream_port is None:
        upstream_port = int(
            os.environ.get(
                "MAXIM_AUTO_SPAWN_PORT",
                str(DEFAULT_UPSTREAM_PORT),
            )
        )

    upstream_url = f"http://127.0.0.1:{upstream_port}"
    request_log = _RequestLog()

    # Install log buffer handler so /v1/debug/logs can serve log lines
    _ensure_log_buffer()

    # Phase 8: get the shared large tier metrics for proxy traffic recording
    infer_metrics = None
    try:
        from maxim.models.language.lane_metrics import get_metrics_registry

        infer_metrics = get_metrics_registry().get("large")
    except Exception:
        pass

    # Phase 7b: concurrency cap + per-peer rate limiter
    try:
        max_concurrent = int(os.environ.get("MAXIM_PROXY_MAX_CONCURRENT", "4"))
    except (ValueError, TypeError):
        logger.warning("Invalid MAXIM_PROXY_MAX_CONCURRENT value, using default 4")
        max_concurrent = 4
    semaphore = threading.Semaphore(max_concurrent) if max_concurrent > 0 else None

    peer_rate_limiter = None
    try:
        from maxim.runtime.rate_limiter import PeerRateLimiter

        peer_rate_limiter = PeerRateLimiter()
        if peer_rate_limiter.enabled:
            logger.info(
                "Per-peer rate limit: %s RPM",
                os.environ.get("MAXIM_PROXY_RATE_LIMIT_RPM", "0"),
            )
    except Exception as e:
        # Rate limiter init failed — proxy will run without per-peer rate
        # limiting even if MAXIM_PROXY_RATE_LIMIT_RPM is set. This is a
        # silent security gap if the operator configured a rate limit
        # expecting protection. Log at WARNING so it's immediately visible.
        logger.warning(
            "Failed to initialize per-peer rate limiter: %s — rate limiting disabled (check MAXIM_PROXY_RATE_LIMIT_RPM config)",
            e,
        )

    handler = type(
        "ProxyHandler",
        (_ProxyHandler,),
        {
            "auth": auth,
            "upstream_url": upstream_url,
            "request_log": request_log,
            "lane_metrics": infer_metrics,
            "upstream_in_flight_counter": UpstreamInFlight(),
            "models_cache": _UpstreamModelsCache(),
            "concurrency_semaphore": semaphore,
            "rate_limiter": peer_rate_limiter,
            "start_time": time.time(),
            "oasis_store": oasis_store,
        },
    )

    try:
        server = _LeaderProxyServer(
            (bind_host, proxy_port), handler, max_connections=_CONNECTION_HEADROOM + max(max_concurrent, 0)
        )
    except OSError as e:
        logger.warning("LeaderProxy port %d in use: %s", proxy_port, e)
        return None

    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
        name="leader-proxy",
    )
    thread.start()

    logger.info(
        "LeaderProxy listening on %s:%d → upstream %s (auth=%s, debug endpoints enabled)",
        bind_host,
        proxy_port,
        upstream_url,
        "on" if auth.is_bearer else "OFF (--insecure)",
    )
    if not auth.is_bearer:
        logger.warning(
            "LeaderProxy on %s:%d serves inference and debug routes WITHOUT auth (operator passed --insecure)",
            bind_host,
            proxy_port,
        )
    # Only record the singleton for the DEFAULT port — that is the only port the
    # idempotency guard above honors. Stashing a custom-port server (every test,
    # every `maxim oasis serve` on a non-default port) would make a later
    # default-port start return that unrelated server instead of binding fresh.
    if proxy_port == DEFAULT_PROXY_PORT:
        _leader_proxy_server = server
    return server


def start_leader_proxy_for_role(bind_host: str) -> HTTPServer | None:
    """Start the LeaderProxy for a process whose role is ``leader``. Fails closed.

    Reads the mesh key with :func:`maxim.tunnel.keys.require_leader_key`, so a
    leader with no usable key raises :class:`maxim.tunnel.keys.LeaderKeyError`
    before anything binds. The CLI turns that into an exit with the key path and
    the fix; the Python API lets it propagate.

    If the port is already taken, whatever holds it is probed WITHOUT the key
    (sending the key to an unknown listener would hand it to any local user who
    bound the port first). It must refuse an unauthenticated ``/v1/debug/ping``
    with 401, as an authenticated LeaderProxy does; that is the normal case for
    a second maxim process on a leader box (a notebook, a sub-sim), which then
    shares it (returns None, with a warning). Anything that answers without the
    key (an older maxim serving without auth, a foreign server) raises
    :class:`ProxyAuthError`.
    """
    from maxim.tunnel.keys import require_leader_key

    _warn_legacy_remote_update_env()
    key = require_leader_key()
    server = start_leader_proxy(auth=ProxyAuth.bearer(key), bind_host=bind_host)
    if server is not None:
        return server
    port = int(os.environ.get("MAXIM_LEADER_PROXY_PORT", str(DEFAULT_PROXY_PORT)))
    if _port_refuses_unauthenticated(port):
        logger.warning(
            "LeaderProxy port %d is held by a listener that demands auth (another maxim leader process?); "
            "this process will not serve its own proxy",
            port,
        )
        return None
    raise ProxyAuthError(
        f"port {port} is held by something that answers WITHOUT auth (an older maxim proxy?) or is not a "
        "LeaderProxy. Stop it, or set MAXIM_LEADER_PROXY_PORT."
    )


def _port_refuses_unauthenticated(port: int) -> bool:
    """True iff ``127.0.0.1:<port>/v1/debug/ping`` refuses a request that carries no key with 401."""
    from maxim.utils import http as _http

    try:
        _http.fetch_url(
            f"http://127.0.0.1:{port}/v1/debug/ping",
            method="GET",
            timeout=_http.TimeoutPolicy(connect_s=2.0, read_s=3.0, pool_s=4.0),
        )
    except _http.HTTPAuthError as e:
        return e.status == 401
    except _http.HTTPError as e:
        logger.warning("LeaderProxy port %d: unauthenticated ping failed (%s)", port, type(e).__name__)
        return False
    return False  # answered without the key


_LEGACY_REMOTE_UPDATE_ENV = "MAXIM_ALLOW_REMOTE_UPDATE"


def _warn_legacy_remote_update_env() -> None:
    """Say so when the legacy opt-in is set: it is ignored.

    Leaders before 2026-10-14 ``setdefault``-ed it to "1" themselves, and a
    remote restart (``os.execv``) carries the parent's env into the new
    process, so its presence says nothing about the operator's intent.
    """
    if os.environ.get(_LEGACY_REMOTE_UPDATE_ENV, "").strip():
        logger.warning(
            "%s is set and IGNORED (older leaders set it automatically). Remote admin is off unless "
            "`maxim config set proxy.allow_remote_update true` or MAXIM_PROXY_ALLOW_REMOTE_UPDATE=1.",
            _LEGACY_REMOTE_UPDATE_ENV,
        )


__all__ = [
    "DEFAULT_PROXY_PORT",
    "DEFAULT_UPSTREAM_PORT",
    "ProxyAuth",
    "ProxyAuthError",
    "start_leader_proxy",
    "start_leader_proxy_for_role",
]
