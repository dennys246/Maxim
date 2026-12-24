#!/usr/bin/env python3
"""Recording proxy: an OpenAI-compatible pass-through that keeps every exchange (coding-agent line P0).

    python scripts/recording_proxy.py --upstream http://127.0.0.1:8080 --store DIR --role aut [--host 127.0.0.1] [--port 8099]
                                      [--read-timeout 900]

Point an ``openai_compatible`` profile's ``base_url`` at the proxy instead of the model server. Every POST's body is
forwarded byte for byte (headers are rebuilt from an allowlist, below) and its request and response are kept, one
JSON file per exchange, for the line's data audit (docs/plans/coding_agent_learning.md, PR #2020, §Front-gate
item 1). GET requests (``/v1/models``) pass through unrecorded; other methods get the stdlib's 501, uncounted.

**One proxy per role** (owner decisions 2026-12-21). Nothing on the wire says which role made a call, so the harness
runs one proxy per role it can separate and points only that role's calls at it. The roles (``RECORDABLE_ROLES``):

- ``aut`` and ``agent`` (``utils/call_identity.py::CallRole``): the agent's own cognition, ``aut`` inside a
  simulation and ``agent`` standalone. These are ``TRAINABLE_ROLES``, the only ones the P3 exporter may train on.
- ``world``: a shared world-side router (narrator, DM, NPC pool, world building). One proxy cannot tell those calls
  apart, so the label says so rather than guess. Recorded for the audit, never trained on.

The proxy is started with ``--role``, refuses anything else (``unattributed`` included), and stamps the role on every
record; the exporter takes the role from the record and refuses a record without one. The stamp says which proxy a
call reached, so it is only as true as the harness's wiring: the agent's provider entry points at the agent's proxy
and nothing else does. The proxy is reached by address, so every router the process builds from a provider entry,
profile or lane whose address is this proxy records into it. A trainable (``aut`` or ``agent``) proxy is therefore reachable from exactly one
place in the effective routing config, the agent's own: no other provider entry, profile or lane resolves to its
address. A shared address would stamp world text as trainable. Today only a standalone ``agent`` run can meet this:
``--aut-model`` builds the AUT's router on the same peer and lane addresses as the narrator's, so the harness refuses
an ``aut`` proxy until the AUT can name an address of its own (#2021; owner decision 2026-12-21). The harness
(P0's sweep runner, then P2's, with its guard test) asserts this before it starts the proxy. After the run it stops
its clients, reads the stats below once ``in_flight == 0``, stops the proxy, and writes one sidecar per proxy run
(``run-<proxy_run_id>.json``, which ``RECORD_FILE_RE`` does not match) that the exporter requires (M112(a), (f)). **One store per proxy:** a second proxy on a store already in use is
refused (an exclusive lock), so ``seq`` stays one run's order.

The store's contract:

- **One file per exchange**, ``<store>/<seq:08d>-<proxy_id>.json``, mode 0600 in a 0700 directory, written by
  ``atomic_write_json_at`` and stamped ``_format_version`` (file type ``recording_proxy_exchange``; read it back with
  ``load_exchange``). ``seq`` continues after the highest file already in the store, and every record names the
  proxy run that wrote it. A retry of the same call is a new exchange with the same ``request_id``.
- **Fields:** ``proxy_run_id``, ``role`` (the proxy's ``--role``), ``proxy_id``, ``request_id`` (the caller's ``X-Maxim-Request-Id``, or null),
  ``maxim_headers`` (the caller's allowlisted ``X-Maxim-*`` headers: an ``openai_compatible`` backend sends only
  the request id; ``_MaximPeerBackend`` also sends agent, session, lane and parent ids), ``received_at`` (epoch seconds),
  ``upstream``, ``method``, ``path``, ``request`` (``content_type``, ``body``, ``body_is_json``), ``stream``,
  ``response`` (``status`` plus ``body`` and ``body_is_json``, or ``assembled`` for a stream), ``stream_complete``
  (streams only), ``error`` (null, or the typed failure's name), ``latency_ms``, ``url_scrubbed`` (always true).
- **Kept as forwarded, except URLs.** Every URL in what is kept is reduced (``utils/net.py::url_scrubbed``, #1801),
  model text included, so the kept text can differ from what the model saw; ``url_scrubbed: true`` says so.
- **Secrets in bodies are kept.** ``Authorization`` is forwarded and never written, but a prompt or tool output
  that contains a key keeps it. The store is as sensitive as the session: never commit or upload it unredacted.
- **Never a log line.** Model text never goes to a logger (#1775); the log carries counts, ids and type names.
- **Nothing hides.** ``GET /__proxy__/stats`` reports the run's ``proxy_run_id`` and ``role`` (what a harness
  needs for its run sidecar, M112(f)) and the counters ``received``, ``in_flight``, ``recorded``,
  ``record_failures``, ``incomplete_streams`` and ``proxy_errors``. A harness waits for ``in_flight == 0``, then
  trusts a run only if ``recorded == received`` and the other three are 0. A plain reply is sent after its record is
  written. A stream's client can finish (the OpenAI SDK stops at ``data: [DONE]``) before the record is written,
  which is why the harness waits on ``in_flight``.

How each input could lie:

- *The upstream URL:* the endpoint is registered ``address_policy="private"`` with the strict check, so the proxy
  dials only a loopback or LAN address, never through an env proxy. The line serves local models only.
- *The request target:* only an origin-form path (one leading ``/``) is forwarded. An absolute URL or ``//host``
  form would let httpx replace the base URL and reach any LAN host and port, so it is refused with 400 (and a POST's
  refusal is recorded with ``error: bad_request_target``).
- *The upstream's response headers:* ``Content-Type``, ``Retry-After`` and the ``X-Maxim-*`` response headers a
  Maxim leader or ``llm_server`` sends (GPU, queue depth, timing, suggested peer) are returned; others are dropped.
- *The client:* the proxy has no auth of its own. It binds 127.0.0.1 by default; a harness that binds an internal
  network address must keep that network closed to everything but its containers.
- *The request body:* forwarded as received. It is kept parsed when it is strict JSON (no NaN or Infinity), else as
  text with ``body_is_json: false``. A POST without ``Content-Length`` is refused with 411, and one whose length is
  not a non-negative integer with 400; both are recorded.
- *A stream cut short upstream:* the client's chunked response ends without its terminating chunk, so the client
  sees an error instead of a short answer it would accept as complete; the record keeps what arrived, with
  ``stream_complete: false`` and the typed error, and ``incomplete_streams`` counts it.
- *The proxy itself failing mid-exchange:* the exchange is still recorded with ``error: proxy_<Type>`` and
  counted in ``proxy_errors``; the client gets a 502 if nothing of that response was sent yet.
- *Shutdown:* the proxy stops accepting, waits (bounded) for every in-flight exchange to be recorded, and only then
  closes the store; any exchange still in flight at the bound is logged with the final stats. A request that
  arrives afterwards on a connection a client kept alive is not recorded (``record_failures``) and is missing from
  the stats shutdown returned: a harness stops its clients before the proxy.
- *The store's filesystem:* the lock is ``flock`` on the store directory, so the store belongs on a local filesystem;
  where the lock cannot be taken (some network filesystems) the proxy refuses to start.
- *Reading the store back:* ``load_exchange`` refuses a file that is not a JSON object, carries another format
  version, or lacks ``role`` or ``proxy_run_id``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from maxim.models.language.mesh_trace import REQUEST_ID_HEADER
from maxim.utils import http
from maxim.utils.atomic_io import atomic_write_json_at
from maxim.utils.call_identity import CallRole
from maxim.utils.format_version import FORMAT_VERSION, check_format_version, with_format_version
from maxim.utils.net import url_scrubbed

log = logging.getLogger("recording_proxy")

FILE_TYPE = "recording_proxy_exchange"
STATS_PATH = "/__proxy__/stats"
# The roles a proxy records for (owner decisions 2026-12-21, module docstring): the agent's own cognition, in a sim and
# standalone, which the exporter may train on; and a shared world-side router (narrator, DM, NPC pool, world
# building), which it may not. An explicit list, so a new CallRole member becomes recordable only by an edit here.
TRAINABLE_ROLES = (CallRole.AUT.value, CallRole.AGENT.value)
WORLD_ROLE = "world"
RECORDABLE_ROLES = (*TRAINABLE_ROLES, WORLD_ROLE)
RECORD_FILE_RE = re.compile(r"^(\d{8})-[0-9a-f]{32}\.json$")
# The caller's X-Maxim-* request headers (as utils/http.py and the backends send them) that are forwarded and kept:
# identity and routing ids only, never a key. No role header exists, so a record cannot say which role called.
_MAXIM_HEADERS = tuple(
    h.lower()
    for h in (
        REQUEST_ID_HEADER,
        "X-Maxim-Agent-Id",
        "X-Maxim-Session-Id",
        "X-Maxim-Lane",
        "X-Maxim-Parent-Request-Id",
    )
)
# Request headers forwarded upstream. Everything else (Host, Content-Length, hop-by-hop headers) is rebuilt.
_FORWARDED_HEADERS = ("authorization", "content-type", "accept", *_MAXIM_HEADERS)
# Response headers copied back to the client besides Content-Type: the retry hint, and the X-Maxim-* headers a Maxim
# leader or llm_server sends, which mesh_trace, utils/http.py and _MaximPeerBackend read.
_RETRY_AFTER = "retry-after"
_RETURNED_MAXIM_HEADERS = tuple(
    h.lower()
    for h in (
        "X-Maxim-GPU-Util",
        "X-Maxim-GPU-VRAM",
        "X-Maxim-GPU-Temp",
        "X-Maxim-Queue-Depth",
        "X-Maxim-Server-Ms",
        "X-Maxim-Proxy-Ms",
        "X-Maxim-Suggested-Peer",
        "X-Maxim-Protocol-Version",
    )
)
_RETURNED_HEADERS = (_RETRY_AFTER, *_RETURNED_MAXIM_HEADERS)
_LOCK_NAME = ".recording_proxy.lock"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_SHUTDOWN_WAIT_S = 30.0


def _origin_form(path: str) -> bool:
    """Whether ``path`` is an origin-form request target that httpx can only join to the base URL."""
    return path.startswith("/") and not path.startswith("//")


def _caller_request_id(value: str | None) -> str | None:
    """The caller's ``X-Maxim-Request-Id`` when it is a plain id; anything else is not trusted into a log line."""
    return value if value and _SAFE_ID.match(value) else None


class RecordingStore:
    """Writes one versioned JSON file per exchange and counts every exchange from the moment it arrives."""

    def __init__(self, root: Path, *, role: str) -> None:
        if role not in RECORDABLE_ROLES:
            raise ValueError(f"recording_proxy: --role must be one of {RECORDABLE_ROLES}, not {role!r}")
        self.recorded_role = role
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        self._dir_fd: int | None = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            fcntl.flock(self._dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._seq = max(
                (int(m.group(1)) for f in os.listdir(self.root) if (m := RECORD_FILE_RE.match(f))), default=0
            )
        except BlockingIOError:
            os.close(self._dir_fd)
            raise RuntimeError(
                f"recording_proxy: store {root} is in use by another proxy (one store per proxy)"
            ) from None
        except OSError as e:  # a filesystem without flock on a directory (NFS), or an unreadable store
            os.close(self._dir_fd)
            raise RuntimeError(
                f"recording_proxy: cannot lock or read store {root} ({e!r}); it must be a readable local directory"
            ) from e
        self.run_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self.received = 0
        self.in_flight = 0
        self.recorded = 0
        self.record_failures = 0
        self.incomplete_streams = 0
        self.proxy_errors = 0

    def begin(self) -> None:
        with self._lock:
            self.received += 1
            self.in_flight += 1

    def finish(self, record: dict[str, Any]) -> None:
        """Write ``record`` and close the exchange, whatever happens to the write."""
        try:
            self._write(record)
        finally:
            with self._lock:
                self.in_flight -= 1

    def note(self, counter: str) -> None:
        with self._lock:
            setattr(self, counter, getattr(self, counter) + 1)

    def _write(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            seq = self._seq
        record["proxy_run_id"] = self.run_id
        record["role"] = self.recorded_role
        record["url_scrubbed"] = True
        name = f"{seq:08d}-{record['proxy_id']}.json"
        try:
            if self._dir_fd is None:
                raise OSError("recording_proxy: store closed")
            atomic_write_json_at(self._dir_fd, name, with_format_version(url_scrubbed(record)), mode=0o600)
        except (OSError, TypeError, ValueError) as e:
            self.note("record_failures")
            log.error(
                "recording_proxy: exchange %s NOT recorded (%s, errno=%s)",
                record["proxy_id"],
                type(e).__name__,
                getattr(e, "errno", None),
            )
            return
        self.note("recorded")

    def stats(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "proxy_run_id": self.run_id,
                "role": self.recorded_role,
                "received": self.received,
                "in_flight": self.in_flight,
                "recorded": self.recorded,
                "record_failures": self.record_failures,
                "incomplete_streams": self.incomplete_streams,
                "proxy_errors": self.proxy_errors,
            }

    def wait_idle(self, timeout_s: float) -> int:
        """Wait until no exchange is in flight, or ``timeout_s`` passes; the number still in flight."""
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                left = self.in_flight
            if left == 0 or time.monotonic() >= deadline:
                return left
            time.sleep(0.05)

    def close(self) -> None:
        """Release the store (and its lock). Idempotent: a second close never touches a reused fd number."""
        with self._lock:
            fd, self._dir_fd = self._dir_fd, None
        if fd is not None:
            os.close(fd)


def load_exchange(path: Path) -> dict[str, Any]:
    """One stored exchange (the store's one reader-side entry point). Refuses, with ``ValueError``, a file that is not
    a JSON object, carries another format version, or lacks the run and role stamps the exporter keys on."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"recording_proxy: {path} is not a JSON object")
    check_format_version(data, FILE_TYPE, log=log)
    if data.get("_format_version") != FORMAT_VERSION:
        raise ValueError(f"recording_proxy: {path} has format version {data.get('_format_version')!r}")
    for key in ("proxy_run_id", "role"):
        if not data.get(key):
            raise ValueError(f"recording_proxy: {path} has no {key}")
    return data


def assemble_stream(raw: bytes) -> dict[str, Any]:
    """The message an SSE completion stream carried: content, tool calls by index, finish reason, usage.

    Lines that are not ``data:`` events are ignored. A ``data:`` event that is not a JSON object, or whose tool-call
    index is not an integer, is counted in ``malformed_events``, never dropped silently."""
    content: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    model: str | None = None
    usage: Any = None
    events = malformed = 0
    done = False
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            done = True
            continue
        events += 1
        try:
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                raise ValueError("not an object")
            model = chunk.get("model") or model
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                text = delta.get("content") or choice.get("text")  # chat, or a text completion
                if text:
                    content.append(text)
                for call in delta.get("tool_calls") or []:
                    slot = tool_calls.setdefault(int(call["index"]), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = call.get("id") or slot["id"]
                    fn = call.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                finish_reason = choice.get("finish_reason") or finish_reason
        except (ValueError, TypeError, KeyError, AttributeError):
            malformed += 1
    return {
        "model": model,
        "content": "".join(content),
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "usage": usage,
        "events": events,
        "malformed_events": malformed,
        "saw_done": done,
    }


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name}")


def _parse_body(body: bytes) -> tuple[Any, bool]:
    """(parsed JSON, True) for strict JSON; else (the text, False)."""
    try:
        return json.loads(body, parse_constant=_reject_constant), True
    except (ValueError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace"), False


def _error_parts(e: http.HTTPError) -> tuple[int, bytes, dict[str, str]]:
    """The upstream's own status, body and headers when it answered; else 502 with the typed error's name."""
    if e.response is not None:
        return e.response.status, e.response.content, dict(e.response.headers)
    body = json.dumps({"error": {"type": type(e).__name__, "message": "recording_proxy: upstream unreachable"}})
    return 502, body.encode(), {"content-type": "application/json"}


class RecordingProxy:
    """The proxy's state: its upstream endpoint, its store, and the HTTP server that serves both."""

    def __init__(
        self,
        upstream: str,
        store: Path,
        *,
        role: str,
        host: str = "127.0.0.1",
        port: int = 0,
        read_timeout_s: float = 900.0,
    ) -> None:
        self.store = RecordingStore(store, role=role)
        self.upstream = upstream.rstrip("/")
        self.endpoint_name = f"recording_proxy_upstream_{uuid.uuid4().hex[:8]}"
        try:
            self._start(host, port, read_timeout_s)
        except BaseException:  # a bad upstream or a port in use: release the store's lock and the endpoint, re-raise
            try:
                http.unregister_endpoint(self.endpoint_name)
            finally:
                self.store.close()
            raise

    def _start(self, host: str, port: int, read_timeout_s: float) -> None:
        http.register_endpoint(
            http.HTTPEndpoint(
                name=self.endpoint_name,
                base_url=self.upstream,
                timeouts=http.TimeoutPolicy(connect_s=5.0, read_s=read_timeout_s, pool_s=60.0),
                address_policy="private",
                strict_address_check=True,
            )
        )
        self._state_lock = threading.Lock()
        self._serving = False
        self._closed = False
        self.server = ThreadingHTTPServer((host, port), _make_handler(self))
        self.server.daemon_threads = True

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.server.server_address[:2]
        return str(host), int(port)

    def serve_forever(self) -> None:
        with self._state_lock:
            if self._closed:  # shut down before the loop ever ran: its socket is already closed
                return
            self._serving = True
        self.server.serve_forever()

    def shutdown(self, wait_s: float = _SHUTDOWN_WAIT_S) -> dict[str, int | str]:
        """Stop accepting, wait (bounded) for in-flight exchanges to be recorded, then release the upstream and the
        store. Returns the final stats; exchanges still in flight at the bound are logged."""
        with self._state_lock:
            self._closed = True
            serving = self._serving
        if serving:  # BaseServer.shutdown waits for a serve_forever loop, forever if none ran
            self.server.shutdown()
        self.server.server_close()
        left = self.store.wait_idle(wait_s)
        if left:
            log.error("recording_proxy: %d exchange(s) still in flight at shutdown; not recorded", left)
        stats = self.store.stats()
        http.unregister_endpoint(self.endpoint_name)
        self.store.close()
        return stats


def _make_handler(proxy: RecordingProxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        _sent = False  # whether this request's response status line has gone out

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — the stdlib's name
            log.debug("recording_proxy: %s", self.command)  # never the path or the query

        def send_response(self, code: int, message: str | None = None) -> None:
            self._sent = True
            super().send_response(code, message)

        def _forward_headers(self) -> dict[str, str]:
            return {k: v for k, v in self.headers.items() if k.lower() in _FORWARDED_HEADERS}

        def _caller_scope(self) -> Any:
            """Bind the caller's request id for this request's upstream call, so the proxy's own http log line joins
            its record and the caller's trace (a fresh id when the caller sent none or an unusable one)."""
            rid = _caller_request_id(self.headers.get(REQUEST_ID_HEADER))
            return http.context_scope(http.new_request_context(request_id=rid))

        def _send_returned_headers(self, lowered: dict[str, str]) -> None:
            for name in _RETURNED_HEADERS:
                if name in lowered:
                    self.send_header(name, lowered[name])

        def _reply(self, status: int, body: bytes, headers: dict[str, str]) -> None:
            self.send_response(status)
            lowered = {k.lower(): v for k, v in headers.items()}
            self.send_header("Content-Type", lowered.get("content-type", "application/json"))
            self._send_returned_headers(lowered)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 — the stdlib's name
            self._sent = False
            if urlsplit(self.path).path == STATS_PATH:
                self._reply(200, json.dumps(proxy.store.stats()).encode(), {})
                return
            if not _origin_form(self.path):
                self._reply(400, b'{"error":{"message":"recording_proxy: origin-form path required"}}', {})
                return
            try:
                with self._caller_scope():
                    resp = http.request("GET", proxy.endpoint_name, self.path, headers=self._forward_headers())
                status, body, headers = resp.status, resp.content, dict(resp.headers)
            except http.HTTPError as e:
                status, body, headers = _error_parts(e)
            self._reply(status, body, headers)

        def do_POST(self) -> None:  # noqa: N802 — the stdlib's name
            self._sent = False  # one handler serves every request on a kept-alive connection
            proxy.store.begin()
            record: dict[str, Any] = {
                "proxy_id": uuid.uuid4().hex,
                "request_id": self.headers.get(REQUEST_ID_HEADER),
                "maxim_headers": {k.lower(): v for k, v in self.headers.items() if k.lower() in _MAXIM_HEADERS},
                "received_at": time.time(),
                "upstream": proxy.upstream,
                "method": "POST",
                "path": self.path,
                "stream": False,
                "error": None,
            }
            t0 = time.monotonic()
            reply: tuple[int, bytes, dict[str, str]] | None = None
            try:
                with self._caller_scope():
                    reply = self._exchange(record)
            except Exception as e:  # noqa: BLE001 — recorded, counted and logged below, never swallowed
                record["error"] = f"proxy_{type(e).__name__}"
                proxy.store.note("proxy_errors")
                log.warning(
                    "recording_proxy: exchange %s failed in the proxy (%s)", record["proxy_id"], type(e).__name__
                )
                if not self._sent:
                    body = json.dumps({"error": {"type": record["error"], "message": "recording_proxy: proxy error"}})
                    reply = (502, body.encode(), {"content-type": "application/json"})
                else:
                    self.close_connection = True
            finally:
                record["latency_ms"] = round((time.monotonic() - t0) * 1000, 1)
                proxy.store.finish(record)  # before a plain reply goes out
            if reply is not None:
                self._reply(*reply)

        def _exchange(self, record: dict[str, Any]) -> tuple[int, bytes, dict[str, str]] | None:
            length = self.headers.get("Content-Length")
            refusal = None
            if not _origin_form(self.path):
                refusal = (
                    "bad_request_target",
                    400,
                    b'{"error":{"message":"recording_proxy: origin-form path required"}}',
                )
            elif length is None:
                refusal = ("length_required", 411, b'{"error":{"message":"recording_proxy: Content-Length required"}}')
            elif not (length.strip().isascii() and length.strip().isdecimal()):
                refusal = ("bad_content_length", 400, b'{"error":{"message":"recording_proxy: bad Content-Length"}}')
            if refusal is not None:
                record["error"] = refusal[0]
                record["request"] = {"content_type": self.headers.get("Content-Type"), "body": None}
                self.close_connection = True
                return refusal[1], refusal[2], {}
            n = int(length)  # type: ignore[arg-type]  # checked above
            raw_body = self.rfile.read(n) if n else b""
            parsed, is_json = _parse_body(raw_body)
            record["request"] = {
                "content_type": self.headers.get("Content-Type"),
                "body": parsed,
                "body_is_json": is_json,
            }
            record["stream"] = bool(is_json and isinstance(parsed, dict) and parsed.get("stream"))
            if record["stream"]:
                return self._post_stream(raw_body, record)
            return self._post_plain(raw_body, record)

        def _post_plain(self, raw_body: bytes, record: dict[str, Any]) -> tuple[int, bytes, dict[str, str]]:
            try:
                resp = http.request(
                    "POST", proxy.endpoint_name, self.path, content=raw_body, headers=self._forward_headers()
                )
                status, body, headers = resp.status, resp.content, dict(resp.headers)
            except http.HTTPError as e:
                status, body, headers = _error_parts(e)
                record["error"] = type(e).__name__
            parsed, is_json = _parse_body(body)
            record["response"] = {"status": status, "body": parsed, "body_is_json": is_json}
            return status, body, headers

        def _post_stream(self, raw_body: bytes, record: dict[str, Any]) -> tuple[int, bytes, dict[str, str]] | None:
            """Relay the upstream's bytes as they arrive, chunked; None once relayed, or the reply to send when the
            upstream refused before streaming."""
            try:
                upstream = http.stream_post(
                    proxy.endpoint_name, self.path, content=raw_body, headers=self._forward_headers()
                )
            except http.HTTPError as e:
                status, body, headers = _error_parts(e)
                record["error"] = type(e).__name__
                parsed, is_json = _parse_body(body)
                record["response"] = {"status": status, "body": parsed, "body_is_json": is_json}
                record["stream_complete"] = False
                return status, body, headers
            received = bytearray()
            with upstream:
                upstream_headers = {k.lower(): v for k, v in upstream.headers.items()}
                self.send_response(upstream.status)
                self.send_header("Content-Type", upstream_headers.get("content-type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self._send_returned_headers(upstream_headers)
                self.end_headers()
                try:
                    for chunk in upstream.iter_bytes():
                        if not chunk:
                            continue
                        received.extend(chunk)
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                except http.HTTPError as e:
                    record["error"] = type(e).__name__
                except OSError as e:  # the client went away mid-stream (reset, broken pipe, abort, socket timeout)
                    record["error"] = f"client_{type(e).__name__}"
                if record["error"] is None:
                    try:
                        self.wfile.write(b"0\r\n\r\n")  # the terminating chunk: only a clean end sends it
                        self.wfile.flush()
                    except OSError as e:  # the client went away at the very end
                        record["error"] = f"client_{type(e).__name__}"
                if record["error"] is not None:
                    self.close_connection = True  # no terminator: the client sees a truncated stream, not an answer
            assembled = assemble_stream(bytes(received))
            record["response"] = {"status": upstream.status, "assembled": assembled}
            record["stream_complete"] = record["error"] is None and assembled["saw_done"]
            if not record["stream_complete"]:
                proxy.store.note("incomplete_streams")
                log.warning(
                    "recording_proxy: stream %s incomplete (%s)", record["proxy_id"], record["error"] or "no [DONE]"
                )
            return None

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--upstream", required=True, help="the model server's base URL (loopback or LAN)")
    ap.add_argument("--store", required=True, type=Path, help="directory for the exchange records")
    ap.add_argument(
        "--role",
        required=True,
        choices=RECORDABLE_ROLES,
        help="whose calls this proxy receives: aut or agent (the agent's own), or world (narrator, DM, NPC pool, world building)",
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument(
        "--read-timeout", type=float, default=900.0, help="seconds per upstream read (a long prefill waits this long)"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    proxy = RecordingProxy(
        args.upstream,
        args.store,
        role=args.role,
        host=args.host,
        port=args.port,
        read_timeout_s=args.read_timeout,
    )
    host, port = proxy.address
    log.info(
        "recording_proxy: listening on http://%s:%d for role %s -> %s, store %s",
        host,
        port,
        args.role,
        proxy.upstream,
        args.store,
    )
    try:
        proxy.serve_forever()
    except KeyboardInterrupt:
        log.info("recording_proxy: interrupted")
    finally:
        log.info("recording_proxy: stopped; %s", proxy.shutdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
