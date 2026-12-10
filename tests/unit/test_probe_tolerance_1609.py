"""#1609: health probes tolerate a llama-cpp-server spawned with ``--interrupt_requests False``.

With interruption off, a KEYED request to llama-cpp-server waits on its generation lock until the running stream
ends, while a KEYLESS one is refused with 401 at once (FastAPI runs ``authenticate`` before the lock). The fake
upstream below models exactly that. Against it, through a real ``start_leader_proxy``:

- the proxy's upstream readiness probe is keyless (401 = ready), so ``/v1/debug/ping`` never queues;
- the proxy answers ``GET /v1/models`` itself, from the list cached at its last good keyed read;
- the ping reports the proxy's in-flight count, and a peer's ``health_check`` returns ``busy`` WITHOUT sending its
  1-token readiness completion while that count is above 0; at 0 a readiness timeout stays ``inference_broken``;
- ``llm_ready: false`` from the ping is ``loading``, never ``ok``;
- every consumer of the two new outcomes handles them.

Each mechanism was proven by deleting it (see the PR notes).
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from maxim.models.language import maxim_peer_backend as mpb
from maxim.models.language.maxim_peer_backend import _MaximPeerBackend
from maxim.models.language.types import INFERENCE_BROKEN_BACKOFF_S
from maxim.peer.probe_classify import classify_probe_outcome
from maxim.runtime import leader_proxy as lp
from maxim.runtime.leader_proxy import ProxyAuth, start_leader_proxy
from maxim.runtime.llm_server import ProbeResult
from maxim.runtime.probe_cache import ttl_for_outcome
from maxim.utils import http as _http

KEY = "k" * 40
MODELS = {"object": "list", "data": [{"id": "/models/fake.gguf", "object": "model"}]}


class _FakeLlama:
    """A loopback stand-in for llama-cpp-server with interruption OFF.

    Every request is authenticated first: no key → 401 at once. A keyed request then takes the generation lock, so a
    keyed ``/v1/models`` or completion waits while a long completion (``max_tokens`` > 1) holds it, until
    ``release`` is set. ``unkeyed=True`` models a server started without a key (``oasis serve --insecure``): no auth
    step, so EVERY request takes the lock. ``wedged`` holds even a 1-token completion. A ``"stream": true``
    completion sends its 200 headers at once, BEFORE taking the lock (as llama_cpp 0.3.36's EventSourceResponse
    does), ``: ping`` comments every ``ping_s`` from then on (sse-starlette's pings), and one small SSE data event
    every ``drip_s`` once it holds the lock, until ``release``.
    """

    def __init__(self, *, unkeyed: bool = False, drip_s: float = 0.3) -> None:
        self.unkeyed = unkeyed
        self.wedged = False
        self.drip_s = drip_s
        self.ping_s = 0.1
        self.after_first: str | None = None  # "pings" | "drop" | "end_no_done" | "finish_no_done": after one data event
        self.models = dict(MODELS)
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.generating = threading.Event()
        self.down = False  # True: drop every connection unanswered (pooled keep-alive ones included)
        self.seen: list[tuple[str, str, bool]] = []  # (method, path, keyed)
        fake = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _reply(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self) -> None:
                if fake.down:
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                keyed = self.headers.get("Authorization") == f"Bearer {KEY}"
                fake.seen.append((self.command, self.path, keyed))
                if not keyed and not fake.unkeyed:
                    self._reply(401, {"detail": "Invalid API key"})
                    return
                body = json.loads(raw or b"{}") if self.command == "POST" else {}
                if body.get("stream"):
                    self._stream()
                    return
                with fake.lock:
                    if self.path == "/v1/models":
                        self._reply(200, fake.models)
                        return
                    if int(body.get("max_tokens") or 0) > 1 or fake.wedged:
                        fake.generating.set()
                        fake.release.wait(30)
                    self._reply(200, {"choices": [{"message": {"content": "."}}], "usage": {}})

            def _send_chunk(self, data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def _stream(self) -> None:
                # Like llama_cpp 0.3.36 + sse-starlette: the 200 headers go out BEFORE the generation lock is taken,
                # and ``: ping`` comments flow from then on, while the request waits on the lock and between events.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.flush()
                ping = b": ping - 2026-12-05 00:00:00\r\n\r\n"
                event = b'data: {"choices": [{"delta": {"content": "tok"}}]}\r\n\r\n'
                try:
                    while not fake.lock.acquire(timeout=fake.ping_s):
                        self._send_chunk(ping)
                    try:
                        fake.generating.set()
                        if fake.after_first is not None:
                            self._send_chunk(event)
                            if fake.after_first == "drop":  # the upstream dies mid-stream
                                self.close_connection = True
                                self.connection.shutdown(socket.SHUT_RDWR)
                                return
                            if fake.after_first == "end_no_done":  # a clean end with no [DONE]
                                self.wfile.write(b"0\r\n\r\n")
                                return
                            if fake.after_first == "finish_no_done":  # a finish_reason chunk, then no [DONE]
                                self._send_chunk(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\r\n\r\n')
                                self.wfile.write(b"0\r\n\r\n")
                                return
                            while not fake.release.wait(fake.ping_s):  # "pings": stalls, pinging
                                self._send_chunk(ping)
                            return
                        next_data = time.monotonic() + fake.drip_s
                        while not fake.release.wait(fake.ping_s):
                            if time.monotonic() >= next_data:
                                self._send_chunk(event)
                                next_data += fake.drip_s
                            else:
                                self._send_chunk(ping)
                        self._send_chunk(event)
                        self._send_chunk(b"data: [DONE]\r\n\r\n")  # llama's normal end
                        self.wfile.write(b"0\r\n\r\n")
                    finally:
                        fake.lock.release()
                except OSError:
                    return  # the proxy cut or dropped the stream

            do_GET = do_POST = _handle  # noqa: N815

            def log_message(self, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def keyed(self, path: str) -> list[tuple[str, str, bool]]:
        return [s for s in self.seen if s[1] == path and s[2]]

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_listening(port: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.02)


@pytest.fixture
def stack(monkeypatch, request):
    """A keyed proxy in front of a fake llama with interruption off (``indirect`` param ``"unkeyed"``: no key)."""
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "0")
    monkeypatch.setenv("MAXIM_PROXY_RATE_LIMIT_RPM", "0")
    llama = _FakeLlama(unkeyed=getattr(request, "param", None) == "unkeyed")
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=llama.port
    )
    assert server is not None
    _wait_listening(port)
    yield SimpleNamespace(port=port, llama=llama, server=server)
    llama.close()
    server.shutdown()
    server.server_close()


def _get(port: int, path: str, *, timeout: float = 5.0) -> tuple[int, dict, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {KEY}"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read() or b"{}"), dict(resp.getheaders())
    finally:
        conn.close()


def _released(read_count, *, within_s: float = 5.0) -> int:
    """The in-flight count once the handler has released it. The client sees a reply end when the proxy writes the
    last chunk, but the count drops later, in ``_proxy_request``'s ``finally`` (after the upstream stream closes), so
    a read right after the client's ``join`` can still see 1 (CI, run 47875560757). Waits up to ``within_s`` for 0;
    a count that never drops (a leak) still fails the caller's ``== 0`` at the deadline."""
    deadline = time.monotonic() + within_s
    count = read_count()
    while count != 0 and time.monotonic() < deadline:
        time.sleep(0.01)
        count = read_count()
    return count


def _ping_in_flight(port: int) -> int:
    return _get(port, "/v1/debug/ping")[1]["in_flight"]


def _start_generation(stack, *, stream: bool = False) -> threading.Thread:
    """A long completion through the proxy, held upstream until ``llama.release`` is set (``stream``: dripping)."""

    def _run() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", stack.port, timeout=30)
        try:
            payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
            if stream:
                payload["stream"] = True
            body = json.dumps(payload)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            )
            conn.getresponse().read()
        finally:
            conn.close()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert stack.llama.generating.wait(5), "the generation never reached the fake upstream"
    return t


def _health(stack, **kw):
    return _MaximPeerBackend.for_url(f"http://127.0.0.1:{stack.port}/v1", api_key=KEY, model="m").health_check(**kw)


# ── the proxy (leader side) ───────────────────────────────────────────────────


def test_upstream_readiness_probe_is_keyless_and_never_queues(stack):
    """``_probe_upstream_ready`` sends no key: a 401 is "ready", answered while a generation holds the lock."""
    t = _start_generation(stack)
    t0 = time.monotonic()
    status, ping, _ = _get(stack.port, "/v1/debug/ping")
    assert time.monotonic() - t0 < 2.0
    assert status == 200 and ping["llm_ready"] is True
    probes = [s for s in stack.llama.seen if s[1] == "/v1/models"]
    assert probes and not any(keyed for _, _, keyed in probes), "the upstream readiness probe carried the key"
    stack.llama.release.set()
    t.join(5)


def test_ping_reports_the_proxy_in_flight_count_and_it_returns_to_zero(stack):
    assert _get(stack.port, "/v1/debug/ping")[1]["in_flight"] == 0
    t = _start_generation(stack)
    assert _get(stack.port, "/v1/debug/ping")[1]["in_flight"] == 1
    stack.llama.release.set()
    t.join(5)
    assert _released(lambda: _ping_in_flight(stack.port)) == 0


def test_in_flight_does_not_leak_when_the_upstream_is_down(monkeypatch):
    """A refused upstream (the stream never opens) still leaves the count: a leak would read ``busy`` forever."""
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "0")
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=_free_port()
    )
    assert server is not None
    _wait_listening(port)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"max_tokens": 4}',
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        )
        assert conn.getresponse().status == 502
        conn.close()
        assert _released(lambda: _ping_in_flight(port)) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_models_is_served_from_the_cache_while_a_generation_runs(stack, monkeypatch):
    """Owner decision 4: the proxy answers ``/v1/models`` itself; no keyed upstream read while a request is in flight
    (a refresh is due here, so only the in-flight gate holds it back)."""
    monkeypatch.setattr(lp, "_MODELS_REFRESH_MIN_S", 0.0)
    status, body, _ = _get(stack.port, "/v1/models")
    assert status == 200 and body == MODELS
    keyed_before = len(stack.llama.keyed("/v1/models"))
    assert keyed_before == 1  # the idle read that filled the cache
    t = _start_generation(stack)
    t0 = time.monotonic()
    status, body, headers = _get(stack.port, "/v1/models")
    assert time.monotonic() - t0 < 2.0
    assert status == 200 and body == MODELS
    assert len(stack.llama.keyed("/v1/models")) == keyed_before, "a keyed /v1/models was sent into the queue"
    stack.llama.release.set()
    t.join(5)


def test_models_with_a_cold_cache_and_the_lock_held_is_a_typed_503_the_peer_reads_as_loading(stack):
    """Lock held by an UNCOUNTED caller (the leader's own direct call): in_flight is 0, the cache is cold, the one
    keyed read times out, this process runs no server of its own: 503 ``models_unread``, a peer's ``loading``."""
    with stack.llama.lock:
        assert _get(stack.port, "/v1/debug/ping")[1]["in_flight"] == 0
        status, body, _ = _get(stack.port, "/v1/models")
        assert status == 503 and body["type"] == "models_unread"
        assert _health(stack).outcome == "loading"
    assert stack.server.RequestHandlerClass.models_cache.get() is None


def test_models_with_a_cold_cache_names_its_own_served_model_when_it_runs_one(stack, monkeypatch):
    from maxim.runtime import llm_server

    own = SimpleNamespace(base_url=f"http://127.0.0.1:{stack.llama.port}/v1", model_path="/models/own.gguf")
    monkeypatch.setattr(llm_server, "active_spawner", lambda: own)
    with stack.llama.lock:
        status, body, _ = _get(stack.port, "/v1/models")
    assert status == 200 and body["data"][0]["id"] == "/models/own.gguf"
    assert stack.server.RequestHandlerClass.models_cache.get() is None  # not cached: the next free read is real


def test_models_reads_keyed_only_while_the_cache_is_empty(stack):
    assert _get(stack.port, "/v1/models")[0] == 200
    assert _get(stack.port, "/v1/models")[0] == 200
    assert len(stack.llama.keyed("/v1/models")) == 1


@pytest.mark.parametrize("stack", ["unkeyed"], indirect=True)
def test_an_unkeyed_upstream_mid_generation_reads_ready_and_keeps_the_cache(stack):
    """With no auth step even the keyless probe waits on the lock; a read timeout after connect is "up"."""
    assert _get(stack.port, "/v1/models")[0] == 200
    t = _start_generation(stack)
    status, ping, _ = _get(stack.port, "/v1/debug/ping")
    assert ping["llm_ready"] is True
    status, body, _ = _get(stack.port, "/v1/models")
    assert status == 200 and body == MODELS
    assert stack.server.RequestHandlerClass.models_cache.get() is not None
    stack.llama.release.set()
    t.join(5)


def test_models_when_the_upstream_is_down_is_502_and_clears_the_cache(stack):
    assert _get(stack.port, "/v1/models")[0] == 200
    handler = stack.server.RequestHandlerClass
    assert handler.models_cache.get() is not None
    stack.llama.down = True
    stack.llama.server.shutdown()
    stack.llama.server.server_close()
    status, body, _ = _get(stack.port, "/v1/models")
    assert status == 502
    assert handler.models_cache.get() is None


def test_queue_depth_header_carries_the_in_flight_count(stack):
    """The 429 body and X-Maxim-Queue-Depth read the one accessor (they read LaneMetrics, which was always 0)."""
    handler = stack.server.RequestHandlerClass
    h = handler.__new__(handler)
    t = _start_generation(stack)
    assert h._queue_depth() == h.upstream_in_flight() == 1
    stack.llama.release.set()
    t.join(5)
    assert _released(h._queue_depth) == 0
    assert lp._ProxyHandler.__new__(lp._ProxyHandler).upstream_in_flight() == 0  # built without a counter


# ── the composed path: a peer's health_check through the real proxy ───────────


def test_health_check_is_busy_and_sends_no_readiness_probe_while_a_generation_runs(stack):
    """The composed red gate: ``busy`` keeps the lane, and stage 2 is NOT sent into the queue (condition 2)."""
    assert _health(stack).outcome == "ok"  # idle: stage 2 sent and answered; fills the models cache
    stage2_before = len([s for s in stack.llama.seen if s[1] == "/v1/chat/completions"])
    t = _start_generation(stack)
    result = _health(stack)
    assert result.outcome == "busy", result
    assert "1 request(s) in flight" in result.detail
    assert result.is_reachable
    chats = [s for s in stack.llama.seen if s[1] == "/v1/chat/completions"]
    assert len(chats) == stage2_before + 1, "a readiness completion was sent while a request was in flight"
    stack.llama.release.set()
    t.join(5)
    assert _health(stack).outcome == "ok"


# ── the peer's readiness gate (unit) ──────────────────────────────────────────


class _Resp:
    def __init__(self, status: int, body: dict | None = None):
        self.status = status
        self.content = json.dumps(body).encode() if body is not None else b""


def _ping(**fields) -> _Resp:
    return _Resp(200, {"service": "LeaderProxy", **fields})


def _route(ping: _Resp | Exception, stage2: _Resp | Exception):
    """A fetch_url fake answering stage 1 with 200, the ping and stage 2 as given; records each URL."""
    calls: list[str] = []

    def _fetch(url, **kw):
        calls.append(url)
        if url.endswith("/debug/ping"):
            part = ping
        elif url.endswith("/chat/completions"):
            part = stage2
        else:
            part = _Resp(200, MODELS)
        if isinstance(part, Exception):
            raise part
        return part

    return _fetch, calls


def _peer_health(fetch):
    with patch.object(_http, "fetch_url", side_effect=fetch):
        return _MaximPeerBackend.for_url("http://127.0.0.1:8099/v1", api_key=KEY).health_check()


def test_busy_sends_no_stage2():
    fetch, calls = _route(_ping(llm_ready=True, in_flight=3, in_flight_idle_s=4.0), _Resp(200))
    r = _peer_health(fetch)
    assert r.outcome == "busy" and "3 request(s)" in r.detail
    assert not any(u.endswith("/chat/completions") for u in calls)


def test_zero_in_flight_and_a_stage2_timeout_stays_inference_broken():
    """Owner decision 3: with no in-flight evidence a timeout still drops a wedged leader."""
    fetch, _ = _route(_ping(llm_ready=True, in_flight=0), _http.HTTPTimeout("peer", fix_hint="slow"))
    r = _peer_health(fetch)
    assert r.outcome == "inference_broken"
    assert "no answer within" in r.detail


def test_a_stage2_timeout_is_not_handled_like_a_5xx():
    """The split ``except``: a timeout and a 500 are both inference_broken here, but by different branches."""
    t = _peer_health(_route(_ping(in_flight=0), _http.HTTPTimeout("peer", fix_hint="slow"))[0])
    s = _peer_health(_route(_ping(in_flight=0), _http.HTTPServerError("peer", status=500, fix_hint="boom"))[0])
    assert t.outcome == s.outcome == "inference_broken"
    assert "no answer within" in t.detail and "HTTPServerError" in s.detail
    assert t.latency_ms is None and s.latency_ms is not None


def test_llm_ready_false_is_loading_never_ok():
    fetch, calls = _route(_ping(llm_ready=False, in_flight=0), _Resp(200))
    r = _peer_health(fetch)
    assert r.outcome == "loading"
    assert not r.is_reachable
    assert not any(u.endswith("/chat/completions") for u in calls)


@pytest.mark.parametrize(
    "ping",
    [
        _http.HTTPClientError("peer", status=404, fix_hint="no route"),  # a bare llama-cpp-server
        _Resp(200, {"service": "llama"}),  # not the proxy
        _Resp(200, {"service": "LeaderProxy", "llm_ready": True}),  # an older leader: no in_flight
        _Resp(200, {"service": "LeaderProxy", "in_flight": True, "in_flight_idle_s": 1.0}),  # a bool is not a count
        _Resp(200, {"service": "LeaderProxy", "in_flight": -1, "in_flight_idle_s": 1.0}),
        _Resp(200, {"service": "LeaderProxy", "in_flight": 2, "in_flight_idle_s": True}),  # nor is a bool an age
        _Resp(200, {"service": "LeaderProxy", "in_flight": 2, "in_flight_idle_s": -1}),
        _Resp(200, {"service": "LeaderProxy", "in_flight": 2, "in_flight_idle_s": "1"}),
    ],
)
def test_no_ping_evidence_sends_stage2_as_before(ping):
    fetch, calls = _route(ping, _Resp(200))
    assert _peer_health(fetch).outcome == "ok"
    assert any(u.endswith("/chat/completions") for u in calls)


def test_stage2_disabled_never_reads_the_ping():
    fetch, calls = _route(_ping(in_flight=5), _Resp(200))
    with patch.object(_http, "fetch_url", side_effect=fetch):
        r = _MaximPeerBackend.for_url("http://127.0.0.1:8099/v1", api_key=KEY).health_check(enable_stage2=False)
    assert r.outcome == "ok"
    assert not any(u.endswith("/debug/ping") for u in calls)


# ── every consumer of busy / loading ──────────────────────────────────────────


def test_classifier_places_busy_and_loading_before_the_network_bucket():
    for outcome in ("busy", "loading"):
        c = classify_probe_outcome(outcome, "d", None, "http://x/v1")
        assert c.status == "warn"
        assert "unknown outcome" not in c.message and c.fix and "curl -v" not in c.fix


def test_probe_cache_ttl_for_busy_and_loading_is_the_short_window():
    assert ttl_for_outcome("busy") == ttl_for_outcome("loading") == INFERENCE_BROKEN_BACKOFF_S


def test_validate_remote_urls_keeps_a_busy_lane_and_drops_a_loading_one(monkeypatch, tmp_path):
    from maxim.runtime import lane_backends

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE", raising=False)

    @dataclasses.dataclass(frozen=True)
    class _Lane:
        remote_url: str | None
        remote_model: str | None = "m"
        remote_api_key: str | None = KEY

    cfg, other = _Lane("http://a/v1"), _Lane("http://b/v1")

    outcomes = {"http://a/v1": "busy", "http://b/v1": "loading"}

    def _hc(self, **kw):
        url = self._raw_base_url()
        return ProbeResult(url, outcomes[url], "d")

    # Each URL on the large lane, the one lane a consumer resolves: an unserved lane is never dialled (#1781).
    with patch.object(_MaximPeerBackend, "health_check", _hc):
        kept = lane_backends._validate_remote_urls({"large": cfg}, None)
        dropped = lane_backends._validate_remote_urls({"large": other}, None)
    assert kept["large"].remote_url == "http://a/v1"
    assert dropped["large"].remote_url is None


def test_roy_preflight_passes_busy_softly_and_fails_loading(monkeypatch):
    from maxim.simulation import roy_runner

    monkeypatch.setenv("MAXIM_LANE_LARGE_REMOTE_URL", "http://leader/v1")
    for outcome, passed in (("busy", True), ("loading", False)):
        with patch.object(_MaximPeerBackend, "health_check", lambda self, o=outcome, **kw: ProbeResult("u", o, "d")):
            ok, info = roy_runner._preflight_llm()
        assert ok is passed, (outcome, info)
        assert info["fix"] and "check `maxim peer logs` on the leader" != info["fix"]


def test_doctor_remote_probe_routes_busy_and_loading_through_the_classifier():
    from maxim.doctor import checks

    for outcome in ("busy", "loading"):
        with patch.object(_MaximPeerBackend, "health_check", lambda self, o=outcome, **kw: ProbeResult("u", o, "d")):
            res = checks.check_remote_reachability(url="http://leader/v1", api_key=KEY)
        expected = classify_probe_outcome(outcome, "d", None, "http://leader/v1")
        assert (res.status, res.message, res.fix) == (expected.status, expected.message, expected.fix)


def test_is_reachable_counts_busy_but_not_loading():
    assert ProbeResult("u", "busy", "d").is_reachable
    assert not ProbeResult("u", "loading", "d").is_reachable


def test_the_ping_primitive_reads_only_a_leader_proxy_reply():
    with patch.object(_http, "fetch_url", return_value=_ping(llm_ready=True, in_flight=2)):
        assert mpb._probe_leader_ping("http://h/v1", KEY, 1.0) == mpb._PingEvidence(True, 2)
    with patch.object(_http, "fetch_url", return_value=_Resp(200, {"in_flight": 2})):
        assert mpb._probe_leader_ping("http://h/v1", KEY, 1.0) == mpb._NO_PING_EVIDENCE


# ── fold round (2026-12-05) ────────────────────────────────────────────────────


def test_a_wedged_leader_is_dropped_on_the_second_probe_not_kept_busy(stack, monkeypatch):
    """Owner decision 2026-12-05: probe 1's abandoned readiness completion holds the in-flight count on a wedged
    upstream; probe 2 must still end ``inference_broken`` (the wedge bound, shortened here), sending no completion."""
    monkeypatch.setattr(mpb, "BUSY_MAX_PROGRESS_IDLE_S", 1.0)
    assert _health(stack).outcome == "ok"  # warm: fills the models cache
    stack.llama.wedged = True
    first = _health(stack)
    assert first.outcome == "inference_broken" and "no answer within" in first.detail
    chats = len([s for s in stack.llama.seen if s[1] == "/v1/chat/completions"])
    assert _get(stack.port, "/v1/debug/ping")[1]["in_flight"] == 1  # probe 1, abandoned, still upstream
    second = _health(stack)
    assert second.outcome == "inference_broken", second
    assert "no progress" in second.detail
    assert len([s for s in stack.llama.seen if s[1] == "/v1/chat/completions"]) == chats
    stack.llama.release.set()


def test_a_slow_but_progressing_stream_is_busy(stack, monkeypatch):
    monkeypatch.setattr(mpb, "BUSY_MAX_PROGRESS_IDLE_S", 1.0)
    assert _health(stack).outcome == "ok"
    t = _start_generation(stack, stream=True)
    time.sleep(2.0)  # longer than the bound: only the dripping bytes keep it fresh
    ping = _get(stack.port, "/v1/debug/ping")[1]
    assert ping["in_flight"] == 1 and ping["in_flight_idle_s"] <= 1.0
    assert _health(stack).outcome == "busy"
    stack.llama.release.set()
    t.join(5)
    assert _get(stack.port, "/v1/debug/ping")[1]["in_flight_idle_s"] is None


def test_a_start_behind_in_flight_work_is_not_progress_but_a_start_from_idle_is():
    counter = lp.UpstreamInFlight()
    counter._last_progress -= 500
    counter.enter()  # 0 -> 1: restarts the clock
    assert counter.idle_s() < 1
    counter._last_progress -= 500
    counter.enter()  # 1 -> 2: piled on, never progress
    assert counter.idle_s() >= 500
    counter.progress()
    assert counter.idle_s() < 1


def test_a_held_request_started_from_long_idle_reads_busy(stack):
    """Executor SF1: idle past the bound, then one held request: the start from idle restarts the clock."""
    counter = stack.server.RequestHandlerClass.upstream_in_flight_counter
    assert _health(stack).outcome == "ok"  # warms the models cache; leaves nothing in flight
    counter._last_progress -= 500
    t = _start_generation(stack)
    assert _health(stack).outcome == "busy"
    stack.llama.release.set()
    t.join(5)


def _start_stream_no_wait(stack) -> threading.Thread:
    """A streamed request through the proxy; the thread's ``errors`` lists how the client's read ended badly."""
    errors: list[BaseException] = []

    def _run() -> None:
        conn = http.client.HTTPConnection("127.0.0.1", stack.port, timeout=30)
        try:
            body = json.dumps({"model": "m", "messages": [], "max_tokens": 64, "stream": True})
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
            )
            conn.getresponse().read()
        except (OSError, http.client.HTTPException) as e:
            errors.append(e)
        finally:
            conn.close()

    t = threading.Thread(target=_run, daemon=True)
    t.errors = errors  # type: ignore[attr-defined]
    t.start()
    return t


def test_streamed_requests_piling_onto_a_wedge_do_not_keep_it_busy(stack, monkeypatch):
    """Wire D1: a stream's 200 headers precede llama's lock, so new streams arriving at a wedged upstream must not
    read as progress; the second probe still ends ``inference_broken``."""
    monkeypatch.setattr(mpb, "BUSY_MAX_PROGRESS_IDLE_S", 1.0)
    assert _health(stack).outcome == "ok"
    stack.llama.lock.acquire()  # a stuck generation the proxy does not count
    streams: list[threading.Thread] = []
    try:
        first = _health(stack)
        assert first.outcome == "inference_broken"
        streams = [_start_stream_no_wait(stack) for _ in range(2)]
        time.sleep(0.5)  # their 200 headers have arrived; no body ever will
        assert _get(stack.port, "/v1/debug/ping")[1]["in_flight"] == 3
        second = _health(stack)
        assert second.outcome == "inference_broken", second
        assert "no progress" in second.detail
    finally:
        stack.llama.release.set()
        stack.llama.lock.release()
    for t in streams:
        t.join(5)


def test_models_refreshes_when_idle_and_the_interval_passed(stack, monkeypatch):
    """Wire D2: a model swapped by another process shows after an idle refresh, so serving provenance's
    ``model_changed_during_run`` (cached vs fresh served id) can see it."""
    assert _get(stack.port, "/v1/models")[1]["data"][0]["id"] == "/models/fake.gguf"
    stack.llama.models = {"object": "list", "data": [{"id": "/models/other.gguf", "object": "model"}]}
    assert _get(stack.port, "/v1/models")[1]["data"][0]["id"] == "/models/fake.gguf"  # within the interval
    monkeypatch.setattr(lp, "_MODELS_REFRESH_MIN_S", 0.0)
    assert _get(stack.port, "/v1/models")[1]["data"][0]["id"] == "/models/other.gguf"


def test_a_failed_refresh_keeps_serving_the_cache(stack, monkeypatch):
    assert _get(stack.port, "/v1/models")[0] == 200
    monkeypatch.setattr(lp, "_MODELS_REFRESH_MIN_S", 0.0)
    with stack.llama.lock:  # an uncounted holder: in_flight 0, so the refresh is tried and times out
        status, body, _ = _get(stack.port, "/v1/models")
    assert status == 200 and body == MODELS


def test_a_read_racing_a_clear_does_not_store(stack, monkeypatch):
    """A swap (or an outage) that clears the cache while a read is in flight wins: the read must not store."""
    handler = stack.server.RequestHandlerClass
    orig = handler._read_upstream_models

    def _racing(self):
        out = orig(self)
        handler.models_cache.clear()  # the swap lands while the read was in flight
        return out

    monkeypatch.setattr(handler, "_read_upstream_models", _racing)
    assert _get(stack.port, "/v1/models")[0] == 200
    assert handler.models_cache.get() is None


def test_a_models_unread_503_with_progressing_work_is_busy(stack):
    """Executor NIT3: a cold cache behind a progressing stream: the typed 503 plus the ping read ``busy``."""
    t = _start_generation(stack, stream=True)
    time.sleep(0.5)
    assert _get(stack.port, "/v1/models")[1].get("type") == "models_unread"
    assert _health(stack).outcome == "busy"
    stack.llama.release.set()
    t.join(5)


@pytest.mark.parametrize(
    ("fields", "outcome", "stage2_sent"),
    [
        ({"in_flight": 3, "in_flight_idle_s": 500.0}, "inference_broken", False),  # wedged
        ({"in_flight": 3, "in_flight_idle_s": 120.0}, "busy", False),  # at the bound
        ({"in_flight": 3}, "ok", True),  # an older leader: no evidence
    ],
)
def test_the_wedge_rule_on_the_ping(fields, outcome, stage2_sent):
    fetch, calls = _route(_ping(llm_ready=True, **fields), _Resp(200))
    assert _peer_health(fetch).outcome == outcome
    assert any(u.endswith("/chat/completions") for u in calls) is stage2_sent


def test_the_ping_read_is_capped_at_three_seconds():
    seen = []

    def _ping_spy(url, api_key, timeout_s, *, strict=False):
        seen.append(timeout_s)
        return mpb._NO_PING_EVIDENCE

    fetch, _ = _route(_ping(), _Resp(200))
    with patch.object(_http, "fetch_url", side_effect=fetch), patch.object(mpb, "_probe_leader_ping", _ping_spy):
        _MaximPeerBackend.for_url("http://127.0.0.1:8099/v1", api_key=KEY).health_check(retry_timeout_s=8.0)
    assert seen == [3.0]


def test_stage1_reads_a_typed_models_unread_503_as_loading():
    err = _http.HTTPServerError("peer", status=503, fix_hint="x")
    err.response = _Resp(503, {"error": "e", "type": "models_unread"})
    with patch.object(_http, "fetch_url", side_effect=err):
        assert mpb._probe_once("http://h/v1", KEY, 1.0).outcome == "loading"
    plain = _http.HTTPServerError("peer", status=503, fix_hint="x")
    plain.response = _Resp(503, {"error": "e"})
    with patch.object(_http, "fetch_url", side_effect=plain):
        assert mpb._probe_once("http://h/v1", KEY, 1.0).outcome == "http_5xx"


def test_validate_remote_urls_reprobes_a_20_second_old_loading_entry(monkeypatch, tmp_path):
    from maxim.runtime import lane_backends, probe_cache

    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))
    from maxim.utils.paths import _reset_caches

    _reset_caches()
    monkeypatch.delenv("MAXIM_SKIP_REMOTE_PROBE", raising=False)
    monkeypatch.setenv("MAXIM_REMOTE_PROBE_CACHE_TTL_S", "600")  # the operator's window

    @dataclasses.dataclass(frozen=True)
    class _Lane:
        remote_url: str | None
        remote_model: str | None = "m"
        remote_api_key: str | None = KEY

    probe_cache.save_cache(
        {
            "http://a/v1": {"outcome": "loading", "detail": "d", "probed_at": time.time() - 20, "latency_ms": None},
            # ``ok`` keeps the operator's 600 s, not the table's 60 s (review fold 2)
            "http://b/v1": {"outcome": "ok", "detail": "d", "probed_at": time.time() - 100, "latency_ms": None},
        }
    )
    probed: list[str] = []

    def _hc(self, **kw):
        probed.append(self._raw_base_url())
        return ProbeResult(self._raw_base_url(), "ok", "d")

    # Each URL on the large lane, the one lane a consumer resolves: an unserved lane is never dialled (#1781), so
    # "b was not probed" would hold for that reason alone.
    with patch.object(_MaximPeerBackend, "health_check", _hc):
        lane_backends._validate_remote_urls({"large": _Lane("http://a/v1")}, None)
        lane_backends._validate_remote_urls({"large": _Lane("http://b/v1")}, None)
    assert probed == ["http://a/v1"]  # the 15 s loading window expired; ok's 600 s did not
    _reset_caches()


def test_the_swap_drain_waits_on_the_callable_it_is_given():
    from maxim.runtime import lane_backends

    counts = iter([2, 1, 0])
    calls = []

    def _in_flight() -> int:
        calls.append(1)
        return next(counts, 0)

    lane_backends._drain_in_flight_requests(deadline_s=5.0, in_flight=_in_flight)
    assert len(calls) == 3
    t0 = time.monotonic()
    lane_backends._drain_in_flight_requests(deadline_s=5.0, in_flight=None)  # no evidence: no wait
    assert time.monotonic() - t0 < 0.1


def test_the_admin_swap_drains_on_the_proxy_count_and_clears_the_cache_even_on_failure(stack, monkeypatch, tmp_path):
    """Driven through ``peer/admin_core.py::llm_swap_on_target``, the one owner of the swap's wire shape."""
    from maxim.peer import admin_core
    from maxim.runtime import lane_backends
    from maxim.utils.paths import _reset_caches

    monkeypatch.setenv("MAXIM_PROXY_ALLOW_REMOTE_UPDATE", "1")
    monkeypatch.setenv("MAXIM_DATA_HOME", str(tmp_path))  # llm_swap_on_target clears the probe cache entry
    _reset_caches()
    handler = stack.server.RequestHandlerClass
    assert _get(stack.port, "/v1/models")[0] == 200
    got = {}

    def _swap(model, logger=None, *, in_flight=None):
        got["in_flight"] = in_flight
        raise RuntimeError("boom")

    monkeypatch.setattr(lane_backends, "swap_llm_server", _swap)
    assert admin_core.llm_swap_on_target(f"http://127.0.0.1:{stack.port}/v1", KEY, "x") == 1  # the 500
    assert callable(got["in_flight"]) and got["in_flight"]() == 0
    assert handler.models_cache.get() is None
    _reset_caches()


@pytest.mark.parametrize(
    "outcome, code, body",
    [
        ({"status": "swapped"}, 200, {"status": "swapped"}),
        (ValueError("bad model"), 400, {"error": "bad model"}),
        (FileNotFoundError("missing"), 404, {"error": "missing"}),
        ("refused", 409, {"error": "no server of ours to swap"}),
        (RuntimeError("boom"), 500, {"error": "LLM swap failed. Check server logs."}),
        (KeyError("unmapped"), None, None),  # not mapped: nothing is sent, the error propagates, the cache is cleared
    ],
)
def test_the_swap_clears_the_models_cache_before_its_response_is_sent(monkeypatch, outcome, code, body):
    """The cache is already empty when the admin answer goes out, on every path: a client that reads /v1/models
    right after the swap answer must never be served the old model's list (the clear used to run after the send)."""
    from maxim.exceptions import LLMSwapRefused
    from maxim.runtime import lane_backends
    from maxim.runtime.leader_proxy import _ProxyHandler, _UpstreamModelsCache

    if outcome == "refused":
        outcome = LLMSwapRefused("no server of ours to swap")
    cache = _UpstreamModelsCache()
    cache.store(b'{"data": [{"id": "old-model"}]}', generation=cache.begin_read())
    h = object.__new__(_ProxyHandler)
    h.models_cache = cache
    h.client_address = ("127.0.0.1", 1)
    h.upstream_in_flight_counter = None
    h._admin_refused = lambda action: False
    h._read_body = lambda max_size=None: b'{"model": "new"}'
    sent: list[tuple[int, dict, bytes | None]] = []
    h._send_json = lambda status, payload, **kw: sent.append((status, payload, cache.get()))

    def _swap(model, logger=None, *, in_flight=None):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(lane_backends, "swap_llm_server", _swap)
    if code is None:
        with pytest.raises(KeyError):
            h._handle_admin_llm_swap()
        assert sent == [] and cache.get() is None
        return
    h._handle_admin_llm_swap()
    status, payload, cached = sent[0]
    assert len(sent) == 1 and status == code and cached is None
    assert payload["error"] == body["error"] if "error" in body else payload == body


def test_lane_metrics_count_a_proxied_completion_while_it_runs(stack):
    from maxim.models.language.lane_metrics import get_metrics_registry

    m = get_metrics_registry().get("large")
    base_in_flight, base_done = m.current_in_flight, m.jobs_completed
    t = _start_generation(stack)
    assert m.current_in_flight == base_in_flight + 1
    stack.llama.release.set()
    t.join(5)
    # The count drops in _proxy_request's finally, after the client has its reply (CI run 48108288921); end() records
    # the completion before it releases the count, so once the count is back the completion is counted too.
    assert _released(lambda: m.current_in_flight - base_in_flight) == 0
    assert m.jobs_completed == base_done + 1


def test_a_concurrency_429_carries_the_queue_depth_header(monkeypatch):
    monkeypatch.setenv("MAXIM_PROXY_CONTEXT_ADMISSION", "0")
    monkeypatch.setenv("MAXIM_PROXY_RATE_LIMIT_RPM", "0")
    monkeypatch.setenv("MAXIM_PROXY_MAX_CONCURRENT", "1")
    llama = _FakeLlama()
    port = _free_port()
    server = start_leader_proxy(
        auth=ProxyAuth.bearer(KEY), bind_host="127.0.0.1", proxy_port=port, upstream_port=llama.port
    )
    assert server is not None
    _wait_listening(port)
    st = SimpleNamespace(port=port, llama=llama, server=server)
    try:
        t = _start_generation(st)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=b'{"max_tokens": 4}',
            headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 429 and resp.getheader("X-Maxim-Queue-Depth") == "1"
        conn.close()
        llama.release.set()
        t.join(5)
    finally:
        llama.close()
        server.shutdown()
        server.server_close()


# ── fold round 3: SSE pings are not progress ───────────────────────────────────


def test_pings_on_a_wedged_stream_do_not_read_busy(stack, monkeypatch):
    """PINGMASK: a streamed request waiting on a wedged upstream receives only ``: ping`` comments; the probe must
    still read ``inference_broken`` once the bound passes."""
    monkeypatch.setattr(mpb, "BUSY_MAX_PROGRESS_IDLE_S", 1.0)
    assert _health(stack).outcome == "ok"
    stack.llama.lock.acquire()
    try:
        t = _start_stream_no_wait(stack)
        time.sleep(1.6)  # pings flow; no data event
        ping = _get(stack.port, "/v1/debug/ping")[1]
        assert ping["in_flight"] == 1 and ping["in_flight_idle_s"] > 1.0
        result = _health(stack)
        assert result.outcome == "inference_broken", result
        assert "no progress" in result.detail
    finally:
        stack.llama.release.set()
        stack.llama.lock.release()
    t.join(5)


def test_a_slow_stream_with_pings_interleaved_reads_busy(stack, monkeypatch):
    monkeypatch.setattr(mpb, "BUSY_MAX_PROGRESS_IDLE_S", 1.0)
    stack.llama.drip_s = 0.5
    assert _health(stack).outcome == "ok"
    t = _start_generation(stack, stream=True)
    time.sleep(2.0)
    assert _health(stack).outcome == "busy"
    stack.llama.release.set()
    t.join(5)


class _ChunkStream:
    def __init__(self, chunks, gap_s: float = 0.0, forever: bytes | None = None):
        self.chunks, self.gap_s, self.forever = chunks, gap_s, forever
        self.stopped = False

    def iter_bytes(self, chunk_size=None):
        yield from self.chunks
        while self.forever is not None:
            time.sleep(self.gap_s)
            yield self.forever


def _relay(stream, **kw):
    import io

    calls: list[int] = []
    body = lp._relay_stream_body(
        stream,
        io.BytesIO(),
        threading.Lock(),
        threading.Event(),
        request_id="r",
        peer_ip="p",
        path="/v1/chat/completions",
        t0=time.time(),
        on_progress=lambda: calls.append(1),
        sse=True,
        **kw,
    )
    return body.body, len(calls), body.complete


def test_a_data_field_split_across_chunks_still_counts():
    _, n, complete = _relay(_ChunkStream([b": ping - x\r\n\r\nda", b"ta: {}\r\n\r\n"]))
    assert n == 2 and complete  # the data event + the clean end
    _, n, _ = _relay(_ChunkStream([b": ping - x\r\n\r\n", b": ping - y\r\n\r\n"]))
    assert n == 1  # pings only: just the clean end
    detector = lp._SseDataDetector()
    assert detector.feed(b"d") is False and detector.feed(b"a") is False and detector.feed(b"ta") is True


def test_the_data_idle_cutoff_ends_a_ping_only_stream():
    t0 = time.monotonic()
    body, n, complete = _relay(_ChunkStream([], gap_s=0.05, forever=b": ping\r\n\r\n"), data_idle_s=0.3)
    assert time.monotonic() - t0 < 2.0
    assert n == 0 and not complete  # cut, not a clean end
    assert body.startswith(b": ping")


def test_the_proxy_cuts_a_ping_only_stream_and_releases_its_count(stack, monkeypatch):
    monkeypatch.setattr(lp, "_INFERENCE_PROXY_TIMEOUT_S", 1.0)
    stack.llama.lock.acquire()
    try:
        t = _start_stream_no_wait(stack)
        t.join(5)
        assert not t.is_alive(), "the ping-only stream was never cut"
        assert _released(lambda: _ping_in_flight(stack.port)) == 0
        # Fold 4: no chunked terminator, so the client's decoder sees a cut, never a normal end.
        assert any(isinstance(e, http.client.IncompleteRead) for e in t.errors), t.errors
    finally:
        stack.llama.lock.release()


# ── fold round 4: a cut or failed stream must not read as a normal reply ──────


def _peer_complete(url: str):
    return _MaximPeerBackend.for_url(url, api_key=KEY, model="m").complete_with_usage(
        system="s", user="u", max_tokens=64, temperature=0.0, stream=True
    )


def _failure_outcomes() -> list[str]:
    from maxim.utils.structured_logging import get_abstraction_buffer

    out = []
    for r in get_abstraction_buffer().get_by_event("peer_backend_failed", n=50):
        data = r.get("data") if isinstance(r.get("data"), dict) else r
        out.append(data.get("outcome"))
    return out


def test_a_normal_stream_with_done_still_succeeds_through_the_proxy(stack):
    stack.llama.drip_s = 0.1
    threading.Timer(0.5, stack.llama.release.set).start()
    reply = _peer_complete(f"http://127.0.0.1:{stack.port}/v1")
    assert reply.content.startswith("tok")


def test_a_cut_stream_raises_backend_down_at_the_peer_through_the_proxy(stack, monkeypatch):
    """One data event, then only pings past the (shortened) data-idle bound: the proxy cuts with no terminator, so
    the real peer backend raises instead of returning the partial "tok" as a reply."""
    from maxim.models.language.types import BackendDown

    monkeypatch.setattr(lp, "_INFERENCE_PROXY_TIMEOUT_S", 1.0)
    stack.llama.after_first = "pings"
    with pytest.raises(BackendDown):
        _peer_complete(f"http://127.0.0.1:{stack.port}/v1")
    assert _released(lambda: _ping_in_flight(stack.port)) == 0


def test_an_interrupted_stream_raises_backend_down_at_the_peer_through_the_proxy(stack):
    """The pre-existing ``chunk_err`` path: the upstream dies after one data event."""
    from maxim.models.language.types import BackendDown

    stack.llama.after_first = "drop"
    with pytest.raises(BackendDown):
        _peer_complete(f"http://127.0.0.1:{stack.port}/v1")


def test_a_stream_ending_cleanly_without_done_is_truncation_at_the_peer(monkeypatch):
    """Defence in depth (an older leader, or anything else that ends a stream cleanly but early): no [DONE] after a
    data event is ``stream_truncated``, distinct from ``empty_stream``. Straight at the fake llama, no proxy."""
    from maxim.models.language.types import BackendDown
    from maxim.utils.structured_logging import get_abstraction_buffer

    llama = _FakeLlama()
    llama.after_first = "end_no_done"
    get_abstraction_buffer().clear()
    try:
        with pytest.raises(BackendDown) as exc:
            _peer_complete(f"http://127.0.0.1:{llama.port}/v1")
        assert "without [DONE]" in exc.value.fix_hint
        assert "stream_truncated" in _failure_outcomes()
    finally:
        llama.close()


def test_a_stream_with_a_finish_reason_but_no_done_is_a_complete_reply():
    """A server that ends with a ``finish_reason`` chunk and no [DONE] (older native llama-server builds) finished
    its reply: the peer accepts it. A cut mid-generation carries no finish_reason, so truncation is still caught
    (the test above)."""
    llama = _FakeLlama()
    llama.after_first = "finish_no_done"
    try:
        resp = _peer_complete(f"http://127.0.0.1:{llama.port}/v1")
        assert resp.content.startswith("tok")
        assert resp.stop_reason == "stop"
    finally:
        llama.close()


def test_an_interrupted_stream_reaches_the_client_as_a_cut_not_a_normal_end(stack):
    """The proxy half of the ``chunk_err`` path, without the peer's own [DONE] check in the way."""
    stack.llama.after_first = "drop"
    t = _start_stream_no_wait(stack)
    t.join(5)
    assert any(isinstance(e, http.client.IncompleteRead) for e in t.errors), t.errors
    assert _released(lambda: _ping_in_flight(stack.port)) == 0
