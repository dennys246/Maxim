"""#1902: a bounded stop returned on time, but an LLM call in flight kept the process alive (a robot killed at 20 s).

Two halves, each pinned on its own, then the composition:

- ``LLMWorker`` ran calls on a ``ThreadPoolExecutor``, whose workers interpreter exit joins (``_python_exit``), daemon
  or not. Calls now run on daemon threads (``turn.timeout.start_call_thread``), and ``stop()`` sets each in-flight
  call's cancel event at once.
- The abandoned call sat in ONE socket read of the leader's reply, which checks no cancel event. Under a bound cancel
  event, ``utils/http.py``'s ``_DeadlineStream`` now reads in slices and ends on the event; every endpoint client gets
  that stream (a leader behind an ``https://`` tunnel is policy ``"any"``, a plain client).
- A console request the server cancels at shutdown is answered 503, not uvicorn's bare 500.

The composition test is the shipped path in a subprocess: a real ``MaximHandle`` Talk turn against a slow fake leader,
``stop(deadline=)`` mid-reply, and the process must exit within the deadline plus a margin, the store saved.
"""

from __future__ import annotations

import asyncio
import contextvars
import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpcore
import pytest

import maxim
from maxim.utils import http as mhttp
from maxim.utils.cancellation import reset_cancel_event, set_cancel_event
from tests._child_env import isolation_env

_SRC = str(Path(maxim.__file__).resolve().parent.parent)


# ── the read half (utils/http.py) ─────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def silent_server() -> Iterator[tuple[int, threading.Event, threading.Event]]:
    """A raw TCP server that reads the request and never answers; (port, request seen, client closed)."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    seen, closed, stop = threading.Event(), threading.Event(), threading.Event()

    def _serve() -> None:
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            conn.settimeout(0.2)
            while not stop.is_set():
                try:
                    data = conn.recv(65536)
                except TimeoutError:
                    continue
                except OSError:
                    data = b""
                if not data:
                    closed.set()
                    break
                seen.set()
            conn.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    yield srv.getsockname()[1], seen, closed
    stop.set()
    t.join(2.0)
    srv.close()


def _register(name: str, port: int, read_s: float) -> None:
    mhttp.register_endpoint(
        mhttp.HTTPEndpoint(
            name=name,
            base_url=f"http://127.0.0.1:{port}",
            address_policy="any",  # the plain-client path: a tunnelled https:// leader's policy
            timeouts=mhttp.TimeoutPolicy(connect_s=2.0, read_s=read_s, pool_s=2.0),
        )
    )


def _drop(name: str) -> None:
    client = mhttp._registry._clients.pop(name, None)
    if client is not None:
        client.close()
    mhttp._registry._endpoints.pop(name, None)


def test_an_abandoned_call_ends_its_blocked_read_and_closes_the_connection(silent_server) -> None:
    port, seen, closed = silent_server
    name = "_t1902_cancel"
    _register(name, port, read_s=30.0)
    event = threading.Event()
    outcome: list[Any] = []
    token = set_cancel_event(event)
    try:
        ctx = contextvars.copy_context()  # as LLMWorker hands the call its cancel event
    finally:
        reset_cancel_event(token)

    def _call() -> None:
        try:
            mhttp.post(name, "/v1/chat/completions", json={"x": 1})
            outcome.append("returned")
        except mhttp.HTTPError as e:
            outcome.append(e)

    t = threading.Thread(target=ctx.run, args=(_call,), daemon=True)
    try:
        t.start()
        assert seen.wait(5.0), "the request never reached the server"
        time.sleep(0.3)  # the read is now blocked on the reply
        cancelled_at = time.monotonic()
        event.set()
        t.join(2.0)
        assert not t.is_alive(), "the read did not end on the cancel event: the call outlives its abandon"
        assert time.monotonic() - cancelled_at < 1.0
        assert isinstance(outcome[0], mhttp.HTTPTimeout)
        assert outcome[0].fix_hint == mhttp._CANCELLED_FIX_HINT, "a cancel must not read as a slow server"
        assert closed.wait(2.0), "the connection stayed open, so the leader never saw the client leave"
    finally:
        event.set()
        _drop(name)


def test_without_a_cancel_event_a_read_keeps_its_own_timeout(silent_server) -> None:
    port, seen, _closed = silent_server
    name = "_t1902_plain"
    _register(name, port, read_s=0.7)
    try:
        started = time.monotonic()
        with pytest.raises(mhttp.HTTPTimeout) as info:
            mhttp.post(name, "/x", json={})
        elapsed = time.monotonic() - started
        assert 0.6 <= elapsed < 3.0, elapsed
        assert info.value.fix_hint != mhttp._CANCELLED_FIX_HINT
    finally:
        _drop(name)


def test_a_bound_but_unset_cancel_event_keeps_the_reads_timeout() -> None:
    """Slicing never shortens or extends the caller's timeout, and never asks the socket for a zero timeout."""
    asked: list[float | None] = []

    def _read(timeout: float | None) -> bytes:
        asked.append(timeout)
        time.sleep(timeout or 0)
        raise httpcore.ReadTimeout("timed out")

    token = set_cancel_event(threading.Event())
    try:
        started = time.monotonic()
        with pytest.raises(httpcore.ReadTimeout) as info:
            mhttp._read_unless_cancelled(_read, 0.6)
        elapsed = time.monotonic() - started
    finally:
        reset_cancel_event(token)
    assert not isinstance(info.value, mhttp._CallCancelled)
    assert 0.55 <= elapsed < 1.0, elapsed
    assert all(t is not None and 0 < t <= mhttp._CANCEL_POLL_S for t in asked), asked
    assert len(asked) >= 3


def test_every_endpoint_client_carries_the_deadline_stream() -> None:
    """A plain (policy "any") client is where the robot's leader call ran; without the stream its read ignores the
    cancel event."""
    name = "_t1902_backend"
    mhttp.register_endpoint(mhttp.HTTPEndpoint(name=name, base_url="https://leader.example", address_policy="any"))
    try:
        client = mhttp._registry.get_client(name)
        assert isinstance(client._transport._pool._network_backend, mhttp._DeadlineBackend)  # noqa: SLF001
    finally:
        _drop(name)


class _ScriptedServer:
    """A raw TCP server: each connection that sends a request is counted and handed to ``reply(conn)``."""

    def __init__(self, reply: Any) -> None:
        self.requests = 0
        self.seen = threading.Event()
        self._reply = reply
        self._stop = threading.Event()
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                continue
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn: socket.socket) -> None:
        conn.settimeout(5.0)
        try:
            if not conn.recv(65536):
                return
            self.requests += 1
            self.seen.set()
            self._reply(conn, self._stop)
        except OSError:
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self._sock.close()


def _in_cancel_scope(fn: Any) -> tuple[threading.Thread, threading.Event, list[Any]]:
    event, outcome = threading.Event(), []
    token = set_cancel_event(event)
    try:
        ctx = contextvars.copy_context()
    finally:
        reset_cancel_event(token)

    def _run() -> None:
        try:
            outcome.append(("ok", fn()))
        except BaseException as e:  # noqa: BLE001 -- the outcome under test
            outcome.append(("raised", e))

    return threading.Thread(target=ctx.run, args=(_run,), daemon=True), event, outcome


def test_an_abandoned_sdk_call_never_resends_its_request() -> None:
    """Review W1: the OpenAI SDK retries a timeout. A cancelled read raised one, and every retry re-POSTed the prompt;
    an abandoned call now dials nothing and writes nothing, so the leader sees ONE request."""
    openai = pytest.importorskip("openai")
    server = _ScriptedServer(lambda conn, stop: stop.wait(10.0))
    http_client = mhttp.address_checked_client("private", timeout=30.0, base_url=None)
    assert http_client is not None
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.port}/v1", api_key="k", http_client=http_client)
    t, event, outcome = _in_cancel_scope(
        lambda: client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    )
    try:
        t.start()
        assert server.seen.wait(5.0)
        time.sleep(0.3)
        event.set()
        t.join(15.0)
        assert not t.is_alive()
        assert outcome and outcome[0][0] == "raised"
        time.sleep(0.3)
        assert server.requests == 1, f"the abandoned call reached the server {server.requests} times"
    finally:
        event.set()
        http_client.close()
        server.close()


def _sdk_transports(client: Any) -> list[Any]:
    return [t for t in (client._transport, *client._mounts.values()) if t is not None]  # noqa: SLF001


def _proxy_env(monkeypatch: pytest.MonkeyPatch, proxy_port: int) -> None:
    for var in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy_port}")
    monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy_port}")


def test_the_sdk_clients_carry_the_deadline_stream_on_every_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two OpenAI-SDK transports #1902 first missed: the strict "any" client (``_proxyless_client``) and the
    proxy mounts of a checked client (``_proxy_mounts``)."""
    strict_any = mhttp.address_checked_client("any", timeout=30.0, base_url=None, strict=True)
    plain_any = mhttp.address_checked_client("any", timeout=30.0, base_url=None)  # the default endpoint's
    _proxy_env(monkeypatch, 9)
    proxied = mhttp.address_checked_client("private", timeout=30.0, base_url=None)
    try:
        assert proxied._mounts, "no proxy mount was built: the test checks nothing"  # noqa: SLF001
        for client in (strict_any, plain_any, proxied):
            for transport in _sdk_transports(client):
                assert isinstance(transport._pool._network_backend, mhttp._DeadlineBackend)  # noqa: SLF001
    finally:
        for client in (strict_any, plain_any, proxied):
            client.close()


@pytest.mark.parametrize("route", ["strict-any", "plain-any", "env-proxy"])
def test_an_abandoned_sdk_call_ends_its_read_on_every_transport(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The behaviour, not just the wiring: an abandoned OpenAI-SDK call on either transport drops its blocked read
    within a slice. Before #1902's follow-up both read to the SDK's own timeout (30 s here)."""
    openai = pytest.importorskip("openai")
    server = _ScriptedServer(lambda conn, stop: stop.wait(10.0))
    if route in ("strict-any", "plain-any"):
        http_client = mhttp.address_checked_client("any", timeout=30.0, base_url=None, strict=route == "strict-any")
        base_url = f"http://127.0.0.1:{server.port}/v1"
    else:  # the server is the proxy: it receives the request for an upstream it never forwards to
        _proxy_env(monkeypatch, server.port)
        http_client = mhttp.address_checked_client("private", timeout=30.0, base_url=None)
        base_url = "http://upstream.test/v1"
    assert http_client is not None
    client = openai.OpenAI(base_url=base_url, api_key="k", http_client=http_client, max_retries=0)
    t, event, outcome = _in_cancel_scope(
        lambda: client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    )
    try:
        t.start()
        assert server.seen.wait(5.0), "the request never reached the server"
        time.sleep(0.3)  # the read is now blocked on the reply
        cancelled_at = time.monotonic()
        event.set()
        t.join(5.0)
        assert not t.is_alive(), f"{route}: the read did not end on the cancel event"
        assert time.monotonic() - cancelled_at < 1.5
        assert outcome and outcome[0][0] == "raised"
    finally:
        event.set()
        http_client.close()
        server.close()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_both_backends_hand_their_sdk_a_deadline_client_on_the_default_endpoint(provider, monkeypatch) -> None:
    """The default endpoint (no base_url) was the SDK's own client, which no cancel reaches (#1902 review): both
    backends now hand theirs a client carrying the deadline backend."""
    import types

    from maxim.models.language.config import LLMConfig

    seen: list[dict[str, Any]] = []

    class _FakeSDK:
        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)

    monkeypatch.setenv("TEST_PROVIDER_KEY", "k")
    entry = {"type": provider, "api_key_env": "TEST_PROVIDER_KEY"}
    if provider == "openai":
        from maxim.models.language import openai_backend as mod

        monkeypatch.setattr(mod, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(OpenAI=_FakeSDK))
        backend = mod._OpenAIBackend(LLMConfig(providers={"p": entry}), provider_key="p")
    else:
        from maxim.models.language import anthropic_backend as mod

        monkeypatch.setattr(
            mod, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(Anthropic=_FakeSDK)
        )
        backend = mod._AnthropicBackend(LLMConfig(providers={"p": entry}), provider_key="p")
    try:
        assert backend._ensure_client() is not None
        client = seen[0]["http_client"]
        for transport in _sdk_transports(client):
            assert isinstance(transport._pool._network_backend, mhttp._DeadlineBackend)  # noqa: SLF001
    finally:
        backend.unload()


@pytest.mark.parametrize(("policy", "strict"), [("any", False), ("any", True), ("private", False)])
def test_every_sdk_client_sets_the_sdk_tcp_keepalive(policy: str, strict: bool, monkeypatch) -> None:
    """Delta review: the Anthropic SDK's own client sets TCP keepalive, so an idle long call behind a NAT cutoff fails
    when the OS notices; the client we hand it instead must too. Read off the real connected socket."""
    import http.server

    for var in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(var, raising=False)

    class _Ok(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Ok)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = mhttp.address_checked_client(policy, timeout=5.0, base_url=None, strict=strict)
    try:
        client.get(f"http://127.0.0.1:{server.server_address[1]}/").read()
        connection = client._transport._pool.connections[0]._connection  # noqa: SLF001
        sock = connection._network_stream.get_extra_info("socket")  # noqa: SLF001
        for level, option, value in mhttp._sdk_keepalive_socket_options():
            got = sock.getsockopt(level, option)
            assert bool(got) if value is True else got == value, (level, option, got)
    finally:
        client.close()
        server.shutdown()
        server.server_close()


def test_the_anthropic_client_is_rebuilt_when_its_endpoint_policy_moves(monkeypatch) -> None:
    """Delta review: the Anthropic transport was built once, so a backend whose endpoint or address policy changed
    handed the SDK the new base_url over the old transport (an unchecked "any" client for a new private endpoint).
    It is rebuilt per (endpoint, policy); the old one is retired, never reused, and closed at unload."""
    import types

    from maxim.models.language import anthropic_backend as mod
    from maxim.models.language.config import LLMConfig

    monkeypatch.setattr(mod, "require_optional_dependency", lambda *a, **k: types.SimpleNamespace(Anthropic=object))
    monkeypatch.setattr("maxim.utils.net.validate_base_url", lambda url, *a, **k: url)
    monkeypatch.setenv("TEST_PROVIDER_KEY", "k")
    entry: dict[str, Any] = {"type": "anthropic", "api_key_env": "TEST_PROVIDER_KEY"}
    backend = mod._AnthropicBackend(LLMConfig(providers={"p": entry}), provider_key="p")
    try:
        first = backend._client_endpoint_kwargs()["http_client"]
        assert backend._client_endpoint_kwargs()["http_client"] is first  # unchanged policy: reused
        entry.update(base_url="http://10.0.0.5:8080", allow_local_endpoints=True)
        second = backend._client_endpoint_kwargs()["http_client"]
        assert second is not first
        assert isinstance(second._transport._pool._network_backend, mhttp._PrivateOnlyBackend)  # noqa: SLF001
        assert backend._retired_http_clients == [first]
    finally:
        backend.unload()
    assert first.is_closed and second.is_closed


def test_a_cancel_mid_stream_raises_a_typed_error() -> None:
    """Review W2: a read error while iterating a stream escaped as a raw httpx error (counted as a backend error
    outside the typed taxonomy); it is classified like every other failure."""

    def _one_line_then_silence(conn: socket.socket, stop: threading.Event) -> None:
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        line = b"data: {}\n\n"
        conn.sendall(b"%x\r\n%s\r\n" % (len(line), line))
        stop.wait(10.0)

    server = _ScriptedServer(_one_line_then_silence)
    name = "_t1902_stream"
    _register(name, server.port, read_s=30.0)
    first = threading.Event()

    def _iterate() -> None:
        with mhttp.stream_post(name, "/chat", json={}) as response:
            for _line in response.iter_lines():
                first.set()

    t, event, outcome = _in_cancel_scope(_iterate)
    try:
        t.start()
        assert first.wait(5.0), "no line arrived"
        event.set()
        t.join(2.0)
        assert not t.is_alive()
        kind, err = outcome[0]
        assert kind == "raised" and isinstance(err, mhttp.HTTPTimeout), repr(err)
        assert err.fix_hint == mhttp._CANCELLED_FIX_HINT
    finally:
        event.set()
        _drop(name)
        server.close()


def test_a_cancelled_call_never_falls_through_to_the_next_provider(caplog: pytest.LogCaptureFixture) -> None:
    """Review W3/SF1: a cancelled read now fails at once, so the dispatch loop went on to the next provider (a billed
    cloud call, a local model run) for a call nobody waits for. It stops, with no dispatch-exhausted WARN."""
    import dataclasses
    import logging
    from unittest.mock import patch

    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter

    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={
            "peer": {"type": "maxim_peer", "base_url": "http://127.0.0.1:1/v1", "model": "m"},
            "cloud": {"type": "maxim_peer", "base_url": "http://127.0.0.1:2/v1", "model": "m"},
        },
    )
    router = LLMRouter(cfg)
    event = threading.Event()
    tried: list[str] = []

    def fake_try_provider(*, provider_key: str, **_k: Any) -> tuple[str, None, str]:
        tried.append(provider_key)
        event.set()  # the caller abandons the call while the first provider's read is blocked
        return "", None, "failed"

    token = set_cancel_event(event)
    try:
        with caplog.at_level(logging.WARNING):
            with patch.object(router, "_try_provider", side_effect=fake_try_provider):
                with patch.object(router, "_candidate_providers", return_value=(["peer", "cloud"], "local_only", {})):
                    with router._inference_lock:
                        text, _usage = router._complete_text_locked("", "hi", temperature=0.0, max_tokens=1)
    finally:
        reset_cancel_event(token)
    assert tried == ["peer"], f"the abandoned call went on to {tried[1:]}"
    assert text == ""
    assert not [r for r in caplog.records if "dispatch_exhausted" in r.getMessage()]


def test_a_cancelled_call_on_its_only_provider_logs_no_dispatch_failure(caplog: pytest.LogCaptureFixture) -> None:
    """Delta review 1: with one provider (a peer-only setup) the cancel lands on the LAST attempt, after which the loop
    fell through to the dispatch-exhausted WARN for a call nobody waited on."""
    import dataclasses
    import logging
    from unittest.mock import patch

    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter

    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={"peer": {"type": "maxim_peer", "base_url": "http://127.0.0.1:1/v1", "model": "m"}},
    )
    router = LLMRouter(cfg)
    event = threading.Event()

    def fake_try_provider(*, provider_key: str, **_k: Any) -> tuple[str, None, str]:
        event.set()
        return "", None, "failed"

    token = set_cancel_event(event)
    try:
        with caplog.at_level(logging.WARNING):
            with patch.object(router, "_try_provider", side_effect=fake_try_provider):
                with patch.object(router, "_candidate_providers", return_value=(["peer"], "local_only", {})):
                    with router._inference_lock:
                        router._complete_text_locked("", "hi", temperature=0.0, max_tokens=1)
    finally:
        reset_cancel_event(token)
    assert not [r for r in caplog.records if "dispatch_exhausted" in r.getMessage()]


def test_an_openai_retry_backoff_wakes_when_the_call_is_abandoned() -> None:
    """Delta review 2: a gateway backoff (up to 20 s) slept out its time under the router's lock after the caller
    abandoned the call; it ends on the cancel."""
    from maxim.models.language.cancellation import wait_unless_abandoned as _wait_unless_abandoned

    event = threading.Event()
    token = set_cancel_event(event)
    try:
        threading.Timer(0.3, event.set).start()
        started = time.monotonic()
        assert _wait_unless_abandoned(20.0) is True
        assert time.monotonic() - started < 1.0
    finally:
        reset_cancel_event(token)
    started = time.monotonic()
    assert _wait_unless_abandoned(0.3) is False  # no cancel bound: the full backoff
    assert time.monotonic() - started >= 0.3


def test_a_call_abandoned_while_it_waited_for_the_lock_is_never_sent() -> None:
    """Executor review 2: calls no longer queue on a one-worker executor, so a call that timed out while another held
    ``_inference_lock`` reached the dispatch once the lock freed, a full provider call for nobody. It sends nothing."""
    import dataclasses
    from unittest.mock import patch

    from maxim.models.language.config import LLMConfig
    from maxim.models.language.router import LLMRouter

    cfg = dataclasses.replace(
        LLMConfig(),
        enabled=True,
        providers={"cloud": {"type": "maxim_peer", "base_url": "http://127.0.0.1:2/v1", "model": "m"}},
    )
    router = LLMRouter(cfg)
    tried: list[str] = []
    event = threading.Event()
    event.set()  # its caller's timeout fired while it waited for the lock
    token = set_cancel_event(event)
    try:
        with patch.object(
            router, "_try_provider", side_effect=lambda *, provider_key, **_k: tried.append(provider_key)
        ):
            with patch.object(router, "_candidate_providers", return_value=(["cloud"], "local_only", {})):
                with router._inference_lock:
                    text, _usage = router._complete_text_locked("", "hi", temperature=0.0, max_tokens=1)
    finally:
        reset_cancel_event(token)
    assert tried == [] and text == ""


# ── the worker half (agents/llm_worker.py) ──────────────────────────────────────────────────────────────────────────


class _BlockingLLM:
    """A backend that blocks until released and checks no cancel event (an in-process model)."""

    n_ctx = 4096

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.thread: threading.Thread | None = None

    def generate_json(self, *_a: Any, **_k: Any) -> dict[str, Any]:
        self.thread = threading.current_thread()
        self.entered.set()
        self.release.wait(30.0)
        return {"action": "noop"}


def test_a_call_runs_on_a_daemon_thread_interpreter_exit_does_not_join() -> None:
    import concurrent.futures.thread as cft

    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole

    llm = _BlockingLLM()
    worker = LLMWorker(llm=llm, role=CallRole.AGENT)
    worker.start()
    try:
        t = threading.Thread(target=worker._call_llm_with_timeout, args=("p", 0.0, 8), daemon=True)
        t.start()
        assert llm.entered.wait(5.0)
        assert llm.thread is not None and llm.thread.daemon
        assert llm.thread not in cft._threads_queues, "an executor worker: interpreter exit joins it (#1902)"
    finally:
        worker.stop()
        llm.release.set()


def test_stop_sets_the_in_flight_calls_cancel_event_at_once() -> None:
    from maxim.agents.llm_worker import LLMWorker
    from maxim.utils.call_identity import CallRole
    from maxim.utils.cancellation import current_cancel_event

    seen: list[threading.Event | None] = []

    class _Seeing(_BlockingLLM):
        def generate_json(self, *a: Any, **k: Any) -> dict[str, Any]:
            seen.append(current_cancel_event())
            return super().generate_json(*a, **k)

    class _ExternalPool:  # not owned, so stop() returns at once and only it can have set the event
        def start(self) -> None:
            pass

    class _UnseenByThePoll(threading.Event):  # the waiter's 0.5 s poll never sees the stop: only stop() can cancel
        def is_set(self) -> bool:
            return False

    llm = _Seeing()
    worker = LLMWorker(llm=llm, role=CallRole.AGENT, pool=_ExternalPool())  # type: ignore[arg-type]
    worker._stop_event = _UnseenByThePoll()
    worker.start()
    waiter = threading.Thread(target=worker._call_llm_with_timeout, args=("p", 0.0, 8), daemon=True)
    try:
        waiter.start()
        assert llm.entered.wait(5.0)
        event = seen[0]
        assert event is not None and not event.is_set()
        worker.stop()
        assert event.is_set(), "stop() left the in-flight call to its waiter's next poll"
        assert worker._call_llm_with_timeout("p", 0.0, 8) is None, "a stopped worker ran a new call"
    finally:
        llm.release.set()
        waiter.join(2.0)


_IGNORING_CHILD = """
import sys, threading, time
from maxim.agents.llm_worker import LLMWorker
from maxim.utils.call_identity import CallRole

entered = threading.Event()

class Ignoring:
    n_ctx = 4096
    def generate_json(self, *a, **k):
        entered.set()
        time.sleep(60)  # never checks a cancel event

worker = LLMWorker(llm=Ignoring(), role=CallRole.AGENT)
worker.start()
threading.Thread(target=worker._call_llm_with_timeout, args=("p", 0.0, 8), daemon=True).start()
assert entered.wait(10)
worker.stop()
print("STOPPED", flush=True)
"""


def test_a_call_that_ignores_its_cancel_never_holds_interpreter_exit(tmp_path: Path) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-c", _IGNORING_CHILD],
        env=_child_env(tmp_path),
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out = _read_until(proc, "STOPPED", 60.0)
        stopped_at = time.monotonic()
        rc = proc.wait(timeout=10.0)
        assert time.monotonic() - stopped_at < 3.0, "interpreter exit waited on the abandoned call"
        assert rc == 0, out
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(5.0)


# ── the console half (console/server.py) ────────────────────────────────────────────────────────────────────────────


def _asgi_call(app: Any) -> tuple[list[dict[str, Any]], BaseException | None]:
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/api/run", "headers": []}

    async def _main() -> BaseException | None:
        try:
            await app(scope, receive, send)
        except BaseException as e:  # noqa: BLE001 -- the outcome under test
            return e
        return None

    return sent, asyncio.run(_main())


def test_a_request_cancelled_before_it_responded_is_answered_503() -> None:
    pytest.importorskip("fastapi")
    from maxim.console.server import _ShutdownMiddleware

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        raise asyncio.CancelledError()

    sent, raised = _asgi_call(_ShutdownMiddleware(inner))
    assert raised is None
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 503
    assert b"shutting down" in sent[1]["body"]


def test_build_app_installs_the_shutdown_answer_outermost() -> None:
    """Executor review 4: the unit tests call the middleware directly; this pins that the app actually has it."""
    pytest.importorskip("fastapi")
    from maxim.console.server import _GuardMiddleware, _ShutdownMiddleware, build_app

    classes = [m.cls for m in build_app(None, auth_token="mxc_" + "t" * 43).user_middleware]
    assert classes[0] is _ShutdownMiddleware, classes  # Starlette's first user middleware is the outermost
    assert _GuardMiddleware in classes


def test_a_cancel_after_the_response_started_is_left_to_the_server() -> None:
    pytest.importorskip("fastapi")
    from maxim.console.server import _ShutdownMiddleware

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise asyncio.CancelledError()

    sent, raised = _asgi_call(_ShutdownMiddleware(inner))
    assert isinstance(raised, asyncio.CancelledError)
    assert [m["status"] for m in sent if m["type"] == "http.response.start"] == [200]


def test_a_talk_turn_the_process_stop_abandoned_is_answered_503(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from maxim.console import server as srv
    from maxim.utils.cancellation import request_stop
    from maxim.utils.deadline import Deadline

    token = "mxc_" + "t" * 43

    class StoppedHandle:
        agent_id = "console_agent"

        def talk(self, text: str, **kw: Any) -> dict[str, Any]:
            request_stop("signal SIGTERM", Deadline.after(5.0))  # `maxim serve` requests it mid-turn
            return {"turn": 1, "response": None, "actions": [], "timed_out": True, "noop_count": 0}

    monkeypatch.setattr(srv, "_get_handle", lambda: StoppedHandle())
    with TestClient(srv.build_app(None, auth_token=token), headers={"Authorization": f"Bearer {token}"}) as c:
        r = c.post("/api/run", json={"mode": "talk", "input": "hello"})
    assert r.status_code == 503, r.text
    assert "shutting down" in r.json()["detail"]


# ── the composition: the shipped Talk path in a subprocess ──────────────────────────────────────────────────────────

_STOP_S = 4.0
_EXIT_MARGIN_S = 2.0

_TALK_CHILD = """
import os, sys, threading, time
import maxim
print("MAXIM", maxim.__file__, flush=True)
from maxim.console.handle import MaximHandle
from maxim.utils.deadline import Deadline

h = MaximHandle("stop_1902", home=os.path.join(os.environ["HOME"], "agent_home"))
h.instance.hippocampus.store_observation("the blue cup is on the shelf")
h.instance.hippocampus.flush(timeout=5.0)
print("PERSIST", h.instance.hippocampus.config.persistence_path, flush=True)
threading.Thread(target=lambda: h.talk("hello there", timeout=120), name="talk-caller", daemon=True).start()
sys.stdin.readline()  # the parent says stop once the leader holds the request
started = time.monotonic()
ok = h.stop(deadline=Deadline.after(float(os.environ["STOP_S"])))
print("STOPPED", ok, round(time.monotonic() - started, 2), flush=True)
time.sleep(0.5)  # a read ends within one poll slice of its cancel
print("ALIVE", ",".join(t.name for t in threading.enumerate() if t.name.startswith("LLMCall")), flush=True)
"""


def _child_env(home: Path, **extra: str) -> dict[str, str]:
    env = {
        **isolation_env(),  # the suite's cloudflared and spawn-record dirs: never the host's (tests/_child_env.py)
        "HOME": str(home),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": _SRC,  # this checkout's maxim, asserted by the child's MAXIM line
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "MAXIM_SKIP_REMOTE_PROBE": "1",
        "MAXIM_AUTO_SPAWN_LLM_SERVER": "0",
        "MAXIM_AUTO_SPAWN_TUNNEL": "0",
    }
    env.update(extra)
    return env


def _read_until(proc: subprocess.Popen[str], marker: str, timeout_s: float) -> str:
    assert proc.stdout is not None
    lines: list[str] = []
    found = threading.Event()

    def _pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if line.startswith(marker):
                found.set()
                return
        found.set()

    threading.Thread(target=_pump, daemon=True).start()
    found.wait(timeout_s)
    out = "".join(lines)
    assert any(line.startswith(marker) for line in lines), f"no {marker!r} line in the child's output:\n{out}"
    return out


def test_a_handle_stop_mid_reply_lets_the_process_exit_within_its_deadline(tmp_path: Path) -> None:
    held = threading.Event()
    release = threading.Event()

    class _SlowLeader(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            held.set()
            release.wait(60.0)  # a 32B model still generating the reply

    class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    leader = _Server(("127.0.0.1", 0), _SlowLeader)
    threading.Thread(target=leader.serve_forever, daemon=True).start()
    config_dir = tmp_path / ".config" / "maxim"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text(
        json.dumps(
            {
                "_format_version": "1.3",
                "role": "peer",
                "lanes": {
                    "large": {
                        "remote_url": f"http://127.0.0.1:{leader.server_address[1]}/v1",
                        "remote_model": "fake-model",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(_TALK_CHILD)],
        env=_child_env(tmp_path, STOP_S=str(_STOP_S)),
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    pump = threading.Thread(target=lambda: lines.extend(proc.stdout), daemon=True)  # type: ignore[arg-type]
    pump.start()  # drained throughout: a full pipe would stall the child and read as a hang
    try:
        assert held.wait(120.0), "the Talk turn never reached the leader"
        time.sleep(1.0)  # the reply is now in flight
        assert proc.stdin is not None
        stop_sent = time.monotonic()
        proc.stdin.write("stop\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=_STOP_S + 20.0)
        exited_after = time.monotonic() - stop_sent
        pump.join(5.0)
        out = "".join(lines)
        assert f"MAXIM {_SRC}" in out, f"the child imported another maxim:\n{out}"
        assert exited_after < _STOP_S + _EXIT_MARGIN_S, f"exited {exited_after:.1f}s after the stop:\n{out}"
        assert rc == 0, out
        assert "STOPPED True" in out, out
        assert "ALIVE \n" in out, f"an LLM call outlived the stop:\n{out}"
        persist = next(line.split(" ", 1)[1].strip() for line in out.splitlines() if line.startswith("PERSIST "))
        assert "blue cup" in Path(persist).read_text(encoding="utf-8"), "the stop did not save the store"
    finally:
        release.set()
        if proc.poll() is None:
            proc.kill()
            proc.wait(5.0)
        leader.shutdown()
        leader.server_close()
