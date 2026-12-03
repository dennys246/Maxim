"""#1902: a bounded stop returned on time, but an LLM call in flight kept the process alive (a robot killed at 20 s).

Two halves, each pinned on its own, then the composition:

- ``LLMWorker`` ran calls on a ``ThreadPoolExecutor``, whose workers interpreter exit joins (``_python_exit``), daemon
  or not. Calls now run on daemon threads (``llm_worker._start_call_thread``), and ``stop()`` sets each in-flight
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
